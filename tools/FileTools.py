from pathlib import Path
from handlers.ToolHandle import ToolHandle, current_tool_session
from core.ToolPolicy import is_protected
from datetime import date, datetime, time, timezone
from fnmatch import fnmatchcase
from stat import S_ISDIR, S_ISREG, FILE_ATTRIBUTE_REPARSE_POINT
import shutil
import os
import sqlite3
import threading
import time as monotonic_time
from core import Logger
from tools.ToolUtils import handle_errors as _handle_errors, validate_syntax

_TEXT_SEARCH_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".py", ".js", ".ts", ".tsx",
    ".jsx", ".html", ".htm", ".css", ".scss", ".json", ".jsonl",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".csv", ".tsv",
    ".xml", ".sql", ".c", ".cpp", ".h", ".ps1", ".bat", ".sh", ".log",
    ".mermaid", ".env",
}
_TEXT_SEARCH_IGNORED_DIRECTORIES = {
    ".git", ".venv", "venv", ".pytest_cache", "__pycache__",
    "node_modules", "vendor", "dist", "build", "chats",
}
_TEXT_SEARCH_MAX_FILE_SIZE = 2 * 1024 * 1024
_TEXT_SEARCH_MAX_MATCHES = 100
_TEXT_SEARCH_WINDOWS_SYSTEM_DIRS = {
    "windows", "program files", "program files (x86)", "programdata",
    "$recycle.bin", "system volume information", "recovery",
}


def _is_system_search_path(path: Path) -> bool:
    if os.name != "nt" or not path.anchor:
        return False
    parts = path.parts
    return len(parts) > 1 and parts[1].casefold() in _TEXT_SEARCH_WINDOWS_SYSTEM_DIRS


def _is_search_link(path: Path) -> bool:
    stat_result = path.lstat()
    return path.is_symlink() or bool(
        getattr(stat_result, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT
    )


def available_text_index_roots() -> list[str]:
    if os.name != "nt":
        return [str(Path.cwd().anchor)]
    import ctypes

    kernel = ctypes.windll.kernel32
    mask = kernel.GetLogicalDrives()
    if not mask:
        raise OSError("Nie można pobrać listy dysków.")
    roots = []
    for offset in range(26):
        if mask & (1 << offset):
            root = f"{chr(ord('A') + offset)}:\\"
            if kernel.GetDriveTypeW(root) in (2, 3, 4):
                roots.append(root)
    return roots


def valid_text_index_root(root: str) -> bool:
    if os.name != "nt":
        return root == str(Path.cwd().anchor)
    return len(root) == 3 and root[0].isascii() and root[0].isalpha() and root[1:] == ":\\"


class TextSearchIndex:
    """Persistent trigram index refreshed in the background."""

    def __init__(self, root: Path | list[Path] | None, database: Path, protected_paths: tuple[Path, ...]):
        roots = [root] if isinstance(root, Path) else (root or [])
        self._roots = tuple(path.absolute() for path in roots)
        self.database = database
        self.protected_paths = protected_paths
        self._lock = threading.Lock()
        self.config_lock = threading.Lock()
        self._cancel = threading.Event()
        self._restart = threading.Event()
        self._wake = threading.Event()
        self._changes: set[Path] = set()
        self._legacy_pending = False
        self._stopped = False
        self._stop_requested = False
        self._resume_requested = False
        self._rebuild_requested = False
        self._revision = 0
        self._thread = None
        self._connection = None
        self._completed_at: dict[str, str | None] = {}
        self._generation = 0
        self._pending = 0
        state = "not_configured" if root is None else ("not_indexed" if roots else "disabled")
        self._status = {"state": state, "roots": [str(path) for path in self._roots],
                        "processed": 0, "total": None,
                        "eta_seconds": None, "path": None, "indexed_files": 0,
                        "skipped_files": 0}

    def start(self) -> None:
        with self._lock:
            if self._status["state"] != "not_indexed" or not self._roots:
                return
            self._status.update(state="indexing")
        self._thread = threading.Thread(
            target=self._run,
            name="text-search-index", daemon=True,
        )
        self._thread.start()

    def configure(self, roots: list[Path], *, rebuild: bool = False) -> None:
        normalized = tuple(path.absolute() for path in roots)
        with self._lock:
            self._roots = normalized
            self._revision += 1
            self._stop_requested = False
            self._resume_requested = True
            self._rebuild_requested = rebuild and bool(normalized)
            self._status.update(state="indexing" if normalized else "disabled",
                                roots=[str(path) for path in normalized], path=None,
                                processed=0, total=None, eta_seconds=None)
            self._restart.set()
            self._wake.set()
            should_start = bool(normalized) and (self._thread is None or not self._thread.is_alive())
            if should_start:
                self._status["state"] = "not_indexed"
        if should_start:
            self.start()

    def stop(self) -> None:
        with self._lock:
            if self._status["state"] != "indexing":
                raise ValueError("Indeksowanie nie jest uruchomione.")
            self._revision += 1
            self._stop_requested = True
            self._resume_requested = False
            self._rebuild_requested = False
            self._status.update(state="stopping", eta_seconds=None)
            self._restart.set()
            self._wake.set()
            if self._connection is not None:
                self._connection.execute(
                    "INSERT OR REPLACE INTO index_metadata(key, value) VALUES ('stopped', '1')"
                )
                self._connection.commit()
                self._stopped = True

    def close(self) -> None:
        self._cancel.set()
        self._restart.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        lock_file = None
        try:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            lock_file = (self.database.parent / "index.lock").open("a+b")
            lock_file.seek(0)
            lock_file.write(b"0")
            lock_file.flush()
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            connection = sqlite3.connect(
                str(self.database), check_same_thread=False, timeout=30
            )
            with self._lock:
                self._connection = connection
                connection.execute("BEGIN IMMEDIATE")
                had_files = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'files'"
                ).fetchone()
                had_roots = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'index_roots'"
                ).fetchone()
                self._legacy_pending = bool(had_files and not had_roots and connection.execute(
                    "SELECT 1 FROM files LIMIT 1"
                ).fetchone())
                connection.execute("CREATE TABLE IF NOT EXISTS files "
                                   "(id INTEGER PRIMARY KEY, path TEXT UNIQUE, signature TEXT, seen INTEGER)")
                connection.execute("CREATE VIRTUAL TABLE IF NOT EXISTS contents "
                                   "USING fts5(text, tokenize='trigram')")
                connection.execute("CREATE TABLE IF NOT EXISTS index_roots "
                                   "(root TEXT PRIMARY KEY, completed_at TEXT, complete INTEGER NOT NULL DEFAULT 1)")
                columns = {row[1] for row in connection.execute("PRAGMA table_info(index_roots)")}
                if "completed_at" not in columns:
                    connection.execute("ALTER TABLE index_roots ADD COLUMN completed_at TEXT")
                if "complete" not in columns:
                    connection.execute("ALTER TABLE index_roots ADD COLUMN complete INTEGER NOT NULL DEFAULT 1")
                connection.execute("CREATE TABLE IF NOT EXISTS index_metadata "
                                   "(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                if self._legacy_pending:
                    connection.execute("INSERT OR REPLACE INTO index_metadata(key, value) "
                                       "VALUES ('legacy_pending', '1')")
                else:
                    self._legacy_pending = bool(connection.execute(
                        "SELECT 1 FROM index_metadata WHERE key = 'legacy_pending'"
                    ).fetchone())
                connection.commit()
                self._stopped = bool(connection.execute(
                    "SELECT 1 FROM index_metadata WHERE key = 'stopped'"
                ).fetchone())
                self._completed_at = dict(connection.execute(
                    "SELECT root, completed_at FROM index_roots"
                ))
            synced_revision = None
            while not self._cancel.is_set():
                with self._lock:
                    self._restart.clear()
                    self._wake.clear()
                    roots = self._roots
                    revision = self._revision
                    if self._stop_requested:
                        self._connection.execute(
                            "INSERT OR REPLACE INTO index_metadata(key, value) VALUES ('stopped', '1')"
                        )
                        self._connection.commit()
                        self._stop_requested = False
                        self._stopped = True
                        self._status.update(state="stopped", eta_seconds=None)
                    if self._resume_requested:
                        if self._rebuild_requested:
                            self._connection.executemany(
                                "UPDATE index_roots SET complete = 0 WHERE root = ?",
                                [(str(root),) for root in roots],
                            )
                            self._connection.execute("DELETE FROM index_metadata WHERE key = 'legacy_pending'")
                            self._legacy_pending = False
                        self._connection.execute("DELETE FROM index_metadata WHERE key = 'stopped'")
                        self._connection.commit()
                        self._stopped = False
                        self._resume_requested = False
                        self._rebuild_requested = False
                    if roots and self._stopped:
                        self._status.update(state="stopped", eta_seconds=None)
                        needs_confirmation = True
                    elif roots and self._legacy_pending:
                        self._status.update(state="legacy_confirmation", eta_seconds=None)
                        needs_confirmation = True
                    else:
                        needs_confirmation = False
                if needs_confirmation:
                    self._wake.wait()
                    continue
                if revision != synced_revision:
                    if not self._sync_roots(roots, revision):
                        continue
                    synced_revision = revision
                if roots:
                    with self._lock:
                        completed = {row[0] for row in self._connection.execute(
                            "SELECT root FROM index_roots WHERE complete = 1"
                        )}
                    missing = tuple(root for root in roots if str(root) not in completed)
                    if missing:
                        self._build(missing, revision)
                    else:
                        with self._lock:
                            if revision == self._revision:
                                count = self._connection.execute("SELECT COUNT(*) FROM files").fetchone()[0]
                                self._status.update(state="ready", eta_seconds=0, indexed_files=count)
                    self._drain_changes(revision)
                self._wake.wait()
        except Exception as error:
            with self._lock:
                self._status.update(state="error", error=str(error), eta_seconds=None)
        finally:
            with self._lock:
                if self._connection is not None:
                    self._connection.close()
                    self._connection = None
            if lock_file is not None:
                lock_file.close()

    @staticmethod
    def _root_prefix(root: Path) -> str:
        value = str(root)
        return value if value.endswith(("\\", "/")) else value + os.sep

    def _sync_roots(self, roots: tuple[Path, ...], revision: int) -> bool:
        with self._lock:
            if revision != self._revision:
                return False
            db = self._connection
            names = [str(root) for root in roots]
            if names:
                placeholders = ",".join("?" for _ in names)
                db.execute(f"DELETE FROM index_roots WHERE root NOT IN ({placeholders})", names)
                prefixes = [self._root_prefix(root) for root in roots]
                predicate = " OR ".join("substr(path, 1, ?) = ? COLLATE NOCASE" for _ in prefixes)
                args = [value for prefix in prefixes for value in (len(prefix), prefix)]
                db.execute(f"DELETE FROM contents WHERE rowid IN (SELECT id FROM files WHERE NOT ({predicate}))", args)
                db.execute(f"DELETE FROM files WHERE NOT ({predicate})", args)
            else:
                db.execute("DELETE FROM index_roots")
            db.commit()
            self._completed_at = {
                name: self._completed_at[name] for name in names if name in self._completed_at
            }
            return True

    def resolve_legacy(self, trust: bool) -> None:
        with self._lock:
            if self._status["state"] != "legacy_confirmation" or not self._legacy_pending:
                raise ValueError("Brak indeksu oczekującego na potwierdzenie.")
            if trust:
                self._connection.executemany(
                    "INSERT OR REPLACE INTO index_roots(root) VALUES (?)",
                    [(str(root),) for root in self._roots],
                )
            self._connection.execute("DELETE FROM index_metadata WHERE key = 'legacy_pending'")
            self._connection.commit()
            if trust:
                self._completed_at = {str(root): None for root in self._roots}
            self._legacy_pending = False
            self._status.update(state="indexing", error=None)
            self._wake.set()

    def _build(self, roots=None, revision=None) -> None:
        with self._lock:
            if roots is None:
                roots = self._roots
                revision = self._revision
            if revision != self._revision or self._cancel.is_set():
                return
            self._generation = monotonic_time.time_ns()
            self._status.update(state="indexing", processed=0, total=None, eta_seconds=None)
        skipped = 0
        for root in roots:
            started = monotonic_time.monotonic()
            with self._lock:
                if revision != self._revision or self._cancel.is_set():
                    return
                self._status.update(path=str(root), processed=0, total=None, eta_seconds=None)
            result = search_in_files(
                str(root), "", _protected_paths=self.protected_paths,
                _index_build=self, _index_started=started,
            )
            skipped += result.get("skipped_files_count", 0)
            if not result["success"] or result["truncated"]:
                with self._lock:
                    if revision == self._revision and not self._cancel.is_set():
                        self._status.update(state="error", error=result.get("error", "Indexing interrupted"))
                return
            with self._lock:
                if revision != self._revision or self._cancel.is_set():
                    return
                db = self._connection
                prefix = self._root_prefix(root)
                args = (len(prefix), prefix, self._generation)
                db.execute("DELETE FROM contents WHERE rowid IN "
                           "(SELECT id FROM files WHERE substr(path, 1, ?) = ? COLLATE NOCASE AND seen != ?)", args)
                db.execute("DELETE FROM files WHERE substr(path, 1, ?) = ? COLLATE NOCASE AND seen != ?", args)
                completed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                db.execute("INSERT OR REPLACE INTO index_roots(root, completed_at, complete) VALUES (?, ?, 1)",
                           (str(root), completed_at))
                db.commit()
                self._completed_at[str(root)] = completed_at
        with self._lock:
            if revision != self._revision or self._cancel.is_set():
                return
            count = self._connection.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            self._status.update(state="ready", eta_seconds=0, indexed_files=count,
                                skipped_files=skipped)

    def status(self) -> dict:
        with self._lock:
            status = dict(self._status)
            status["last_indexed_at"] = {
                str(root): self._completed_at[str(root)]
                for root in self._roots if str(root) in self._completed_at
            }
        size = 0
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                size += Path(str(self.database) + suffix).stat().st_size
            except FileNotFoundError:
                continue
            except OSError as error:
                status["size_error"] = str(error)
                return status
        status["size_bytes"] = size
        return status

    def covers(self, path: Path) -> bool:
        with self._lock:
            return self._status["state"] == "ready" and any(
                path.is_relative_to(root) for root in self._roots
            )

    def queue_changes(self, paths: list[Path]) -> None:
        with self._lock:
            if self._status["state"] == "error":
                raise RuntimeError(f"Indeks jest niedostępny: {self._status.get('error', 'nieznany błąd')}")
            for path in paths:
                path = Path(os.path.abspath(path))
                if any(path.is_relative_to(root) for root in self._roots):
                    self._changes.add(path)
            if self._changes:
                self._wake.set()

    def _drain_changes(self, revision: int) -> None:
        with self._lock:
            if self._status["state"] != "ready" or revision != self._revision:
                return
            paths = tuple(self._changes)
            self._changes.clear()
        for position, path in enumerate(paths):
            if self._cancel.is_set() or self._restart.is_set():
                self.queue_changes(list(paths[position:]))
                return
            self._update_path(path, revision)

    def _update_path(self, path: Path, revision: int) -> None:
        with self._lock:
            roots = self._roots
        root = next((item for item in roots if path.is_relative_to(item)), None)
        if root is None:
            return
        relative = path.relative_to(root)
        eligible = (
            not is_protected(path, self.protected_paths)
            and not _is_system_search_path(path)
            and not any(part.casefold() in _TEXT_SEARCH_IGNORED_DIRECTORIES
                        for part in relative.parts[:-1])
            and (not path.suffix or path.suffix.casefold() in _TEXT_SEARCH_EXTENSIONS)
        )
        content = None
        signature = None
        if eligible:
            try:
                if path.resolve(strict=False) == path and not _is_search_link(path):
                    before = path.stat()
                    if path.is_file() and before.st_size <= _TEXT_SEARCH_MAX_FILE_SIZE:
                        text = path.read_text(encoding="utf-8").casefold()
                        after = path.stat()
                        if _file_signature(after) != _file_signature(before):
                            Logger.printWarning(f"[Indeks] Plik zmienił się podczas odczytu: {path}")
                        elif "\x00" not in text:
                            content = text
                            signature = _file_signature(before)
            except FileNotFoundError:
                pass
            except UnicodeError:
                pass
            except OSError as error:
                Logger.printWarning(f"[Indeks] Nie można zaktualizować {path}: {error}")
        with self._lock:
            selected = any(path.is_relative_to(item) for item in self._roots)
            if revision != self._revision:
                if selected:
                    self._changes.add(path)
                    self._wake.set()
                return
            if not selected:
                return
            db = self._connection
            if content is None:
                row = db.execute("SELECT id FROM files WHERE path = ?", (str(path),)).fetchone()
                if row:
                    db.execute("DELETE FROM contents WHERE rowid = ?", (row[0],))
                    db.execute("DELETE FROM files WHERE id = ?", (row[0],))
                db.commit()
            else:
                row = db.execute("SELECT id FROM files WHERE path = ?", (str(path),)).fetchone()
                if row:
                    file_id = row[0]
                    db.execute("DELETE FROM contents WHERE rowid = ?", (file_id,))
                    db.execute("UPDATE files SET signature = ?, seen = ? WHERE id = ?",
                               (repr(signature), self._generation, file_id))
                else:
                    cursor = db.execute("INSERT INTO files(path, signature, seen) VALUES (?, ?, ?)",
                                        (str(path), repr(signature), self._generation))
                    file_id = cursor.lastrowid
                db.execute("INSERT INTO contents(rowid, text) VALUES (?, ?)", (file_id, content))
                db.commit()
            self._status["indexed_files"] = db.execute("SELECT COUNT(*) FROM files").fetchone()[0]

    def progress(self, processed: int, total: int, started: float) -> None:
        elapsed = monotonic_time.monotonic() - started
        eta = (elapsed * (total - processed) / processed) if processed else None
        with self._lock:
            self._status.update(processed=processed, total=total, eta_seconds=eta)

    def _commit_batch(self, db) -> None:
        self._pending += 1
        if self._pending >= 128:
            db.commit()
            self._pending = 0

    def add(self, path: Path, signature: tuple, text: str) -> None:
        with self._lock:
            db = self._connection
            row = db.execute("SELECT id FROM files WHERE path = ?", (str(path),)).fetchone()
            if row:
                file_id = row[0]
                db.execute("DELETE FROM contents WHERE rowid = ?", (file_id,))
                db.execute("UPDATE files SET signature = ?, seen = ? WHERE id = ?",
                           (repr(signature), self._generation, file_id))
            else:
                cursor = db.execute("INSERT INTO files(path, signature, seen) VALUES (?, ?, ?)",
                                    (str(path), repr(signature), self._generation))
                file_id = cursor.lastrowid
            db.execute("INSERT INTO contents(rowid, text) VALUES (?, ?)", (file_id, text))
            self._commit_batch(db)

    def excludes(self, path: Path, signature: tuple, query: str) -> bool:
        if len(query) < 3 or "\x00" in query[:3]:
            return False
        with self._lock:
            if (self._status["state"] != "ready" or self._connection is None
                    or not any(path.is_relative_to(root) for root in self._roots)):
                return False
            db = self._connection
            entry = db.execute("SELECT id, signature FROM files WHERE path = ?", (str(path),)).fetchone()
            if entry is None or entry[1] != repr(signature):
                return False
            phrase = '"' + query[:3].replace('"', '""') + '"'
            return db.execute("SELECT 1 FROM contents WHERE rowid = ? AND contents MATCH ?",
                              (entry[0], phrase)).fetchone() is None


def _file_signature(stat_result) -> tuple:
    return (stat_result.st_size, stat_result.st_mtime_ns, stat_result.st_ctime_ns,
            stat_result.st_ino)


@_handle_errors
def create_file(path: str, content: str = ""):
    file_path = Path(path)
    if content:
        validate_syntax(file_path, content)

    # Tryb "x" tworzy nowy plik i nie nadpisuje istniejącego.
    with file_path.open("x", encoding="utf-8") as file:
        file.write(content)

    return {
        "success": True,
        "message": "File created successfully.",
        "path": str(file_path),
    }


@_handle_errors
def read_file(path: str):
    file_path = Path(path)

    return {
        "success": True,
        "path": str(file_path),
        "content": file_path.read_text(encoding="utf-8"),
    }


@_handle_errors
def write_file(path: str, content: str):
    file_path = Path(path)
    validate_syntax(file_path, content)

    # Zastępuje zawartość albo tworzy plik, jeśli go nie ma.
    file_path.write_text(content, encoding="utf-8")

    return {
        "success": True,
        "message": "File content written successfully.",
        "path": str(file_path),
    }


@_handle_errors
def move_file(source: str, destination: str):
    source_path = Path(source)
    destination_path = Path(destination)

    if not source_path.exists():
        raise FileNotFoundError(str(source_path))

    if not source_path.is_file():
        return {
            "success": False,
            "error": f"Source is not a file: {source_path}",
        }

    # destination oznacza pełną ścieżkę docelowego pliku.
    if destination_path.exists() or destination_path.is_symlink():
        raise FileExistsError(str(destination_path))

    # shutil.move obsługuje także przenoszenie między dyskami.
    shutil.move(str(source_path), str(destination_path))

    return {
        "success": True,
        "message": "File moved successfully.",
        "source": str(source_path),
        "destination": str(destination_path),
    }


@_handle_errors
def delete_file(path: str):
    file_path = Path(path)
    file_path.unlink()

    return {
        "success": True,
        "message": "File deleted successfully.",
        "path": str(file_path),
    }


@_handle_errors
def list_directory(path: str):
    directory_path = Path(path)

    entries = [
        {
            "name": entry.name,
            "path": str(entry),
            "type": "directory" if entry.is_dir() else "file",
        }
        for entry in sorted(
            directory_path.iterdir(),
            key=lambda entry: entry.name.casefold(),
        )
    ]

    return {
        "success": True,
        "path": str(directory_path),
        "entries": entries,
    }

@_handle_errors
def search_in_files(
    path: str,
    text: str,
    case_sensitive: bool = False,
    *,
    _protected_paths: tuple[Path, ...] = (),
    _index: TextSearchIndex | None = None,
    _index_build: TextSearchIndex | None = None,
    _index_started: float = 0,
):
    search_path = Path(path)
    scope = current_tool_session() or {}
    cancel = scope.get("_search_cancel")
    deadline = scope.get("_search_deadline")

    def interrupted() -> bool:
        return bool(
            (cancel is not None and cancel.is_set())
            or (_index_build is not None and _index_build._cancel.is_set())
            or (_index_build is not None and _index_build._restart.is_set())
            or (deadline is not None and monotonic_time.monotonic() >= deadline)
        )

    if not text and _index_build is None:
        return {
            "success": False,
            "error": "Text to search for cannot be empty.",
        }

    if not search_path.exists():
        raise FileNotFoundError(str(search_path))

    if _is_system_search_path(search_path.resolve()):
        return {"success": False, "error": "System directories are excluded from search."}

    if search_path.is_file():
        files = [search_path]
    elif search_path.is_dir():
        def record_walk_error(error: OSError) -> None:
            record_skip(
                Path(error.filename or search_path),
                f"Cannot scan directory: {error}",
            )

        def iter_files(report_errors=True):
            nonlocal truncated
            for root, directories, filenames in os.walk(
                search_path,
                onerror=record_walk_error if report_errors else None,
                followlinks=False,
            ):
                if interrupted():
                    truncated = True
                    return
                allowed = []
                for name in directories:
                    if interrupted():
                        truncated = True
                        return
                    directory = Path(root) / name
                    if name.casefold() in _TEXT_SEARCH_IGNORED_DIRECTORIES:
                        if _index_build is not None and report_errors:
                            record_skip(directory, "Ignored directory.")
                        continue
                    try:
                        if (_is_search_link(directory)
                                or _is_system_search_path(directory)
                                or is_protected(directory.resolve(), _protected_paths)):
                            if report_errors:
                                record_skip(directory, "Protected, system or linked directory.")
                        else:
                            allowed.append(name)
                    except (OSError, RuntimeError) as error:
                        if report_errors:
                            record_skip(directory, f"Cannot inspect directory: {error}")
                directories[:] = allowed
                for name in filenames:
                    yield Path(root) / name

        files = iter_files(report_errors=_index_build is None)
    else:
        return {
            "success": False,
            "error": "Provided path is not a file or directory.",
        }

    searched_text = text if case_sensitive else text.casefold()
    matches = []
    skipped_files = []
    skipped_files_count = 0
    searched_files = 0
    truncated = False

    def record_skip(file_path: Path, reason: str) -> None:
        nonlocal skipped_files_count
        skipped_files_count += 1
        if len(skipped_files) < 20:
            skipped_files.append({
                "path": str(file_path),
                "error": reason,
            })

    if _index_build is not None:
        if search_path.is_dir():
            total = sum(1 for _ in files)
            files = iter_files()
        else:
            total = len(files)
        _index_build.progress(0, total, _index_started)

    processed = 0
    for file_path in files:
        if _index_build is not None:
            _index_build.progress(processed, total, _index_started)
            processed += 1
        if interrupted():
            truncated = True
            break
        try:
            is_link = _is_search_link(file_path)
        except OSError as error:
            record_skip(file_path, f"Cannot inspect file: {error}")
            continue
        if is_link:
            record_skip(file_path, "Links and reparse points are not searched.")
            continue

        extension = file_path.suffix.casefold()
        if extension and extension not in _TEXT_SEARCH_EXTENSIONS:
            record_skip(file_path, "Unsupported text-file extension.")
            continue

        try:
            resolved_file = file_path.resolve()
            if is_protected(resolved_file, _protected_paths):
                continue
            file_stat = resolved_file.stat()
            if file_stat.st_size > _TEXT_SEARCH_MAX_FILE_SIZE:
                record_skip(file_path, "File exceeds the 2 MiB search limit.")
                continue
        except (OSError, RuntimeError) as error:
            record_skip(file_path, f"Cannot inspect file: {error}")
            continue

        signature = _file_signature(file_stat)
        if _index is not None and _index.excludes(resolved_file, signature, text.casefold()):
            searched_files += 1
            continue

        try:
            indexed_lines = [] if _index_build is not None else None
            with resolved_file.open("r", encoding="utf-8") as file:
                searched_files += 1
                for line_number, line in enumerate(file, start=1):
                    if interrupted():
                        truncated = True
                        break
                    line = line.rstrip("\r\n")
                    if _index_build is not None:
                        indexed_lines.append(line.casefold())
                        continue
                    searched_line = line if case_sensitive else line.casefold()
                    if searched_text in searched_line:
                        if len(matches) >= _TEXT_SEARCH_MAX_MATCHES:
                            truncated = True
                            break
                        matches.append({
                            "path": str(resolved_file),
                            "line_number": line_number,
                            "line": line,
                        })
            if (indexed_lines is not None and not truncated
                    and _file_signature(resolved_file.stat()) == signature):
                indexed_text = "\n".join(indexed_lines)
                if "\x00" not in indexed_text:
                    _index_build.add(resolved_file, signature, indexed_text)
                else:
                    record_skip(file_path, "Text containing NUL cannot be indexed.")
        except (OSError, UnicodeError) as error:
            record_skip(file_path, f"Cannot read file as UTF-8 text: {error}")
            continue

        if truncated:
            break

    if _index_build is not None and not truncated:
        _index_build.progress(processed, total, _index_started)

    return {
        "success": True,
        "matches_count": len(matches),
        "matches": matches,
        "skipped_files": skipped_files,
        "skipped_files_count": skipped_files_count,
        "searched_files_count": searched_files,
        "truncated": truncated,
    }


def _get_path_info(path: Path):
    # Wspólna funkcja pomocnicza do odczytu metadanych.
    file_stat = path.stat()

    is_file = S_ISREG(file_stat.st_mode)
    is_directory = S_ISDIR(file_stat.st_mode)

    return {
        "path": str(path.absolute()),
        "name": path.name,
        "extension": path.suffix.lower() if is_file else "",
        "size_bytes": file_stat.st_size if is_file else None,
        "modified_at": datetime.fromtimestamp(
            file_stat.st_mtime,
            tz=timezone.utc,
        ).isoformat(),
        "is_file": is_file,
        "is_directory": is_directory,
    }

@_handle_errors
def get_file_info(path: str):
    return {
        "success": True,
        **_get_path_info(Path(path)),
    }

@_handle_errors
def find_files(
    path: str,
    name_pattern: str = "*",
    extensions= None,
    modified_before: str | None = None,
    recursive: bool = True,
):
    directory_path = Path(path)

    # stat() zgłosi błąd, jeśli ścieżka nie istnieje
    # albo nie można odczytać jej metadanych.
    directory_stat = directory_path.stat()

    if not S_ISDIR(directory_stat.st_mode):
        return {
            "success": False,
            "error": f"Search path is not a directory: {directory_path}",
        }

    cutoff = None

    if modified_before is not None:
        try:
            cutoff_date = date.fromisoformat(modified_before)
        except ValueError:
            return {
                "success": False,
                "error": "modified_before must be a valid date in YYYY-MM-DD format.",
            }

        # Szukamy plików zmodyfikowanych przed początkiem tego dnia w UTC.
        cutoff = datetime.combine(
            cutoff_date,
            time.min,
            tzinfo=timezone.utc,
        )

    normalized_extensions = None

    if extensions is not None:
        normalized_extensions = {
            extension.lower()
            if extension.startswith(".")
            else f".{extension.lower()}"
            for extension in extensions
        }

    entries = (
        directory_path.rglob("*")
        if recursive
        else directory_path.iterdir()
    )

    files = []
    skipped_files = []

    for entry in entries:
        # Dopasowanie nazwy bez rozróżniania wielkości liter.
        if not fnmatchcase(entry.name.casefold(), name_pattern.casefold()):
            continue

        if (
            normalized_extensions is not None
            and entry.suffix.lower() not in normalized_extensions
        ):
            continue

        try:
            info = _get_path_info(entry)
        except OSError as error:
            skipped_files.append({
                "path": str(entry.absolute()),
                "error": f"Cannot read path metadata: {error}",
            })
            continue

        if not info["is_file"]:
            continue

        modified_at = datetime.fromisoformat(info["modified_at"])

        if cutoff is not None and modified_at >= cutoff:
            continue

        files.append(info)

    files.sort(key=lambda info: info["path"])

    return {
        "success": True,
        "files_count": len(files),
        "files": files,
        "skipped_files": skipped_files,
    }

AVAILABLE_FILE_TOOLS = {
    function.__name__: function
    for function in (
        create_file, read_file, write_file, move_file, delete_file,
        list_directory, search_in_files,
        get_file_info, find_files,
    )
}


# Rejestracja narzędzi w ToolHandle
def register_tools(tool_handle: ToolHandle) -> None:
    path_property = {
        "type": "string",
        "description": "Path to the file or directory.",
    }

    def search_project_text(
        path: str = ".",
        text: str = "",
        case_sensitive: bool = False,
    ):
        workspace_root = tool_handle.primary_root
        root = Path(workspace_root or Path.cwd()).resolve()
        requested_path = Path(path or ".").expanduser()
        candidate = (
            requested_path
            if requested_path.is_absolute()
            else root / requested_path
        )
        resolved_path = candidate.resolve()
        index = getattr(tool_handle, "text_search_index", None)
        return search_in_files(
            str(resolved_path), text, case_sensitive,
            _protected_paths=tool_handle.protected_paths, _index=index,
        )

    content_property = {
        "type": "string",
        "description": "Text content to write using UTF-8 encoding.",
    }

    definitions = [
        {
            "name": "create_file",
            "description": (
                "Creates a new UTF-8 text file. "
                "Fails if the path already exists. "
                "The parent directory must exist. "
                "Prefer edit_file when modifying an existing file."
            ),
            "properties": {
                "path": path_property,
                "content": content_property,
            },
            "required": ["path"],
            "risk": ("write",),
            "write_path_args": ("path",),
        },
        {
            "name": "read_file",
            "description": (
                "Reads the content of a UTF-8 text file. Absolute paths outside "
                "the workspace are allowed after user approval."
            ),
            "properties": {"path": path_property},
            "required": ["path"],
            "risk": ("read",),
            "read_path_args": ("path",),
        },
        {
            "name": "write_file",
            "description": (
                "Replaces a file's entire content with UTF-8 text. "
                "Creates the file if it does not exist. "
                "The parent directory must exist. "
                "Prefer edit_file when modifying an existing file."
            ),
            "properties": {
                "path": path_property,
                "content": content_property,
            },
            "required": ["path", "content"],
            "risk": ("write", "destructive"),
            "write_path_args": ("path",),
        },
        {
            "name": "move_file",
            "description": (
                "Moves or renames a file. "
                "The destination must be a full file path and must not exist. "
                "The destination parent directory must exist."
            ),
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Path to the existing source file.",
                },
                "destination": {
                    "type": "string",
                    "description": "Full destination path including the file name.",
                },
            },
            "required": ["source", "destination"],
            "risk": ("write", "destructive"),
            "read_path_args": ("source",),
            "write_path_args": ("destination",),
        },
        {
            "name": "delete_file",
            "description": "Deletes a file. Does not delete directories.",
            "properties": {"path": path_property},
            "required": ["path"],
            "risk": ("write", "destructive"),
            "write_path_args": ("path",),
        },
        {
            "name": "list_directory",
            "description": (
                "Lists the immediate contents of a directory without recursion. "
                "Absolute paths outside the workspace are allowed after approval."
            ),
            "properties": {"path": path_property},
            "required": ["path"],
            "risk": ("read",),
            "read_path_args": ("path",),
        },
        {
            "name": "search_in_files",
            "description": (
                "Searches text files for an exact literal string. Use this for word/phrase "
                "searches in file contents. The optional path defaults to the project "
                "workspace; use an explicit absolute file or directory path when "
                "requested outside the workspace (approval is required unless the "
                "path is on a ready indexed drive and outside reads are not denied). "
                "Returns matching path, line number, and line. Skips generated "
                "directories, protected files, binary/unsupported files, and files "
                "larger than 2 MiB. Returns at most 100 matches."
            ),
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Optional file or directory, including an explicit absolute "
                        "path outside the workspace. "
                        "Omit it to search the project root; relative paths start "
                        "from the project root."
                    ),
                },
                "text": {
                    "type": "string",
                    "description": "Text to find exactly.",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": (
                        "If true, the search is case-sensitive. "
                        "Defaults to false (case-insensitive)."
                    ),
                },
            },
            "required": ["text"],
            "risk": ("read",),
            "read_path_args": ("path",),
        },
        {
            "name": "get_file_info",
            "description": (
                "Returns metadata for a file or directory: absolute path, name, "
                "extension, file size in bytes, last modification time in UTC, "
                "and whether the path is a file or directory. "
                "Directory size is returned as null."
            ),
            "properties": {
                "path": path_property,
            },
            "required": ["path"],
            "risk": ("read",),
            "read_path_args": ("path",),
        },
        {
            "name": "find_files",
            "description": (
                "Finds files in a directory using optional filename, extension, "
                "and last modification date filters. All filters must match. "
                "Returns absolute file paths and metadata. "
                "Does not search file contents. "
                "Searches subdirectories by default."
            ),
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the directory to search.",
                },
                "name_pattern": {
                    "type": "string",
                    "description": (
                        "Case-insensitive filename pattern, such as report*.pdf. "
                        "Supports * for any sequence of characters and ? for one "
                        "character. Defaults to *."
                    ),
                },
                "extensions": {
                    "type": "array",
                    "items": {
                        "type": "string",
                    },
                    "description": (
                        "Allowed extensions, such as ['.pdf', '.txt']. "
                        "Matching is case-insensitive. The leading dot is optional. "
                        "If omitted, all extensions are allowed."
                    ),
                },
                "modified_before": {
                    "type": "string",
                    "description": (
                        "Select files last modified strictly before midnight UTC "
                        "at the start of this date. Format: YYYY-MM-DD."
                    ),
                },
                "recursive": {
                    "type": "boolean",
                    "description": (
                        "Whether to search subdirectories. Defaults to true."
                    ),
                },
            },
            "required": ["path"],
            "risk": ("read",),
            "read_path_args": ("path",),
        },       
    ]

    for definition in definitions:
        tool_handle.create_tool(**definition)
        name = definition["name"]
        function = (
            search_project_text
            if name == "search_in_files"
            else AVAILABLE_FILE_TOOLS[name]
        )
        tool_handle.register_function(name, function)
