from pathlib import Path
from handlers.ToolHandle import ToolHandle, current_tool_session
from core.ToolPolicy import is_protected
from datetime import date, datetime, time, timezone
from fnmatch import fnmatchcase
from stat import S_ISDIR, S_ISREG, FILE_ATTRIBUTE_REPARSE_POINT
import shutil
import os
import time as monotonic_time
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
):
    search_path = Path(path)
    scope = current_tool_session() or {}
    cancel = scope.get("_search_cancel")
    deadline = scope.get("_search_deadline")

    def interrupted() -> bool:
        return bool(
            (cancel is not None and cancel.is_set())
            or (deadline is not None and monotonic_time.monotonic() >= deadline)
        )

    if not text:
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

        def iter_files():
            nonlocal truncated
            for root, directories, filenames in os.walk(
                search_path,
                onerror=record_walk_error,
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
                        continue
                    try:
                        if (_is_search_link(directory)
                                or _is_system_search_path(directory)
                                or is_protected(directory.resolve(), _protected_paths)):
                            record_skip(directory, "Protected, system or linked directory.")
                        else:
                            allowed.append(name)
                    except (OSError, RuntimeError) as error:
                        record_skip(directory, f"Cannot inspect directory: {error}")
                directories[:] = allowed
                for name in filenames:
                    yield Path(root) / name

        files = iter_files()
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

    for file_path in files:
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
            if resolved_file.stat().st_size > _TEXT_SEARCH_MAX_FILE_SIZE:
                record_skip(file_path, "File exceeds the 2 MiB search limit.")
                continue
        except (OSError, RuntimeError) as error:
            record_skip(file_path, f"Cannot inspect file: {error}")
            continue

        try:
            with resolved_file.open("r", encoding="utf-8") as file:
                searched_files += 1
                for line_number, line in enumerate(file, start=1):
                    if interrupted():
                        truncated = True
                        break
                    line = line.rstrip("\r\n")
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
        except (OSError, UnicodeError) as error:
            record_skip(file_path, f"Cannot read file as UTF-8 text: {error}")
            continue

        if truncated:
            break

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
        return search_in_files(
            str(resolved_path),
            text,
            case_sensitive,
            _protected_paths=tool_handle.protected_paths,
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
                "Searches project text files for an exact literal string; it does not "
                "use embeddings or paraphrases. Always use this for word/phrase "
                "searches in file contents. The optional path defaults to the project "
                "workspace; use an explicit absolute file or directory path when "
                "requested outside the workspace (each search requires approval). "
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
                    "description": "Exact text to find; do not paraphrase it.",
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
