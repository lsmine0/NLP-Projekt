from pathlib import Path
from handlers.ToolHandle import ToolHandle
from datetime import date, datetime, time, timezone
from fnmatch import fnmatchcase
from stat import S_ISDIR, S_ISREG
import shutil
import os
import re
import unicodedata
from math import log
from tools.ToolUtils import handle_errors as _handle_errors, validate_syntax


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
def search_in_files(path: str, text: str, case_sensitive: bool = False):
    search_path = Path(path)

    if not text:
        return {
            "success": False,
            "error": "Text to search for cannot be empty.",
        }

    if not search_path.exists():
        raise FileNotFoundError(str(search_path))

    if search_path.is_file():
        files = [search_path]
    elif search_path.is_dir():
        files = (
            entry
            for entry in search_path.rglob("*")
            if entry.is_file()
        )
    else:
        return {
            "success": False,
            "error": "Provided path is not a file or directory.",
        }

    searched_text = text if case_sensitive else text.casefold()
    matches = []
    skipped_files = []

    for file_path in files:
        try:
            content = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            skipped_files.append({
                "path": str(file_path),
                "error": f"Cannot read file as UTF-8 text: {error}",
            })
            continue

        for line_number, line in enumerate(content.splitlines(), start=1):
            searched_line = line if case_sensitive else line.casefold()

            if searched_text in searched_line:
                matches.append({
                    "path": str(file_path),
                    "line_number": line_number,
                    "line": line,
                })

    return {
        "success": True,
        "matches_count": len(matches),
        "matches": matches,
        "skipped_files": skipped_files,
    }


_CONCEPT_SYNONYMS = {
    "blad": {"bled", "error", "exception", "wyjatek", "problem"},
    "error": {"blad", "bled", "exception", "wyjatek", "problem"},
    "konfiguracja": {"config", "ustawienia", "settings", "parametry"},
    "config": {"konfiguracja", "ustawienia", "settings", "parametry"},
    "raport": {"report", "podsumowanie", "wynik", "summary"},
    "report": {"raport", "podsumowanie", "wynik", "summary"},
    "podsumowanie": {"raport", "report", "wynik", "summary"},
    "wynik": {"raport", "report", "podsumowanie", "summary"},
    "obraz": {"image", "vision", "zdjec", "fotograf", "grafik", "zalacznik"},
    "zdjec": {"obraz", "image", "vision", "fotograf", "grafik", "zalacznik"},
    "fotograf": {"obraz", "image", "vision", "zdjec", "grafik", "zalacznik"},
    "image": {"obraz", "vision", "zdjec", "fotograf", "grafik", "zalacznik"},
    "bezpieczenstw": {"security", "polityk", "uprawnien", "zgod", "zatwierdz"},
    "bezpieczenstwo": {"security", "polityk", "uprawnien", "zgod", "zatwierdz"},
    "security": {
        "bezpieczenstw", "bezpieczenstwo", "polityk", "uprawnien",
        "zgod", "zatwierdz",
    },
    "zgod": {"consent", "approval", "zatwierdz", "uprawnien", "security"},
    "zatwierdz": {"consent", "approval", "zgod", "uprawnien", "security"},
    "uprawnien": {"permission", "authorization", "zgod", "zatwierdz", "security"},
    "permission": {"uprawnien", "authorization", "zgod", "zatwierdz", "security"},
    "gui": {"interfejs", "checklist", "ustawien"},
    "interfejs": {"gui", "checklist", "ustawien"},
    "checklist": {"gui", "interfejs", "test", "sprawdzen"},
    "test": {"checklist", "sprawdzen", "weryfikac", "pytest"},
    "uruchom": {"start", "health", "ready", "gotow", "endpoint", "api"},
    "start": {"uruchom", "health", "ready", "gotow", "endpoint", "api"},
    "dzial": {"health", "ready", "gotow", "zyw", "status", "endpoint"},
    "request": {"zadani", "health", "ready", "endpoint", "api"},
    "zadani": {"request", "health", "ready", "endpoint", "api"},
    "health": {"uruchom", "start", "gotow", "zyw", "status", "endpoint", "api"},
    "ready": {"health", "gotow", "uruchom", "status", "endpoint", "api"},
    "check": {"sprawdz", "health", "ready", "status", "endpoint", "api"},
    "application": {"aplikacj", "program", "service"},
    "launch": {"uruchom", "start", "health", "ready"},
    "requests": {"request", "zadani", "endpoint", "api"},
    "vision": {"obraz", "image", "zdjec", "fotograf", "zalacznik"},
    "analiz": {"analysis", "interpret", "vision", "obraz", "image"},
    "sprawdz": {"health", "ready", "status", "endpoint", "api", "check"},
    "przyjmow": {"request", "zadani", "endpoint", "api"},
}

_CONCEPT_CANONICAL_TERMS = {
    "wynik": "wynik",
    "wyniki": "wynik",
    "wynikow": "wynik",
    "wynikowy": "wynik",
    "raport": "raport",
    "raportu": "raport",
    "raporty": "raport",
    "podsumowanie": "podsumowanie",
    "podsumowaniem": "podsumowanie",
    "bezpieczenstwo": "bezpieczenstwo",
    "bezpieczenstwa": "bezpieczenstwo",
    "konfiguracja": "konfiguracja",
    "konfiguracji": "konfiguracja",
    "zdjecie": "zdjec",
    "zdjecia": "zdjec",
    "zdjeciu": "zdjec",
    "fotografia": "fotograf",
    "fotografie": "fotograf",
    "fotografii": "fotograf",
    "zgoda": "zgod",
    "zgode": "zgod",
    "zgody": "zgod",
    "zgoda": "zgod",
    "zatwierdzenie": "zatwierdz",
    "zatwierdzenia": "zatwierdz",
    "uprawnienie": "uprawnien",
    "uprawnienia": "uprawnien",
    "uprawnien": "uprawnien",
    "interfejsu": "interfejs",
    "interfejsem": "interfejs",
    "uruchomila": "uruchom",
    "uruchomilo": "uruchom",
    "uruchomienie": "uruchom",
    "dziala": "dzial",
    "dzialac": "dzial",
    "dzialanie": "dzial",
    "zadania": "zadani",
    "zadanie": "zadani",
    "analizuje": "analiz",
    "analizowac": "analiz",
    "analizowanie": "analiz",
    "analiza": "analiz",
    "analizy": "analiz",
    "opisuje": "opis",
    "opisywac": "opis",
    "sprawdzic": "sprawdz",
    "sprawdza": "sprawdz",
    "sprawdzenie": "sprawdz",
    "przyjmowac": "przyjmow",
}

_CONCEPT_STOPWORDS = {
    "a", "about", "and", "czy", "dla", "do", "jak", "jaki", "jakie",
    "jest", "ma", "musi", "na", "o", "oraz", "po", "plik", "pliki",
    "search", "szukaj", "the", "to", "w", "with", "znajdz", "z",
    "agent", "uzytkownik", "aplikacj", "system", "ich", "sie",
    "przy", "przez", "zawartosc", "moze", "opis", "przed", "danych",
}

_CONCEPT_IGNORED_DIRECTORIES = {
    ".git", ".venv", "venv", ".pytest_cache", "__pycache__",
    "node_modules", "vendor", "dist", "build",
}

_CONCEPT_DEFAULT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".py", ".js", ".ts", ".tsx",
    ".jsx", ".html", ".css", ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".conf", ".csv", ".xml", ".c", ".cpp", ".h",
}

_CONCEPT_MAX_FILE_SIZE = 2 * 1024 * 1024


_POLISH_SUFFIXES = (
    "owania", "owanie", "eniami", "eniem", "eniom", "enia",
    "aniu", "ania", "aniem", "ami", "ach", "owie", "owiec",
    "owi", "ego", "emu", "ych", "ymi", "ym", "ie", "i", "a",
    "e", "y", "u", "o",
)


def _stem_concept_term(term: str) -> str:
    if term in _CONCEPT_CANONICAL_TERMS:
        return _CONCEPT_CANONICAL_TERMS[term]

    if term in _CONCEPT_SYNONYMS or any(
        term in synonyms for synonyms in _CONCEPT_SYNONYMS.values()
    ):
        return term

    if len(term) <= 5:
        return term

    for suffix in _POLISH_SUFFIXES:
        if len(term) - len(suffix) >= 4 and term.endswith(suffix):
            return term[:-len(suffix)]
    return term


def _normalize_concept_text(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    tokens = []
    for token in re.findall(r"[a-z0-9]+", normalized):
        if len(token) <= 1:
            continue
        normalized_token = _stem_concept_term(token)
        if normalized_token not in _CONCEPT_STOPWORDS:
            tokens.append(normalized_token)
    return tokens


def _expand_concept_terms(tokens: list[str]) -> set[str]:
    terms = set(tokens)
    for token in tuple(terms):
        terms.update(_CONCEPT_SYNONYMS.get(token, set()))
    return terms


@_handle_errors
def search_files_by_concept(
    path: str,
    query: str,
    max_results: int = 20,
    extensions=None,
    recursive: bool = True,
):
    """Ranks text files by conceptual and lexical similarity to a query."""
    search_path = Path(path)

    if not query or not query.strip():
        return {
            "success": False,
            "error": "Query cannot be empty.",
        }

    if not search_path.exists():
        raise FileNotFoundError(str(search_path))

    if search_path.is_file():
        files = [search_path]
    elif search_path.is_dir():
        if recursive:
            candidates = []
            for root, directories, filenames in os.walk(search_path):
                directories[:] = [
                    directory
                    for directory in directories
                    if directory.casefold()
                    not in _CONCEPT_IGNORED_DIRECTORIES
                ]
                candidates.extend(
                    Path(root) / filename
                    for filename in filenames
                )
        else:
            candidates = search_path.iterdir()
        files = [entry for entry in candidates if entry.is_file()]
    else:
        return {
            "success": False,
            "error": "Provided path is not a file or directory.",
        }

    normalized_extensions = None
    if extensions is not None:
        normalized_extensions = {
            extension.lower()
            if extension.startswith(".")
            else f".{extension.lower()}"
            for extension in extensions
        }
    else:
        normalized_extensions = _CONCEPT_DEFAULT_EXTENSIONS

    documents = []
    skipped_files = []
    for file_path in files:
        if (
            normalized_extensions is not None
            and file_path.suffix.lower() not in normalized_extensions
        ):
            continue

        try:
            if file_path.stat().st_size > _CONCEPT_MAX_FILE_SIZE:
                continue
        except OSError:
            continue

        try:
            content = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            skipped_files.append({
                "path": str(file_path),
                "error": f"Cannot read file as UTF-8 text: {error}",
            })
            continue

        document_terms = _normalize_concept_text(content)
        documents.append({
            "path": str(file_path),
            "content": content,
            "terms": document_terms,
        })

    if not isinstance(max_results, int) or max_results < 1:
        return {
            "success": False,
            "error": "max_results must be a positive integer.",
        }

    original_query_terms = set(_normalize_concept_text(query))
    query_terms = _expand_concept_terms(original_query_terms)
    if not original_query_terms:
        return {
            "success": False,
            "error": "Query does not contain searchable terms.",
        }

    document_count = len(documents)
    document_frequency = {}
    for document in documents:
        for term in set(document["terms"]):
            document_frequency[term] = document_frequency.get(term, 0) + 1

    average_document_length = (
        sum(len(document["terms"]) for document in documents) / document_count
        if document_count
        else 1
    )
    matches = []
    normalized_query = " ".join(_normalize_concept_text(query))
    for document in documents:
        term_counts = {}
        for term in document["terms"]:
            term_counts[term] = term_counts.get(term, 0) + 1

        score = 0.0
        matched_terms = []
        for term in query_terms:
            frequency = term_counts.get(term, 0)
            if frequency:
                matched_terms.append(term)
                frequency_in_documents = document_frequency.get(term, 1)
                inverse_frequency = log(
                    1 + (document_count - frequency_in_documents + 0.5)
                    / (frequency_in_documents + 0.5)
                )
                document_length = len(document["terms"])
                length_ratio = (
                    frequency * 2.2
                    / (
                        frequency
                        + 1.2 * (
                            0.25
                            + 0.75
                            * document_length
                            / max(average_document_length, 1)
                        )
                    )
                )
                score += inverse_frequency * length_ratio * (
                    2.0 if term in original_query_terms else 0.4
                )

        original_matches = {
            term
            for term in original_query_terms
            if term in term_counts
        }
        if original_matches:
            score += 4.0 * len(original_matches) / len(original_query_terms)

        normalized_content = " ".join(document["terms"])
        if normalized_query and normalized_query in normalized_content:
            score += 5.0

        if not matched_terms:
            continue

        ranked_lines = []
        for line_number, line in enumerate(
            document["content"].splitlines(), start=1
        ):
            line_terms = set(_normalize_concept_text(line))
            line_matches = line_terms.intersection(matched_terms)
            if line_matches:
                direct_matches = line_terms.intersection(original_query_terms)
                line_score = (
                    2.0 * sum(
                        log(
                            1
                            + (document_count + 1)
                            / (document_frequency.get(term, 0) + 1)
                        )
                        for term in direct_matches
                    )
                    + 1.5 * sum(
                        log(
                            1
                            + (document_count + 1)
                            / (document_frequency.get(term, 0) + 1)
                        )
                        for term in line_matches - direct_matches
                    )
                )
                ranked_lines.append((
                    line_score,
                    line_number,
                    {
                        "line_number": line_number,
                        "line": line,
                    },
                ))

        ranked_lines.sort(key=lambda item: (-item[0], item[1]))
        matching_lines = [
            item[2]
            for item in ranked_lines[:3]
        ]

        matches.append({
            "path": document["path"],
            "score": round(score, 6),
            "matched_terms": sorted(matched_terms),
            "snippets": matching_lines,
        })

    matches.sort(
        key=lambda match: (-match["score"], match["path"].casefold())
    )
    matches = matches[:max_results]

    return {
        "success": True,
        "query": query,
        "matches_count": len(matches),
        "matches": matches,
        "skipped_files": skipped_files,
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
        list_directory, search_in_files, search_files_by_concept,
        get_file_info, find_files,
    )
}


# Rejestracja narzędzi w ToolHandle
def register_tools(tool_handle: ToolHandle) -> None:
    path_property = {
        "type": "string",
        "description": "Path to the file or directory.",
    }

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
                "Searches for a text string in files within a directory or a single file. "
                "Returns the file path, line number, and line content for each match. "
                "Skips files that cannot be read as UTF-8 text."
            ),
            "properties": {
                "path": path_property,
                "text": {
                    "type": "string",
                    "description": "Text to search for.",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": (
                        "If true, the search is case-sensitive. "
                        "Defaults to false (case-insensitive)."
                    ),
                },
            },
            "required": ["path", "text"],
            "risk": ("read",),
            "read_path_args": ("path",),
        },
        {
            "name": "search_files_by_concept",
            "description": (
                "Finds text files by content concepts, keywords, and common related "
                "terms instead of by filename. Ranks matching files and returns "
                "UTF-8 text snippets. Use when the requested file is described by "
                "what it contains or what it concerns."
            ),
            "properties": {
                "path": path_property,
                "query": {
                    "type": "string",
                    "description": (
                        "A description or set of concepts to find in file contents."
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": (
                        "Maximum number of ranked files to return. Defaults to 20."
                    ),
                },
                "extensions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional allowed extensions, such as ['.txt', '.md']. "
                        "The leading dot is optional."
                    ),
                },
                "recursive": {
                    "type": "boolean",
                    "description": (
                        "Whether to search subdirectories. Defaults to true."
                    ),
                },
            },
            "required": ["path", "query"],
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
        tool_handle.register_function(name, AVAILABLE_FILE_TOOLS[name])
