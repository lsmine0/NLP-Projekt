"""Narzędzia drukowania dla Windows i Linux (v1: PDF, TXT, PNG/JPEG).

Linux używa CUPS (``lp``/``lpstat``/``cancel``). Windows używa PowerShell
(``Get-CimInstance Win32_Printer``, ``Start-Process -Verb Print``,
``Remove-PrintJob``). Formaty biurowe (DOC/DOCX) nie są konwertowane w v1.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from handlers.ToolHandle import ToolHandle
from tools.PeripheralCommon import (
    SUPPORTED_PRINT_FORMATS,
    PeripheralError,
    failure,
    is_linux,
    is_windows,
    run_cmd,
    success,
    which,
)

_PRINTER_LINE_RE = re.compile(r"^printer\s+(\S+)\s+(.*)$")
_JOB_ID_RE = re.compile(r"request id is\s+(\S+)", re.IGNORECASE)
_PAGES_RE = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")
_OFFICE_FORMATS = {".doc", ".docx", ".odt", ".rtf"}
_DUPLEX_MAP = {
    "simplex": "one-sided",
    "long-edge": "two-sided-long-edge",
    "short-edge": "two-sided-short-edge",
}
_PRINTER_STATUS = {
    1: "other",
    2: "unknown",
    3: "idle",
    4: "printing",
    5: "warmup",
    6: "stopped",
    7: "offline",
}


def _powershell(
    script: str,
    *,
    timeout: float = 10.0,
    env: dict[str, str] | None = None,
) -> str:
    executable = which("powershell") or which("pwsh")
    if not executable:
        raise PeripheralError(
            "PowerShell was not found.",
            hint="Windows PowerShell is required for printing support.",
        )
    prefix = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
    result = run_cmd(
        [executable, "-NoProfile", "-NonInteractive", "-Command", prefix + script],
        timeout=timeout,
        env=env,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise PeripheralError(f"PowerShell command failed: {detail or 'unknown error'}")
    return result.stdout.strip()


def _linux_printers() -> list[dict[str, Any]]:
    if not which("lpstat"):
        raise PeripheralError(
            "CUPS 'lpstat' was not found.",
            hint="Install cups-client (Linux).",
        )

    result = run_cmd(["lpstat", "-p"], timeout=5.0)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        if "no destinations" in detail.lower():
            return []
        raise PeripheralError(f"lpstat failed: {detail or 'unknown error'}")

    printers = []
    for line in result.stdout.splitlines():
        match = _PRINTER_LINE_RE.match(line.strip())
        if match:
            printers.append({
                "name": match.group(1),
                "status": match.group(2).strip().rstrip("."),
                "default": False,
            })

    default = run_cmd(["lpstat", "-d"], timeout=5.0)
    if default.returncode == 0:
        match = re.search(r":\s*(\S+)\s*$", default.stdout.strip())
        if match:
            for printer in printers:
                printer["default"] = printer["name"] == match.group(1)
    return printers


def _windows_printers() -> list[dict[str, Any]]:
    output = _powershell(
        "Get-CimInstance Win32_Printer | "
        "Select-Object Name,Default,PrinterStatus,WorkOffline | "
        "ConvertTo-Json -Compress"
    )
    if not output:
        return []
    try:
        data = json.loads(output)
    except json.JSONDecodeError as error:
        raise PeripheralError(f"Could not parse the Windows printer list: {error}") from error

    if isinstance(data, dict):
        data = [data]
    printers = []
    for item in data:
        status_number = item.get("PrinterStatus")
        printers.append({
            "name": item.get("Name", ""),
            "status": _PRINTER_STATUS.get(status_number, str(status_number or "unknown")),
            "default": bool(item.get("Default")),
            "offline": bool(item.get("WorkOffline")),
        })
    return printers


def list_printers() -> dict[str, Any]:
    """Listuje drukarki dostępne w systemie."""
    try:
        if is_linux():
            printers = _linux_printers()
        elif is_windows():
            printers = _windows_printers()
        else:
            return failure(
                "Printing is not supported on this platform.",
                hint="Supported platforms are Windows and Linux.",
            )
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not list printers: {error}")

    return success(printers=printers, count=len(printers))


def _validate_print_file(path: str) -> tuple[Path | None, dict[str, Any] | None]:
    if not path:
        return None, failure("path is required.")
    try:
        file_path = Path(path)
    except (TypeError, ValueError):
        return None, failure("path must be a valid file path.")
    if not file_path.exists():
        return None, failure(f"File not found: {file_path}")
    if not file_path.is_file():
        return None, failure(f"Path is not a file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in _OFFICE_FORMATS:
        return None, failure(
            f"Unsupported format '{suffix}'. Document conversion is not available in v1.",
            hint=(
                "Convert the file to PDF first (Word/LibreOffice 'Print to PDF') "
                "and print the PDF."
            ),
        )
    if suffix not in SUPPORTED_PRINT_FORMATS:
        supported = ", ".join(SUPPORTED_PRINT_FORMATS)
        return None, failure(
            f"Unsupported format '{suffix or '(none)'}'.",
            hint=f"Supported formats: {supported}.",
        )
    return file_path, None


def print_document(
    path: str,
    printer: str | None = None,
    copies: int = 1,
    pages: str | None = None,
    duplex: str | None = None,
) -> dict[str, Any]:
    """Drukuje PDF/TXT/obraz. Bez konwersji formatów biurowych."""
    printer = str(printer).strip() if printer is not None else None
    if not printer:
        printer = None
    file_path, error = _validate_print_file(path)
    if error is not None:
        return error

    if isinstance(copies, bool):
        return failure("Copies must be a positive integer.")
    try:
        copies = int(copies)
    except (TypeError, ValueError):
        return failure("Copies must be a positive integer.")
    if copies < 1:
        return failure("Copies must be a positive integer.")

    if pages is not None:
        pages = str(pages).strip()
        if pages and not _PAGES_RE.fullmatch(pages):
            return failure(
                "Pages must look like '1-3' or '1,3,5-7'.",
                hint="Page ranges are passed directly to CUPS on Linux.",
            )

    duplex = str(duplex or "simplex").strip().lower()
    if duplex not in _DUPLEX_MAP:
        return failure(
            f"Unsupported duplex value '{duplex}'.",
            hint="Use 'simplex', 'long-edge' or 'short-edge'.",
        )

    try:
        if is_linux():
            if not which("lp"):
                return failure(
                    "CUPS 'lp' was not found.",
                    hint="Install cups-client (Linux).",
                )
            args = ["lp"]
            if printer:
                args.extend(["-d", printer])
            if copies != 1:
                args.extend(["-n", str(copies)])
            if pages:
                args.extend(["-P", pages])
            if duplex != "simplex":
                args.extend(["-o", f"sides={_DUPLEX_MAP[duplex]}"])
            args.append(str(file_path))

            result = run_cmd(args, timeout=30.0)
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                return failure(f"Printing failed: {detail or 'unknown error'}")
            match = _JOB_ID_RE.search(result.stdout)
            return success(
                path=str(file_path),
                job_id=match.group(1) if match else None,
                printer=printer or "default",
                copies=copies,
                pages=pages or "all",
                duplex=duplex,
                backend="cups",
            )

        if is_windows():
            if printer:
                return failure(
                    "Selecting a printer is not supported on Windows in v1.",
                    hint="Set the desired printer as the system default first.",
                )
            if copies != 1 or pages or duplex != "simplex":
                return failure(
                    "Copies, page ranges and duplex are not supported on Windows in v1.",
                    hint="Use the system print dialog or a PDF tool for these options.",
                )

            env = os.environ.copy()
            env["NLP_PRINT_FILE"] = str(file_path)
            _powershell(
                "Start-Process -FilePath $env:NLP_PRINT_FILE -Verb Print",
                timeout=15.0,
                env=env,
            )
            return success(
                path=str(file_path),
                job_id=None,
                printer="default",
                copies=1,
                pages="all",
                duplex="simplex",
                backend="windows_shell_print",
                note=(
                    "Windows shell printing is best-effort: it uses the default "
                    "printer and may show the application's print dialog."
                ),
            )
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Printing failed: {error}")

    return failure(
        "Printing is not supported on this platform.",
        hint="Supported platforms are Windows and Linux.",
    )


def cancel_print_job(job_id: str, printer: str | None = None) -> dict[str, Any]:
    """Anuluje zlecenie druku po ID."""
    job_id = str(job_id or "").strip()
    if not job_id:
        return failure("job_id is required.")

    try:
        if is_linux():
            if not which("cancel"):
                return failure(
                    "CUPS 'cancel' was not found.",
                    hint="Install cups-client (Linux).",
                )
            args = ["cancel"]
            if printer:
                args.extend(["-d", printer])
            args.append(job_id)
            result = run_cmd(args, timeout=10.0)
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                return failure(f"Could not cancel the print job: {detail or 'unknown error'}")
            return success(job_id=job_id, printer=printer or "default", backend="cups")

        if is_windows():
            if not printer:
                return failure(
                    "On Windows, 'printer' is required to cancel a print job.",
                    hint="Call list_printers to get the printer name.",
                )
            if not job_id.isdigit():
                return failure("On Windows, job_id must be the numeric print job ID.")
            env = os.environ.copy()
            env["NLP_PRINTER"] = printer
            env["NLP_JOB_ID"] = job_id
            _powershell(
                "Remove-PrintJob -PrinterName $env:NLP_PRINTER -ID $env:NLP_JOB_ID",
                timeout=10.0,
                env=env,
            )
            return success(job_id=job_id, printer=printer, backend="powershell")
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not cancel the print job: {error}")

    return failure(
        "Printing is not supported on this platform.",
        hint="Supported platforms are Windows and Linux.",
    )


PRINT_TOOL_DEFINITIONS = [
    {
        "name": "list_printers",
        "description": "Lists installed printers and status.",
        "properties": {},
        "required": [],
        "risk": ("read",),
    },
    {
        "name": "print_document",
        "description": "Prints PDF, TXT, PNG or JPEG files.",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the PDF, TXT or image file.",
            },
            "printer": {
                "type": "string",
                "description": "Optional printer name from list_printers.",
            },
            "copies": {
                "type": "integer",
                "description": "Number of copies (Linux only). Defaults to 1.",
            },
            "pages": {
                "type": "string",
                "description": "Page range such as '1-3' or '1,3,5-7' (Linux only).",
            },
            "duplex": {
                "type": "string",
                "enum": ["simplex", "long-edge", "short-edge"],
                "description": "Duplex mode (Linux only).",
            },
        },
        "required": ["path"],
        "risk": ("write",),
        "read_path_args": ("path",),
    },
    {
        "name": "cancel_print_job",
        "description": "Cancels a print job by ID.",
        "properties": {
            "job_id": {
                "type": "string",
                "description": "Job ID returned by print_document or the system queue.",
            },
            "printer": {
                "type": "string",
                "description": "Printer name (required on Windows).",
            },
        },
        "required": ["job_id"],
        "risk": ("write",),
    },
]

AVAILABLE_PRINT_TOOLS = {
    "list_printers": list_printers,
    "print_document": print_document,
    "cancel_print_job": cancel_print_job,
}


def register_tools(tool_handle: ToolHandle) -> None:
    """Rejestruje narzędzia drukowania."""
    for definition in PRINT_TOOL_DEFINITIONS:
        tool_handle.create_tool(**definition)
    for name, function in AVAILABLE_PRINT_TOOLS.items():
        tool_handle.register_function(name, function)
