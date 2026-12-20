"""Narzędzia systemowego schowka (tekst) dla Linux i Windows."""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Any

from handlers.ToolHandle import ToolHandle
from tools.PeripheralCommon import (
    PeripheralError,
    failure,
    is_linux,
    is_wayland,
    is_windows,
    run_cmd,
    run_powershell,
    success,
    which,
)

DEFAULT_MAX_CHARS = 2000
MAX_READ_CHARS = 10000
MAX_WRITE_CHARS = 100000

_WINDOWS_READ_SCRIPT = (
    "$text = Get-Clipboard -Raw; "
    "if ($null -eq $text) { $text = '' }; "
    "[Console]::Out.Write($text)"
)
_WINDOWS_WRITE_SCRIPT = "Set-Clipboard -Value ([Console]::In.ReadToEnd())"


def _command_candidates(read: bool) -> list[tuple[str, list[str]]]:
    if read:
        wayland = ("wl-paste", ["wl-paste", "--no-newline"])
        xclip = ("xclip", ["xclip", "-selection", "clipboard", "-o"])
        xsel = ("xsel", ["xsel", "--clipboard", "--output"])
    else:
        wayland = ("wl-copy", ["wl-copy"])
        xclip = ("xclip", ["xclip", "-selection", "clipboard", "-i"])
        xsel = ("xsel", ["xsel", "--clipboard", "--input"])
    if is_wayland():
        return [wayland, xclip, xsel]
    return [xclip, xsel, wayland]


def _linux_read_text() -> tuple[str, str]:
    available = [
        (program, args) for program, args in _command_candidates(True)
        if which(program)
    ]
    if not available:
        raise PeripheralError(
            "No Linux clipboard tool was found.",
            hint="Install wl-clipboard (Wayland) or xclip/xsel (X11).",
        )
    last_error = ""
    for program, args in available:
        try:
            result = run_cmd(args, timeout=5.0)
        except PeripheralError as error:
            last_error = str(error)
            continue
        if result.returncode == 0:
            return result.stdout, program
        last_error = (result.stderr or result.stdout or "").strip() or f"{program} failed"
    raise PeripheralError(
        f"Could not read clipboard text: {last_error or 'unknown error'}",
        hint="Check that a display server is available and the clipboard tool works.",
    )


def _run_clipboard_writer(
    program: str,
    args: list[str],
    content: str,
    *,
    timeout: float = 2.0,
) -> str:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    stderr_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.DEVNULL,
        "stderr": stderr_file,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "creationflags": creationflags,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    try:
        process = subprocess.Popen(args, **popen_kwargs)
    except FileNotFoundError as error:
        stderr_file.close()
        raise PeripheralError(
            f"Command not found: {args[0]}.",
            hint="Install the required clipboard package or make the command available in PATH.",
        ) from error
    except OSError as error:
        stderr_file.close()
        raise PeripheralError(f"Could not run {args[0]}: {error}") from error

    try:
        if process.stdin is not None:
            try:
                process.stdin.write(content)
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    process.stdin.close()
                except OSError:
                    pass
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return "daemon"
        if returncode == 0:
            return "ok"
        try:
            stderr_file.seek(0)
            detail = stderr_file.read().strip()
        except OSError:
            detail = ""
        raise PeripheralError(
            f"{program} failed: {detail or f'exit code {returncode}'}"
        )
    finally:
        try:
            stderr_file.close()
        except OSError:
            pass


def _linux_write_text(content: str) -> str:
    available = [
        (program, args) for program, args in _command_candidates(False)
        if which(program)
    ]
    if not available:
        raise PeripheralError(
            "No Linux clipboard tool was found.",
            hint="Install wl-clipboard (Wayland) or xclip/xsel (X11).",
        )
    last_error = ""
    for program, args in available:
        try:
            status = _run_clipboard_writer(program, args, content)
        except PeripheralError as error:
            last_error = str(error)
            continue
        if status in ("ok", "daemon"):
            return program
    raise PeripheralError(
        f"Could not write clipboard text: {last_error or 'unknown error'}",
        hint="Check that a display server is available and the clipboard tool works.",
    )


def _windows_read_text() -> tuple[str, str]:
    text = run_powershell(_WINDOWS_READ_SCRIPT, timeout=5.0, sta=True, strip=False)
    return text, "powershell"


def _windows_write_text(content: str) -> str:
    run_powershell(
        _WINDOWS_WRITE_SCRIPT,
        timeout=5.0,
        input_text=content,
        sta=True,
    )
    return "powershell"


def get_clipboard(max_chars: int = DEFAULT_MAX_CHARS) -> dict[str, Any]:
    """Odczytuje tekst ze schowka (z limitem znaków)."""
    if isinstance(max_chars, bool):
        return failure("max_chars must be a positive integer.")
    try:
        max_chars = int(max_chars)
    except (TypeError, ValueError):
        return failure("max_chars must be a positive integer.")
    if max_chars <= 0:
        return failure("max_chars must be a positive integer.")
    if max_chars > MAX_READ_CHARS:
        return failure(
            f"max_chars must not exceed {MAX_READ_CHARS}.",
            hint="Read smaller chunks of the clipboard.",
        )

    try:
        if is_windows():
            text, backend = _windows_read_text()
        elif is_linux():
            text, backend = _linux_read_text()
        else:
            return failure(
                "Clipboard access is not supported on this platform.",
                hint="Supported platforms are Windows and Linux.",
            )
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not read the clipboard: {error}")

    length = len(text)
    return success(
        content=text[:max_chars],
        length=length,
        truncated=length > max_chars,
        backend=backend,
    )


def set_clipboard(content: str) -> dict[str, Any]:
    """Ustawia tekst w schowku systemowym."""
    if not isinstance(content, str):
        return failure("Clipboard content must be a string.")
    if len(content) > MAX_WRITE_CHARS:
        return failure(
            f"Clipboard content exceeds {MAX_WRITE_CHARS} characters.",
            hint=f"Write at most {MAX_WRITE_CHARS} characters.",
        )

    try:
        if is_windows():
            backend = _windows_write_text(content)
        elif is_linux():
            backend = _linux_write_text(content)
        else:
            return failure(
                "Clipboard access is not supported on this platform.",
                hint="Supported platforms are Windows and Linux.",
            )
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not write to the clipboard: {error}")

    return success(length=len(content), backend=backend)


CLIPBOARD_TOOL_DEFINITIONS = [
    {
        "name": "get_clipboard",
        "description": "Reads clipboard text with a character limit.",
        "properties": {
            "max_chars": {
                "type": "integer",
                "description": (
                    f"Maximum characters to return (default {DEFAULT_MAX_CHARS}, "
                    f"max {MAX_READ_CHARS})."
                ),
                "default": DEFAULT_MAX_CHARS,
                "minimum": 1,
                "maximum": MAX_READ_CHARS,
            },
        },
        "required": [],
        "risk": ("read",),
        "policy": "ask",
    },
    {
        "name": "set_clipboard",
        "description": "Writes text to the clipboard.",
        "properties": {
            "content": {
                "type": "string",
                "description": f"Text to copy (max {MAX_WRITE_CHARS} characters).",
            },
        },
        "required": ["content"],
        "risk": ("write",),
        "policy": "ask",
    },
]

AVAILABLE_CLIPBOARD_TOOLS = {
    "get_clipboard": get_clipboard,
    "set_clipboard": set_clipboard,
}


def register_tools(tool_handle: ToolHandle) -> None:
    """Rejestruje narzędzia schowka."""
    for definition in CLIPBOARD_TOOL_DEFINITIONS:
        tool_handle.create_tool(**definition)
    for name, function in AVAILABLE_CLIPBOARD_TOOLS.items():
        tool_handle.register_function(name, function)
