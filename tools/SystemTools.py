"""Narzędzia sesji systemowej (blokada ekranu)."""
from __future__ import annotations

import os
from typing import Any

from handlers.ToolHandle import ToolHandle
from tools.PeripheralCommon import (
    PeripheralError,
    failure,
    is_linux,
    is_windows,
    run_cmd,
    success,
    which,
)


def _linux_lock() -> str:
    candidates: list[tuple[str, list[str]]] = []
    if which("loginctl"):
        args = ["loginctl", "lock-session"]
        session_id = os.environ.get("XDG_SESSION_ID")
        if session_id:
            args.append(session_id)
        candidates.append(("loginctl", args))
    if which("xdg-screensaver"):
        candidates.append(("xdg-screensaver", ["xdg-screensaver", "lock"]))
    if which("gnome-screensaver-command"):
        candidates.append(("gnome-screensaver-command", ["gnome-screensaver-command", "-l"]))

    if not candidates:
        raise PeripheralError(
            "No screen locking tool was found.",
            hint="Install logind (loginctl) or a desktop locker exposing xdg-screensaver.",
        )

    errors: list[str] = []
    for backend, args in candidates:
        try:
            result = run_cmd(args, timeout=5.0)
        except PeripheralError as error:
            errors.append(str(error))
            continue
        if result.returncode == 0:
            return backend
        detail = (result.stderr or result.stdout or "").strip()
        errors.append(f"{backend}: {detail or 'unknown error'}")

    raise PeripheralError(
        f"Could not lock the screen: {'; '.join(errors)}",
        hint="Check that the current desktop session supports locking.",
    )


def _windows_lock() -> str:
    result = run_cmd(["rundll32.exe", "user32.dll,LockWorkStation"], timeout=5.0)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise PeripheralError(f"Could not lock the screen: {detail or 'unknown error'}")
    return "LockWorkStation"


def lock_screen() -> dict[str, Any]:
    """Blokuje bieżącą sesję pulpitu."""
    try:
        if is_linux():
            backend = _linux_lock()
        elif is_windows():
            backend = _windows_lock()
        else:
            return failure(
                "Screen locking is not supported on this platform.",
                hint="Supported platforms are Windows and Linux.",
            )
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not lock the screen: {error}")

    return success(backend=backend)


SYSTEM_TOOL_DEFINITIONS = [
    {
        "name": "lock_screen",
        "description": "Locks the current desktop session.",
        "properties": {},
        "required": [],
        "risk": ("write",),
    },
]

AVAILABLE_SYSTEM_TOOLS = {
    "lock_screen": lock_screen,
}


def register_tools(tool_handle: ToolHandle) -> None:
    """Rejestruje narzędzia sesji systemowej."""
    for definition in SYSTEM_TOOL_DEFINITIONS:
        tool_handle.create_tool(**definition)
    for name, function in AVAILABLE_SYSTEM_TOOLS.items():
        tool_handle.register_function(name, function)
