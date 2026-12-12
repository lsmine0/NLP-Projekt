"""Wspólne helpery dla narzędzi peryferyjnych (jasność, audio, druk, screenshot).

Moduł nie importuje opcjonalnych bibliotek na poziomie modułu. Dzięki temu brak
``screen_brightness_control``, ``mss`` albo ``pycaw`` nie blokuje startu aplikacji:
narzędzie zwraca wtedy czytelny błąd z podpowiedzią, co zainstalować.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
from typing import Any

from handlers.ToolHandle import ToolHandle

# Formaty, które v1 umie wydrukować bez konwersji.
SUPPORTED_PRINT_FORMATS = (".pdf", ".txt", ".png", ".jpg", ".jpeg")


class PeripheralError(RuntimeError):
    """Błąd backendu peryferyjnego z czytelnym komunikatem dla modelu."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        text = message
        if hint:
            text = f"{message} Hint: {hint}"
        super().__init__(text)
        self.hint = hint


def platform_name() -> str:
    """Zwraca ``windows``, ``linux``, ``darwin`` albo nazwę systemu."""
    system = platform.system().lower()
    return {"win32": "windows", "windows": "windows"}.get(system, system)


def is_windows() -> bool:
    return platform_name() == "windows"


def is_linux() -> bool:
    return platform_name() == "linux"


def which(command: str) -> str | None:
    return shutil.which(command)


def module_available(name: str) -> bool:
    """Sprawdza dostępność modułu bez jego importowania (szybkie i bezpieczne)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def run_cmd(
    args: list[str],
    *,
    timeout: float = 8.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Uruchamia komendę bez ``shell=True`` i zwraca CompletedProcess.

    Wszystkie argumenty są osobnymi elementami listy, więc nazwy drukarek,
    ścieżki i inne wartości nie mogą wstrzyknąć poleceń powłoki.
    """
    if not args:
        raise PeripheralError("Empty command.")

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            creationflags=creationflags,
        )
    except FileNotFoundError as error:
        raise PeripheralError(
            f"Command not found: {args[0]}.",
            hint="Install the required system package or make the command available in PATH.",
        ) from error
    except subprocess.TimeoutExpired as error:
        raise PeripheralError(
            f"Command timed out after {timeout:g}s: {args[0]}."
        ) from error
    except OSError as error:
        raise PeripheralError(f"Could not run {args[0]}: {error}") from error


def failure(message: str, *, hint: str | None = None) -> dict[str, Any]:
    """Wynik błędu w formacie zrozumiałym dla ToolHandle.

    ToolHandle zachowuje na błędzie tylko pole ``error``, dlatego podpowiedź
    doklejamy do komunikatu zamiast dokładać osobne pole, które zostałoby zgubione.
    """
    text = message if not hint else f"{message} Hint: {hint}"
    return {"success": False, "error": text}


def success(**fields: Any) -> dict[str, Any]:
    return {"success": True, **fields}


def detect_capabilities() -> dict[str, Any]:
    """Lekka detekcja backendów - bez odpytywania sprzętu i bez długich timeoutów."""
    system = platform_name()
    commands = {
        name: which(name)
        for name in (
            "pactl", "wpctl", "amixer", "lp", "lpstat", "cancel",
            "powershell", "pwsh", "grim", "gnome-screenshot", "spectacle",
            "screencapture", "brightnessctl", "light", "xrandr", "ddcutil",
        )
    }
    modules = {
        name: module_available(name)
        for name in ("screen_brightness_control", "mss", "pycaw")
    }

    brightness_backend = "screen_brightness_control" if modules["screen_brightness_control"] else None
    brightness_tools = [
        name for name in ("brightnessctl", "light", "xrandr", "ddcutil")
        if commands[name]
    ]

    screenshot_backends: list[str] = []
    if modules["mss"]:
        screenshot_backends.append("mss")
    for name in ("grim", "gnome-screenshot", "spectacle", "screencapture"):
        if commands[name]:
            screenshot_backends.append(name)

    if system == "windows":
        audio_backend = "pycaw" if modules["pycaw"] else None
    elif system == "linux":
        audio_backend = next(
            (name for name in ("pactl", "wpctl", "amixer") if commands[name]),
            None,
        )
    else:
        audio_backend = None

    if system == "windows":
        printing_backend = "powershell" if (commands["powershell"] or commands["pwsh"]) else None
    elif system == "linux":
        printing_backend = "cups" if (commands["lp"] and commands["lpstat"]) else None
    else:
        printing_backend = None

    notes: list[str] = []
    if system == "linux" and os.environ.get("WAYLAND_DISPLAY"):
        notes.append(
            "Wayland detected: mss may return a black image; grim, gnome-screenshot "
            "or spectacle is used as a fallback."
        )
    if system == "windows":
        notes.append(
            "Windows shell printing uses the default printer only and may show the "
            "application's print dialog."
        )

    return {
        "platform": system,
        "brightness": {
            "available": bool(brightness_backend),
            "backend": brightness_backend,
            "system_tools": brightness_tools,
        },
        "screenshot": {
            "available": bool(screenshot_backends),
            "backends": screenshot_backends,
        },
        "audio": {
            "available": bool(audio_backend),
            "backend": audio_backend,
        },
        "printing": {
            "available": bool(printing_backend),
            "backend": printing_backend,
            "formats": list(SUPPORTED_PRINT_FORMATS),
        },
        "notes": notes,
    }


def get_peripheral_capabilities() -> dict[str, Any]:
    """Zwraca dostępne backendy peryferyjne na tej maszynie."""
    return success(capabilities=detect_capabilities())


def register_capabilities_tool(tool_handle: ToolHandle) -> None:
    """Rejestruje meta-narzędzie ``get_peripheral_capabilities``."""
    tool_handle.create_tool(
        name="get_peripheral_capabilities",
        description="Reports available peripheral backends.",
        properties={},
        required=[],
        risk=("read",),
    )
    tool_handle.register_function(
        "get_peripheral_capabilities", get_peripheral_capabilities
    )
