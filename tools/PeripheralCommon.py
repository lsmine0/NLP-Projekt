"""Wspólne helpery dla narzędzi peryferyjnych (jasność, audio, druk, screenshot).

Moduł nie importuje opcjonalnych bibliotek na poziomie modułu. Dzięki temu brak
``screen_brightness_control``, ``mss`` albo ``pycaw`` nie blokuje startu aplikacji:
narzędzie zwraca wtedy czytelny błąd z podpowiedzią, co zainstalować.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import platform
import shutil
import subprocess
from typing import Any

try:
    import grp
    import pwd
except ImportError:
    grp = None
    pwd = None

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


def is_wayland() -> bool:
    return bool(os.environ.get("WAYLAND_DISPLAY")) or (
        os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    )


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
    input_text: str | None = None,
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
            input=input_text,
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


def run_powershell(
    script: str,
    *,
    timeout: float = 10.0,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    sta: bool = False,
    strip: bool = True,
) -> str:
    executable = which("powershell") or which("pwsh")
    if not executable:
        raise PeripheralError(
            "PowerShell was not found.",
            hint="Windows PowerShell is required for this tool on Windows.",
        )
    prefix = (
        "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
        "[Console]::InputEncoding=[System.Text.Encoding]::UTF8; "
    )
    args = [executable, "-NoProfile", "-NonInteractive"]
    if sta:
        args.append("-STA")
    args.extend(["-Command", prefix + script])
    kwargs: dict[str, Any] = {"timeout": timeout, "env": env}
    if input_text is not None:
        kwargs["input_text"] = input_text
    result = run_cmd(args, **kwargs)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise PeripheralError(f"PowerShell command failed: {detail or 'unknown error'}")
    return result.stdout.strip() if strip else result.stdout


def failure(message: str, *, hint: str | None = None) -> dict[str, Any]:
    """Wynik błędu w formacie zrozumiałym dla ToolHandle.

    ToolHandle zachowuje na błędzie tylko pole ``error``, dlatego podpowiedź
    doklejamy do komunikatu zamiast dokładać osobne pole, które zostałoby zgubione.
    """
    text = message if not hint else f"{message} Hint: {hint}"
    return {"success": False, "error": text}


def success(**fields: Any) -> dict[str, Any]:
    return {"success": True, **fields}


def _i2c_diagnostics() -> dict[str, Any]:
    paths = sorted(glob.glob("/dev/i2c-*"))
    devices = [{"path": path, "accessible": os.access(path, os.R_OK | os.W_OK)} for path in paths]

    group_exists = False
    user_in_group: bool | None = None
    session_in_group: bool | None = None

    if grp is not None and pwd is not None:
        try:
            group = grp.getgrnam("i2c")
        except KeyError:
            group = None
        except OSError:
            group = None

        if group is not None:
            group_exists = True
            try:
                user = pwd.getpwuid(os.getuid())
                gids = os.getgrouplist(user.pw_name, user.pw_gid)
                user_in_group = group.gr_gid in gids
            except (KeyError, OSError, AttributeError):
                user_in_group = None
            try:
                session_in_group = group.gr_gid in os.getgroups()
            except OSError:
                session_in_group = None

    return {
        "devices": devices,
        "group_exists": group_exists,
        "user_in_group": user_in_group,
        "session_in_group": session_in_group,
    }


def brightness_diagnostics() -> dict[str, Any]:
    if not is_linux():
        return {}

    backlight_dir = "/sys/class/backlight"
    interfaces: list[str] = []
    if os.path.isdir(backlight_dir):
        try:
            interfaces = sorted(os.listdir(backlight_dir))
        except OSError:
            interfaces = []

    return {
        "backlight_directory": backlight_dir,
        "backlight_interfaces": interfaces,
        "i2c": _i2c_diagnostics(),
    }


def brightness_hint(diagnostics: dict[str, Any] | None = None) -> str | None:
    if not is_linux():
        return None
    data = diagnostics if diagnostics is not None else brightness_diagnostics()
    backlight = data.get("backlight_interfaces") or []
    i2c = data.get("i2c") or {}
    devices = i2c.get("devices") or []
    readable = [item for item in devices if item.get("accessible")]

    if readable:
        return (
            "External displays via /dev/i2c-* are accessible, but no display responded. "
            "Check that DDC/CI is enabled in the monitor OSD, that the cable/dock/KVM "
            "passes DDC/CI, and run 'ddcutil detect'."
        )
    if devices:
        if i2c.get("user_in_group") is False:
            return (
                "No usable display backlight was found and /dev/i2c-* is not accessible. "
                "Add your user to the i2c group: sudo usermod -aG i2c \"$USER\"; install "
                "the udev rule, then log out and back in (see README: DDC/CI on Linux)."
            )
        if i2c.get("user_in_group") and i2c.get("session_in_group") is False:
            return (
                "Your user is in the i2c group, but this session has not picked it up. "
                "Log out and log in again."
            )
        if not i2c.get("group_exists"):
            return (
                "No usable display backlight was found and /dev/i2c-* is inaccessible. "
                "Create the i2c group, install the udev rule, add your user and log out/in "
                "(see README: DDC/CI on Linux)."
            )
        return (
            "/dev/i2c-* exists but is not accessible by the current user. Check permissions "
            "with 'ls -l /dev/i2c-*' (see README: DDC/CI on Linux)."
        )
    if backlight:
        return (
            "A kernel backlight interface exists under /sys/class/backlight, but brightness "
            "control could not read it. Check the brightness backend or permissions."
        )
    return (
        "No /sys/class/backlight interface and no /dev/i2c-* devices were found. "
        "This machine has no supported brightness interface; check that DDC/CI is enabled "
        "in the monitor OSD and that the i2c-dev module is available."
    )


def detect_capabilities() -> dict[str, Any]:
    """Lekka detekcja backendów - bez odpytywania sprzętu i bez długich timeoutów."""
    system = platform_name()
    commands = {
        name: which(name)
        for name in (
            "pactl", "wpctl", "amixer", "lp", "lpstat", "cancel",
            "powershell", "pwsh", "grim", "gnome-screenshot", "spectacle",
            "screencapture", "brightnessctl", "light", "xrandr", "ddcutil",
            "notify-send", "wl-copy", "wl-paste", "xclip", "xsel",
            "playerctl", "loginctl", "xdg-screensaver", "gnome-screensaver-command",
        )
    }
    modules = {
        name: module_available(name)
        for name in ("screen_brightness_control", "mss", "pycaw")
    }
    has_powershell = bool(commands["powershell"] or commands["pwsh"])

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
        audio_output_backend = "pycaw+policy_config" if modules["pycaw"] else None
    elif system == "linux":
        audio_backend = next(
            (name for name in ("pactl", "wpctl", "amixer") if commands[name]),
            None,
        )
        audio_output_backend = "pactl" if commands["pactl"] else None
    else:
        audio_backend = None
        audio_output_backend = None

    if system == "windows":
        printing_backend = "powershell" if has_powershell else None
    elif system == "linux":
        printing_backend = "cups" if (commands["lp"] and commands["lpstat"]) else None
    else:
        printing_backend = None

    if system == "windows":
        notification_backend = "powershell_toast" if has_powershell else None
    elif system == "linux":
        notification_backend = "notify-send" if commands["notify-send"] else None
    else:
        notification_backend = None

    clipboard_backends: list[str] = []
    if system == "windows":
        if has_powershell:
            clipboard_backends.append("powershell")
    elif system == "linux":
        if commands["wl-copy"] and commands["wl-paste"]:
            clipboard_backends.append("wl-clipboard")
        if commands["xclip"]:
            clipboard_backends.append("xclip")
        if commands["xsel"]:
            clipboard_backends.append("xsel")

    if system == "windows":
        media_backend = "smtc" if has_powershell else None
    elif system == "linux":
        media_backend = "playerctl" if commands["playerctl"] else None
    else:
        media_backend = None

    if system == "windows":
        lock_backend = "LockWorkStation"
    elif system == "linux":
        lock_backend = next(
            (
                name for name in ("loginctl", "xdg-screensaver", "gnome-screensaver-command")
                if commands[name]
            ),
            None,
        )
    else:
        lock_backend = None

    notes: list[str] = []
    if system == "linux" and is_wayland():
        notes.append(
            "Wayland detected: mss may return a black image; grim, gnome-screenshot "
            "or spectacle is used as a fallback."
        )
    if system == "windows":
        notes.append(
            "Windows shell printing uses the default printer only and may show the "
            "application's print dialog."
        )

    brightness: dict[str, Any] = {
        "available": bool(brightness_backend),
        "backend": brightness_backend,
        "system_tools": brightness_tools,
    }
    if system == "linux":
        brightness["diagnostics"] = brightness_diagnostics()

    return {
        "platform": system,
        "brightness": brightness,
        "screenshot": {
            "available": bool(screenshot_backends),
            "backends": screenshot_backends,
        },
        "audio": {
            "available": bool(audio_backend),
            "backend": audio_backend,
            "output_selection": bool(audio_output_backend),
            "output_backend": audio_output_backend,
        },
        "printing": {
            "available": bool(printing_backend),
            "backend": printing_backend,
            "formats": list(SUPPORTED_PRINT_FORMATS),
        },
        "notifications": {
            "available": bool(notification_backend),
            "backend": notification_backend,
        },
        "clipboard": {
            "available": bool(clipboard_backends),
            "backends": clipboard_backends,
        },
        "media": {
            "available": bool(media_backend),
            "backend": media_backend,
        },
        "lock": {
            "available": bool(lock_backend),
            "backend": lock_backend,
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
