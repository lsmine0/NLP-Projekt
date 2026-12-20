"""Narzędzia jasności monitora i zrzutów ekranu (Windows / Linux).

Jasność korzysta z ``screen_brightness_control`` (opcjonalna zależność), a
zrzuty z ``mss`` z fallbackiem na systemowe narzędzia Wayland/X11. Wszystkie
opcjonalne importy są wykonywane wewnątrz funkcji, więc brak pakietu daje
czytelny błąd zamiast wyjątku przy starcie aplikacji.
"""
from __future__ import annotations

import io
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from handlers.ToolHandle import ToolHandle, current_tool_session
from tools.PeripheralCommon import (
    PeripheralError,
    brightness_hint,
    failure,
    is_linux,
    module_available,
    run_cmd,
    success,
    which,
)

SUPPORTED_SCREENSHOT_FORMATS = (".png", ".jpg", ".jpeg")


def _import_sbc():
    try:
        import screen_brightness_control as sbc
    except Exception as error:  # noqa: BLE001 - import może rzucić różne błędy OS
        raise PeripheralError(
            "Brightness control is not available: cannot import "
            f"'screen_brightness_control' ({error}).",
            hint="Install it with: pip install screen-brightness-control",
        ) from error
    return sbc


def _monitor_names(sbc) -> list[str]:
    try:
        return [str(name) for name in sbc.list_monitors()]
    except Exception:  # noqa: BLE001 - backend potrafi rzucić dowolnym błędem
        return []


def _coerce_monitor(monitor: Any) -> int | str | None:
    if monitor is None or isinstance(monitor, bool):
        return None
    if isinstance(monitor, int):
        return monitor
    text = str(monitor).strip()
    if not text:
        return None
    return int(text) if text.isdigit() else text


def _resolve_monitor(sbc, monitor: Any) -> int | str | None:
    """Mapuje 1-based indeks z list_displays na nazwę monitora dla SBC.

    SBC używa własnych indeksów od 0, a list_displays pokazuje 1..n. Nazwa jest
    jednoznaczna, więc dla indeksów dodatnich wolimy ją od liczby.
    """
    monitor = _coerce_monitor(monitor)
    if monitor == 0:
        return None
    if isinstance(monitor, int) and monitor > 0:
        names = _monitor_names(sbc)
        if monitor <= len(names):
            return names[monitor - 1]
    return monitor


def _no_display_error(error: Any) -> bool:
    text = str(error).lower()
    return any(
        phrase in text
        for phrase in (
            "no display",
            "no monitor",
            "no backlight",
            "no panels",
            "could not find any displays",
        )
    )


def _brightness_error(message: str, error: Any) -> PeripheralError:
    hint = brightness_hint() if _no_display_error(error) else None
    return PeripheralError(message, hint=hint)


def _read_brightness(sbc, monitor: int | str | None = None) -> list[int | None]:
    kwargs = {} if monitor is None else {"display": monitor}
    try:
        raw = sbc.get_brightness(**kwargs)
    except Exception as error:  # noqa: BLE001
        raise _brightness_error(f"Could not read monitor brightness: {error}", error) from error
    values = raw if isinstance(raw, (list, tuple)) else [raw]
    return [None if value is None else int(value) for value in values]


def _mss_monitors() -> tuple[list[dict[str, Any]], list[str]]:
    """Zwraca geometrię monitorów z mss (indeks 0 = cały pulpit)."""
    warnings: list[str] = []
    try:
        import mss
    except Exception as error:  # noqa: BLE001
        warnings.append(f"Package 'mss' is not available: {error}")
        return [], warnings

    try:
        with mss.mss() as sct:
            raw = list(sct.monitors)
    except Exception as error:  # noqa: BLE001 - Wayland/X11/display errors
        warnings.append(f"Could not query monitor geometry with mss: {error}")
        return [], warnings

    monitors = []
    for index, monitor in enumerate(raw):
        monitors.append({
            "index": index,
            "name": "all monitors" if index == 0 else f"monitor {index}",
            "left": int(monitor.get("left", 0)),
            "top": int(monitor.get("top", 0)),
            "width": int(monitor.get("width", 0)),
            "height": int(monitor.get("height", 0)),
        })
    return monitors, warnings


def list_displays() -> dict[str, Any]:
    """Listuje monitory: indeks, geometrię i nazwy używane przez jasność."""
    monitors, warnings = _mss_monitors()

    if module_available("screen_brightness_control"):
        try:
            names = _monitor_names(_import_sbc())
        except PeripheralError as error:
            warnings.append(str(error))
            names = []
    else:
        names = []
        warnings.append("Package 'screen_brightness_control' is not available.")

    if monitors:
        for name_index, name in enumerate(names, start=1):
            if name_index < len(monitors):
                monitors[name_index]["name"] = name
    else:
        monitors = [
            {"index": index, "name": name}
            for index, name in enumerate(names, start=1)
        ]

    if not monitors:
        hints = ["Install 'mss' or 'screen-brightness-control'."]
        if is_linux():
            extra = brightness_hint()
            if extra:
                hints.append(extra)
        return failure(
            "No displays could be detected.",
            hint=" ".join(hints),
        )
    return success(monitors=monitors, warnings=warnings)


def get_brightness(monitor: int | str | None = None) -> dict[str, Any]:
    """Zwraca jasność monitora (lub wszystkich monitorów) w procentach."""
    try:
        sbc = _import_sbc()
        monitor = _resolve_monitor(sbc, monitor)
        values = _read_brightness(sbc, monitor)
        names = _monitor_names(sbc)
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not read monitor brightness: {error}")

    if not values:
        return failure(
            "Could not read monitor brightness: no displays found.",
            hint=brightness_hint(),
        )

    records = []
    for index, value in enumerate(values):
        name = names[index] if index < len(names) else f"monitor {index + 1}"
        records.append({"name": name, "brightness": value})
    return success(
        monitors=records,
        backend="screen_brightness_control",
    )


def set_brightness(
    value: int | float | None = None,
    delta: int | float | None = None,
    monitor: int | str | None = None,
) -> dict[str, Any]:
    """Ustawia jasność bezwzględnie (0-100) albo względnie (``delta``)."""
    if isinstance(value, bool) or isinstance(delta, bool):
        return failure("Brightness value must be a number.")
    if value is None and delta is None:
        return failure("Provide either 'value' (0-100) or 'delta'.")
    if value is not None and delta is not None:
        return failure("Use either 'value' or 'delta', not both.")
    if value is not None:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return failure("Brightness value must be a number.")
        if not 0 <= value <= 100:
            return failure("Brightness value must be between 0 and 100.")

    try:
        sbc = _import_sbc()
        monitor = _resolve_monitor(sbc, monitor)
        names = _monitor_names(sbc)
        if delta is not None:
            try:
                delta = float(delta)
            except (TypeError, ValueError):
                return failure("Brightness delta must be a number.")
            current = _read_brightness(sbc, monitor)
            if any(level is None for level in current):
                return failure("Could not read the current brightness for one or more displays.")
            targets = [
                max(0.0, min(100.0, level + delta))
                for level in current
                if level is not None
            ]
            if monitor is not None or len(targets) == 1:
                sbc.set_brightness(round(targets[0]), display=monitor)
            else:
                for index, target in enumerate(targets):
                    name = names[index] if index < len(names) else index
                    sbc.set_brightness(round(target), display=name)
        else:
            sbc.set_brightness(round(float(value)), display=monitor)
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(str(_brightness_error(f"Could not change monitor brightness: {error}", error)))

    return get_brightness(monitor=monitor)


def _capture_with_command(
    command: str,
    args: list[str],
    *,
    timeout: float = 12.0,
) -> bytes:
    with tempfile.TemporaryDirectory() as temp_dir:
        target = Path(temp_dir) / "screenshot.png"
        result = run_cmd([command, *args, str(target)], timeout=timeout)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise PeripheralError(f"{command} failed: {detail or 'unknown error'}")
        if not target.exists():
            raise PeripheralError(f"{command} did not create a screenshot file.")
        return target.read_bytes()


def _is_wayland() -> bool:
    return bool(os.environ.get("WAYLAND_DISPLAY")) or (
        os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    )


def _capture_with_mss(
    monitor: int,
    region: list[int] | tuple[int, ...] | None,
    warnings: list[str],
) -> tuple[bytes, str, list[str]] | None:
    try:
        import mss
    except Exception as error:  # noqa: BLE001
        warnings.append(f"Package 'mss' is not available: {error}")
        return None

    try:
        with mss.mss() as sct:
            monitors = list(sct.monitors)
            if monitor < 0 or monitor >= len(monitors):
                raise PeripheralError(
                    f"Monitor index {monitor} is out of range; "
                    f"available indexes are 0-{len(monitors) - 1}."
                )
            box = dict(monitors[monitor])
            if region is not None:
                left, top, width, height = region
                box = {
                    "left": box["left"] + left,
                    "top": box["top"] + top,
                    "width": width,
                    "height": height,
                }
            shot = sct.grab(box)
            return mss.tools.to_png(shot.rgb, shot.size), "mss", warnings
    except PeripheralError:
        raise
    except Exception as error:  # noqa: BLE001 - permissions, display server
        warnings.append(f"mss screenshot failed: {error}")
        return None


def _capture_linux_fallback(
    monitor: int,
    region: list[int] | tuple[int, ...] | None,
    warnings: list[str],
) -> tuple[bytes, str, list[str]] | None:
    command: str | None = None
    args: list[str] = []
    if which("grim"):
        command = "grim"
    elif which("gnome-screenshot"):
        command, args = "gnome-screenshot", ["-f"]
    elif which("spectacle"):
        command, args = "spectacle", ["-b", "-n", "-f", "-o"]

    if command is None:
        return None
    if monitor != 0 or region is not None:
        warnings.append(
            "The fallback screenshot backend ignores 'monitor' and 'region'; "
            "the full screen was captured."
        )
    return _capture_with_command(command, args), command, warnings


def _capture_screenshot(
    monitor: int,
    region: list[int] | tuple[int, ...] | None,
) -> tuple[bytes, str, list[str]]:
    """Zwraca (dane PNG, backend, ostrzeżenia).

    Na Waylandzie ``mss`` potrafi zwrócić czarny obraz przez XWayland, więc
    najpierw próbujemy natywnych narzędzi (grim/spectacle), a ``mss`` zostaje
    fallbackiem.
    """
    warnings: list[str] = []

    if is_linux() and _is_wayland():
        captured = _capture_linux_fallback(monitor, region, warnings)
        if captured is not None:
            return captured
        captured = _capture_with_mss(monitor, region, warnings)
        if captured is not None:
            warnings.append(
                "Wayland detected: the mss screenshot may be black. Install grim "
                "or spectacle for reliable Wayland capture."
            )
            return captured
    else:
        captured = _capture_with_mss(monitor, region, warnings)
        if captured is not None:
            return captured
        if is_linux():
            captured = _capture_linux_fallback(monitor, region, warnings)
            if captured is not None:
                return captured

    if which("screencapture"):
        return _capture_with_command("screencapture", ["-x"]), "screencapture", warnings

    raise PeripheralError(
        "Could not take a screenshot.",
        hint="Install 'mss' (pip install mss) or a system tool such as grim.",
    )


def _default_screenshot_path(root: Path | None) -> Path:
    root = root or Path.cwd()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return root / "screenshots" / f"screenshot-{stamp}.png"


def take_screenshot(
    monitor: int = 0,
    region: list[int] | tuple[int, ...] | None = None,
    path: str | None = None,
    attach_to_chat: bool = False,
) -> dict[str, Any]:
    """Zapisuje zrzut ekranu do pliku; opcjonalnie dodaje go do czatu."""
    try:
        monitor = int(monitor)
    except (TypeError, ValueError):
        return failure("Monitor must be an integer index (0 = all monitors).")
    if monitor < 0:
        return failure("Monitor index must be >= 0.")

    if region is not None:
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            return failure("Region must be [left, top, width, height].")
        try:
            region = [int(value) for value in region]
        except (TypeError, ValueError):
            return failure("Region values must be integers.")
        if region[2] <= 0 or region[3] <= 0:
            return failure("Region width and height must be positive.")

    destination = Path(path) if path else _default_screenshot_path(None)
    if destination.suffix.lower() not in SUPPORTED_SCREENSHOT_FORMATS:
        return failure(
            f"Unsupported screenshot format '{destination.suffix or '(none)'}'.",
            hint="Use .png, .jpg or .jpeg.",
        )

    try:
        data, backend, warnings = _capture_screenshot(monitor, region)
        image = Image.open(io.BytesIO(data))
        image.load()
        width, height = image.size

        if destination.suffix.lower() in (".jpg", ".jpeg"):
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=90)
            data = buffer.getvalue()

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not save the screenshot: {error}")

    result = success(
        path=str(destination),
        width=width,
        height=height,
        monitor=monitor,
        backend=backend,
        bytes=len(data),
        warnings=warnings,
    )

    if attach_to_chat:
        scope = current_tool_session() or {}
        store, chat_id = scope.get("attachment_store"), scope.get("chat_id")
        if store is None or chat_id is None:
            result["attachment_warning"] = (
                "No chat attachment store is available in this session."
            )
        else:
            try:
                attachment = store.save(
                    data, name=destination.name, chat_id=chat_id
                )
                result["created_attachment_ids"] = [attachment.id]
                result["attachment_id"] = attachment.id
            except Exception as error:  # noqa: BLE001 - plik już zapisany
                result["attachment_warning"] = str(error)

    return result


DISPLAY_TOOL_DEFINITIONS = [
    {
        "name": "list_displays",
        "description": "Lists monitors, indexes and geometry.",
        "properties": {},
        "required": [],
        "risk": ("read",),
    },
    {
        "name": "get_brightness",
        "description": "Reads monitor brightness in percent.",
        "properties": {
            "monitor": {
                "type": "string",
                "description": "Optional monitor name or index.",
            },
        },
        "required": [],
        "risk": ("read",),
    },
    {
        "name": "set_brightness",
        "description": "Sets brightness (value or delta).",
        "properties": {
            "value": {
                "type": "number",
                "description": "Absolute brightness 0-100.",
            },
            "delta": {
                "type": "number",
                "description": "Relative change, e.g. 10 or -10.",
            },
            "monitor": {
                "type": "string",
                "description": "Optional monitor name or index.",
            },
        },
        "required": [],
        "risk": ("write",),
    },
    {
        "name": "take_screenshot",
        "description": "Saves a screenshot to PNG or JPEG.",
        "properties": {
            "monitor": {
                "type": "integer",
                "description": "Monitor index from list_displays (0 = all).",
            },
            "path": {
                "type": "string",
                "description": (
                    "Optional output path inside the workspace. Defaults to "
                    "screenshots/screenshot-<timestamp>.png."
                ),
            },
            "attach_to_chat": {
                "type": "boolean",
                "description": (
                    "If true, also store the image as a chat attachment for the "
                    "user to preview."
                ),
            },
        },
        "required": [],
        "risk": ("write",),
        "write_path_args": ("path",),
    },
]

AVAILABLE_DISPLAY_TOOLS = {
    "list_displays": list_displays,
    "get_brightness": get_brightness,
    "set_brightness": set_brightness,
    "take_screenshot": take_screenshot,
}


def register_tools(tool_handle: ToolHandle) -> None:
    """Rejestruje narzędzia jasności i zrzutów ekranu."""
    for definition in DISPLAY_TOOL_DEFINITIONS:
        tool_handle.create_tool(**definition)

    tool_handle.register_function("list_displays", list_displays)
    tool_handle.register_function("get_brightness", get_brightness)
    tool_handle.register_function("set_brightness", set_brightness)

    def _take_screenshot(
        monitor: int = 0,
        path: str | None = None,
        attach_to_chat: bool = False,
    ) -> dict[str, Any]:
        if not path:
            path = str(_default_screenshot_path(tool_handle.primary_root))
        return take_screenshot(
            monitor=monitor,
            path=path,
            attach_to_chat=attach_to_chat,
        )

    tool_handle.register_function("take_screenshot", _take_screenshot)
