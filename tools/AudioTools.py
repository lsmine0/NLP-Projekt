"""Narzędzia systemowej głośności (Windows / Linux).

Linux korzysta z ``pactl`` (PulseAudio/PipeWire), ``wpctl`` (WirePlumber) albo
``amixer`` (ALSA) - bez dodatkowych zależności pip. Windows używa ``pycaw``.
"""
from __future__ import annotations

import re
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

_PERCENT_RE = re.compile(r"(\d+)%")
_WPCTL_VOLUME_RE = re.compile(r"Volume:\s*([0-9.]+)")


def _pick_linux_backend() -> str:
    for command in ("pactl", "wpctl", "amixer"):
        if which(command):
            return command
    raise PeripheralError(
        "No system volume backend was found.",
        hint="Install pulseaudio-utils (pactl), wireplumber (wpctl) or alsa-utils (amixer).",
    )


def _last_percent(text: str) -> int | None:
    matches = _PERCENT_RE.findall(text)
    return int(matches[-1]) if matches else None


def _pactl_target() -> str:
    try:
        result = run_cmd(["pactl", "get-default-sink"], timeout=5.0)
        name = result.stdout.strip()
        if result.returncode == 0 and name:
            return name
    except PeripheralError:
        pass
    return "@DEFAULT_SINK@"


def _pactl_get() -> dict[str, Any]:
    target = _pactl_target()
    volume = run_cmd(["pactl", "get-sink-volume", target], timeout=5.0)
    if volume.returncode != 0:
        detail = (volume.stderr or volume.stdout or "").strip()
        raise PeripheralError(f"pactl could not read the volume: {detail or 'unknown error'}")

    mute = run_cmd(["pactl", "get-sink-mute", target], timeout=5.0)
    muted = "yes" in mute.stdout.lower() if mute.returncode == 0 else False
    percent = _last_percent(volume.stdout)
    if percent is None:
        raise PeripheralError("pactl returned no volume percentage.")
    return success(
        volume=percent,
        muted=muted,
        backend="pactl",
        device=target,
    )


def _wpctl_get() -> dict[str, Any]:
    result = run_cmd(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], timeout=5.0)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise PeripheralError(f"wpctl could not read the volume: {detail or 'unknown error'}")

    match = _WPCTL_VOLUME_RE.search(result.stdout)
    if not match:
        raise PeripheralError("wpctl returned no volume value.")
    return success(
        volume=round(float(match.group(1)) * 100),
        muted="[MUTED]" in result.stdout.upper(),
        backend="wpctl",
        device="@DEFAULT_AUDIO_SINK@",
    )


def _amixer_control() -> str:
    for control in ("Master", "PCM"):
        result = run_cmd(["amixer", "get", control], timeout=5.0)
        if result.returncode == 0 and "%" in result.stdout:
            return control
    raise PeripheralError("amixer could not find a Master or PCM volume control.")


def _amixer_get() -> dict[str, Any]:
    control = _amixer_control()
    result = run_cmd(["amixer", "get", control], timeout=5.0)
    percent = _last_percent(result.stdout)
    if percent is None:
        raise PeripheralError("amixer returned no volume percentage.")
    return success(
        volume=percent,
        muted="[off]" in result.stdout.lower(),
        backend="amixer",
        device=control,
    )


def _windows_endpoint():
    try:
        from ctypes import POINTER, cast

        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    except Exception as error:  # noqa: BLE001
        raise PeripheralError(
            f"Windows volume control is not available ({error}).",
            hint="Install it with: pip install pycaw",
        ) from error

    speakers = AudioUtilities.GetSpeakers()
    endpoint = getattr(speakers, "EndpointVolume", None)
    if endpoint is not None:
        return endpoint
    interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(interface, POINTER(IAudioEndpointVolume))


def _windows_get() -> dict[str, Any]:
    endpoint = _windows_endpoint()
    return success(
        volume=round(endpoint.GetMasterVolumeLevelScalar() * 100),
        muted=bool(endpoint.GetMute()),
        backend="pycaw",
        device="default output",
    )


def _windows_set(value: float | None, delta: float | None, mute: bool | None) -> None:
    endpoint = _windows_endpoint()
    if value is None and delta is not None:
        value = endpoint.GetMasterVolumeLevelScalar() * 100 + delta
    if value is not None:
        endpoint.SetMasterVolumeLevelScalar(max(0.0, min(100.0, value)) / 100.0, None)
    if mute is not None:
        endpoint.SetMute(bool(mute), None)


def _linux_set(backend: str, value: float | None, delta: float | None, mute: bool | None) -> None:
    if backend == "pactl":
        target = _pactl_target()
        if value is not None:
            result = run_cmd(
                ["pactl", "set-sink-volume", target, f"{round(value)}%"], timeout=5.0
            )
        elif delta is not None:
            result = run_cmd(
                ["pactl", "set-sink-volume", target, f"{round(delta):+d}%"],
                timeout=5.0,
            )
        else:
            result = None
        if result is not None and result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise PeripheralError(f"pactl could not set the volume: {detail or 'unknown error'}")
        if mute is not None:
            result = run_cmd(
                ["pactl", "set-sink-mute", target, "1" if mute else "0"],
                timeout=5.0,
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                raise PeripheralError(f"pactl could not change mute: {detail or 'unknown error'}")
        return

    if backend == "wpctl":
        target = "@DEFAULT_AUDIO_SINK@"
        if value is not None:
            result = run_cmd(["wpctl", "set-volume", target, f"{round(value)}%"], timeout=5.0)
        elif delta is not None:
            step = f"{abs(round(delta))}%{'+' if delta >= 0 else '-'}"
            result = run_cmd(["wpctl", "set-volume", target, step], timeout=5.0)
        else:
            result = None
        if result is not None and result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise PeripheralError(f"wpctl could not set the volume: {detail or 'unknown error'}")
        if mute is not None:
            result = run_cmd(
                ["wpctl", "set-mute", target, "1" if mute else "0"], timeout=5.0
            )
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                raise PeripheralError(f"wpctl could not change mute: {detail or 'unknown error'}")
        return

    control = _amixer_control()
    if value is not None:
        result = run_cmd(["amixer", "-q", "sset", control, f"{round(value)}%"], timeout=5.0)
    elif delta is not None:
        step = f"{abs(round(delta))}%{'+' if delta >= 0 else '-'}"
        result = run_cmd(["amixer", "-q", "sset", control, step], timeout=5.0)
    else:
        result = None
    if result is not None and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise PeripheralError(f"amixer could not set the volume: {detail or 'unknown error'}")
    if mute is not None:
        result = run_cmd(
            ["amixer", "-q", "sset", control, "mute" if mute else "unmute"],
            timeout=5.0,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise PeripheralError(f"amixer could not change mute: {detail or 'unknown error'}")


def get_volume() -> dict[str, Any]:
    """Zwraca głośność domyślnego wyjścia (0-100) i stan wyciszenia."""
    try:
        if is_windows():
            return _windows_get()
        if is_linux():
            backend = _pick_linux_backend()
            if backend == "pactl":
                return _pactl_get()
            if backend == "wpctl":
                return _wpctl_get()
            return _amixer_get()
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not read system volume: {error}")

    return failure(
        "System volume control is not supported on this platform.",
        hint="Supported platforms are Windows and Linux.",
    )


def set_volume(
    value: int | float | None = None,
    delta: int | float | None = None,
    mute: bool | None = None,
) -> dict[str, Any]:
    """Ustawia głośność bezwzględnie (0-100), względnie lub przełącza mute."""
    if isinstance(value, bool) or isinstance(delta, bool):
        return failure("Volume value must be a number.")
    if value is None and delta is None and mute is None:
        return failure("Provide 'value', 'delta' or 'mute'.")
    if value is not None and delta is not None:
        return failure("Use either 'value' or 'delta', not both.")
    if value is not None:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return failure("Volume value must be a number.")
        if not 0 <= value <= 100:
            return failure("Volume value must be between 0 and 100.")
    if delta is not None:
        try:
            delta = float(delta)
        except (TypeError, ValueError):
            return failure("Volume delta must be a number.")
    if mute is not None and not isinstance(mute, bool):
        return failure("Mute must be true or false.")

    try:
        if is_windows():
            _windows_set(value, delta, mute)
            return _windows_get()
        if is_linux():
            backend = _pick_linux_backend()
            _linux_set(backend, value, delta, mute)
            if backend == "pactl":
                return _pactl_get()
            if backend == "wpctl":
                return _wpctl_get()
            return _amixer_get()
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not change system volume: {error}")

    return failure(
        "System volume control is not supported on this platform.",
        hint="Supported platforms are Windows and Linux.",
    )


AUDIO_TOOL_DEFINITIONS = [
    {
        "name": "get_volume",
        "description": "Reads default output volume and mute.",
        "properties": {},
        "required": [],
        "risk": ("read",),
    },
    {
        "name": "set_volume",
        "description": "Sets volume (value or delta) or mute.",
        "properties": {
            "value": {
                "type": "number",
                "description": "Absolute volume 0-100.",
            },
            "delta": {
                "type": "number",
                "description": "Relative change, e.g. 10 or -10.",
            },
            "mute": {
                "type": "boolean",
                "description": "Set mute state instead of or together with volume.",
            },
        },
        "required": [],
        "risk": ("write",),
    },
]

AVAILABLE_AUDIO_TOOLS = {
    "get_volume": get_volume,
    "set_volume": set_volume,
}


def register_tools(tool_handle: ToolHandle) -> None:
    """Rejestruje narzędzia systemowej głośności."""
    for definition in AUDIO_TOOL_DEFINITIONS:
        tool_handle.create_tool(**definition)
    for name, function in AVAILABLE_AUDIO_TOOLS.items():
        tool_handle.register_function(name, function)
