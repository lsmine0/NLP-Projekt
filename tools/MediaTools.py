"""Narzędzia sterowania mediami: Linux (playerctl) i Windows (SMTC)."""
from __future__ import annotations

import json
import os
import re
from typing import Any

from handlers.ToolHandle import ToolHandle
from tools.PeripheralCommon import (
    PeripheralError,
    failure,
    is_linux,
    is_windows,
    run_cmd,
    run_powershell,
    success,
    which,
)

MEDIA_ACTIONS = ("play", "pause", "play-pause", "next", "previous", "stop")
_PLAYER_RE = re.compile(r"^[A-Za-z0-9_.:@!][A-Za-z0-9_.:@!+-]*$")
_METADATA_CLIP = 300

_SMTC_PRELUDE = r"""
[Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager, Windows.Media.Control, ContentType = WindowsRuntime] | Out-Null
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($operation, $resultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($resultType)
    $netTask = $asTask.Invoke($null, @($operation))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}
$manager = Await ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]::RequestAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager])
"""

_SMTC_STATUS_BODY = r"""
function SessionInfo($session) {
    $props = $null
    try {
        $props = Await ($session.TryGetMediaPropertiesAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties])
    } catch {}
    $status = ""
    try { $status = $session.GetPlaybackInfo().PlaybackStatus.ToString() } catch {}
    return [ordered]@{
        id = $session.SourceAppUserModelId
        status = $status
        title = $(if ($null -ne $props) { [string]$props.Title } else { "" })
        artist = $(if ($null -ne $props) { [string]$props.Artist } else { "" })
        album = $(if ($null -ne $props) { [string]$props.AlbumTitle } else { "" })
    }
}
$sessions = @()
foreach ($session in $manager.GetSessions()) {
    $sessions += (SessionInfo $session)
}
$current = $null
$currentSession = $manager.GetCurrentSession()
if ($null -ne $currentSession) {
    $current = SessionInfo $currentSession
}
$result = [ordered]@{ sessions = $sessions; current = $current }
$result | ConvertTo-Json -Compress -Depth 5
"""

_SMTC_CONTROL_BODY = r"""
$action = $env:NLP_MEDIA_ACTION
$wanted = $env:NLP_MEDIA_PLAYER
$session = $null
if (-not [string]::IsNullOrWhiteSpace($wanted)) {
    foreach ($item in $manager.GetSessions()) {
        if ($item.SourceAppUserModelId -eq $wanted) {
            $session = $item
            break
        }
    }
} else {
    $session = $manager.GetCurrentSession()
}
if ($null -eq $session) {
    throw "No matching media session was found."
}
$ok = $false
switch ($action) {
    "play" { $ok = Await ($session.TryPlayAsync()) ([bool]) }
    "pause" { $ok = Await ($session.TryPauseAsync()) ([bool]) }
    "play-pause" { $ok = Await ($session.TryTogglePlayPauseAsync()) ([bool]) }
    "next" { $ok = Await ($session.TrySkipNextAsync()) ([bool]) }
    "previous" { $ok = Await ($session.TrySkipPreviousAsync()) ([bool]) }
    "stop" { $ok = Await ($session.TryStopAsync()) ([bool]) }
    default { throw "Unsupported media action: $action" }
}
if (-not $ok) {
    throw "The media player rejected the action: $action"
}
"""


def _validate_player(player: Any) -> tuple[str | None, dict[str, Any] | None]:
    if player is None:
        return None, None
    text = str(player).strip()
    if not text:
        return None, None
    if not _PLAYER_RE.fullmatch(text):
        return None, failure(
            f"Invalid media player name '{text}'.",
            hint="Use the player ID returned by get_media_status.",
        )
    return text, None


def _clip(value: Any) -> str:
    text = str(value or "")
    return text if len(text) <= _METADATA_CLIP else text[:_METADATA_CLIP - 1] + "…"


def _playerctl_args(player: str | None, *rest: str) -> list[str]:
    args = ["playerctl"]
    if player:
        args.extend(["-p", player])
    args.extend(rest)
    return args


def _require_playerctl() -> None:
    if not which("playerctl"):
        raise PeripheralError(
            "playerctl was not found.",
            hint="Install playerctl (e.g. sudo apt install playerctl) and an MPRIS-aware media player.",
        )


def _linux_players() -> list[str]:
    _require_playerctl()
    result = run_cmd(["playerctl", "-l"], timeout=5.0)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        if not detail or "no players" in detail.lower():
            return []
        raise PeripheralError(f"playerctl could not list media players: {detail}")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _linux_media_status(player: str | None) -> dict[str, Any]:
    players = _linux_players()
    if player and player not in players:
        return failure(
            f"Media player '{player}' was not found.",
            hint=f"Available players: {', '.join(players) or '(none)'}.",
        )

    if not players:
        return success(
            players=[],
            player=None,
            status=None,
            title="",
            artist="",
            album="",
            backend="playerctl",
        )

    status_result = run_cmd(_playerctl_args(player, "status"), timeout=5.0)
    if status_result.returncode != 0:
        detail = (status_result.stderr or status_result.stdout or "").strip()
        raise PeripheralError(f"playerctl could not read the media status: {detail or 'unknown error'}")
    status = status_result.stdout.strip().lower() or None

    title = artist = album = ""
    active_player = player
    metadata_result = run_cmd(
        _playerctl_args(
            player,
            "metadata",
            "--format",
            "{{playerName}}\t{{artist}}\t{{title}}\t{{album}}",
        ),
        timeout=5.0,
    )
    if metadata_result.returncode == 0:
        fields = metadata_result.stdout.rstrip("\r\n").split("\t")
        fields += [""] * (4 - len(fields))
        active_player = fields[0] or active_player
        artist, title, album = _clip(fields[1]), _clip(fields[2]), _clip(fields[3])

    return success(
        players=players,
        player=active_player,
        status=status,
        title=title,
        artist=artist,
        album=album,
        backend="playerctl",
    )


def _windows_media_status(player: str | None) -> dict[str, Any]:
    output = run_powershell(_SMTC_PRELUDE + _SMTC_STATUS_BODY, timeout=15.0)
    try:
        data = json.loads(output) if output else {}
    except json.JSONDecodeError as error:
        raise PeripheralError(f"Could not parse the Windows media status: {error}") from error

    sessions = data.get("sessions") or []
    if isinstance(sessions, dict):
        sessions = [sessions]
    players = [str(item.get("id")) for item in sessions if item.get("id")]

    selected = data.get("current")
    if player:
        selected = next((item for item in sessions if item.get("id") == player), None)
        if selected is None:
            return failure(
                f"Media player '{player}' was not found.",
                hint=f"Available players: {', '.join(players) or '(none)'}.",
            )
    if not selected:
        return success(
            players=players,
            player=None,
            status=None,
            title="",
            artist="",
            album="",
            backend="smtc",
        )

    return success(
        players=players,
        player=selected.get("id"),
        status=str(selected.get("status") or "").lower() or None,
        title=_clip(selected.get("title")),
        artist=_clip(selected.get("artist")),
        album=_clip(selected.get("album")),
        backend="smtc",
    )


def get_media_status(player: str | None = None) -> dict[str, Any]:
    """Zwraca status odtwarzania i metadane aktywnego odtwarzacza."""
    player, error = _validate_player(player)
    if error is not None:
        return error

    try:
        if is_linux():
            return _linux_media_status(player)
        if is_windows():
            return _windows_media_status(player)
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not read media status: {error}")

    return failure(
        "Media status is not supported on this platform.",
        hint="Supported platforms are Windows and Linux.",
    )


def media_control(action: str, player: str | None = None) -> dict[str, Any]:
    """Steruje odtwarzaniem: play, pause, play-pause, next, previous, stop."""
    action = str(action or "").strip().lower()
    if action not in MEDIA_ACTIONS:
        return failure(
            f"Unsupported media action '{action or '(none)'}'.",
            hint=f"Use one of: {', '.join(MEDIA_ACTIONS)}.",
        )
    player, error = _validate_player(player)
    if error is not None:
        return error

    try:
        if is_linux():
            _require_playerctl()
            result = run_cmd(_playerctl_args(player, action), timeout=5.0)
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "").strip()
                raise PeripheralError(
                    f"playerctl could not execute '{action}': {detail or 'unknown error'}",
                    hint="Call get_media_status to check for an active media player.",
                )
            return success(action=action, player=player, backend="playerctl")

        if is_windows():
            env = os.environ.copy()
            env["NLP_MEDIA_ACTION"] = action
            env["NLP_MEDIA_PLAYER"] = player or ""
            try:
                run_powershell(_SMTC_PRELUDE + _SMTC_CONTROL_BODY, timeout=15.0, env=env)
            except PeripheralError as error:
                raise PeripheralError(
                    str(error),
                    hint="Call get_media_status to check for an active media session.",
                ) from error
            return success(action=action, player=player or "current", backend="smtc")
    except PeripheralError as error:
        return failure(str(error))
    except Exception as error:  # noqa: BLE001
        return failure(f"Could not control media playback: {error}")

    return failure(
        "Media control is not supported on this platform.",
        hint="Supported platforms are Windows and Linux.",
    )


MEDIA_TOOL_DEFINITIONS = [
    {
        "name": "get_media_status",
        "description": "Reads media playback status and metadata.",
        "properties": {
            "player": {
                "type": "string",
                "description": (
                    "Optional player ID from the players list, e.g. brave.instance3074 "
                    "(not the 'playerctl' command name)."
                ),
            },
        },
        "required": [],
        "risk": ("read",),
    },
    {
        "name": "media_control",
        "description": "Controls media playback.",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(MEDIA_ACTIONS),
                "description": "Playback action to perform.",
            },
            "player": {
                "type": "string",
                "description": (
                    "Optional player ID from get_media_status, e.g. brave.instance3074 "
                    "(not the 'playerctl' command name)."
                ),
            },
        },
        "required": ["action"],
        "risk": ("write",),
    },
]

AVAILABLE_MEDIA_TOOLS = {
    "get_media_status": get_media_status,
    "media_control": media_control,
}


def register_tools(tool_handle: ToolHandle) -> None:
    """Rejestruje narzędzia sterowania mediami."""
    for definition in MEDIA_TOOL_DEFINITIONS:
        tool_handle.create_tool(**definition)
    for name, function in AVAILABLE_MEDIA_TOOLS.items():
        tool_handle.register_function(name, function)
