"""Testy rozszerzonych narzędzi peryferyjnych."""
import json
import subprocess
import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

from core.ToolPolicy import safe_arguments
from tools import (
    AudioTools,
    ClipboardTools,
    DisplayTools,
    MediaTools,
    NotificationTools,
    SystemTools,
)
from tools import PeripheralCommon as PC
from tools.ToolBuilder import build_tools


def test_list_audio_outputs_parses_pactl(monkeypatch):
    calls = []

    def pactl_run(command, *, timeout=8.0, env=None):
        calls.append(command)
        if command == ["pactl", "list", "short", "sinks"]:
            return NS(
                returncode=0,
                stdout=(
                    "0\talsa_output.pci.analog-stereo\tPipeWire\ts16le 2ch 48000Hz\tRUNNING\n"
                    "1\talsa_output.usb-speakers\tPipeWire\ts16le 2ch 48000Hz\tSUSPENDED\n"
                ),
                stderr="",
            )
        if command == ["pactl", "get-default-sink"]:
            return NS(returncode=0, stdout="alsa_output.usb-speakers\n", stderr="")
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(AudioTools, "is_windows", lambda: False)
    monkeypatch.setattr(AudioTools, "is_linux", lambda: True)
    monkeypatch.setattr(AudioTools, "which", lambda name: "/usr/bin/pactl" if name == "pactl" else None)
    monkeypatch.setattr(AudioTools, "run_cmd", pactl_run)

    result = AudioTools.list_audio_outputs()

    assert result["success"] is True
    assert result["backend"] == "pactl"
    assert result["count"] == 2
    assert result["default"] == "alsa_output.usb-speakers"
    assert [item["name"] for item in result["outputs"]] == [
        "alsa_output.pci.analog-stereo",
        "alsa_output.usb-speakers",
    ]
    assert [item["default"] for item in result["outputs"]] == [False, True]
    assert result["outputs"][0]["index"] == 0
    assert result["outputs"][0]["state"] == "RUNNING"


def test_set_audio_output_linux_validates_and_sets_default(monkeypatch):
    calls = []

    def pactl_run(command, *, timeout=8.0, env=None):
        calls.append(command)
        if command == ["pactl", "list", "short", "sinks"]:
            return NS(
                returncode=0,
                stdout="0\talsa_output.a\tPipeWire\ts16le 2ch 48000Hz\tRUNNING\n",
                stderr="",
            )
        if command == ["pactl", "get-default-sink"]:
            return NS(returncode=0, stdout="alsa_output.a\n", stderr="")
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(AudioTools, "is_windows", lambda: False)
    monkeypatch.setattr(AudioTools, "is_linux", lambda: True)
    monkeypatch.setattr(AudioTools, "which", lambda name: "/usr/bin/pactl" if name == "pactl" else None)
    monkeypatch.setattr(AudioTools, "run_cmd", pactl_run)

    result = AudioTools.set_audio_output("alsa_output.a")
    assert result["success"] is True
    assert result["output"] == "alsa_output.a"
    assert ["pactl", "set-default-sink", "alsa_output.a"] in calls

    calls.clear()
    missing = AudioTools.set_audio_output("does-not-exist")
    assert missing["success"] is False
    assert "not found" in missing["error"]
    assert not any(command[:2] == ["pactl", "set-default-sink"] for command in calls)


def test_list_audio_outputs_requires_pactl_on_linux(monkeypatch):
    monkeypatch.setattr(AudioTools, "is_windows", lambda: False)
    monkeypatch.setattr(AudioTools, "is_linux", lambda: True)
    monkeypatch.setattr(AudioTools, "which", lambda name: None)

    result = AudioTools.list_audio_outputs()

    assert result["success"] is False
    assert "pactl" in result["error"]


def test_windows_audio_outputs_use_pycaw(monkeypatch):
    devices = [
        NS(FriendlyName="Speakers", id="dev-a"),
        NS(FriendlyName="USB Headset", id="dev-b"),
    ]
    fake_pycaw = ModuleType("pycaw")
    fake_module = ModuleType("pycaw.pycaw")
    fake_module.AudioUtilities = NS(
        GetAllDevices=lambda: devices,
        GetSpeakers=lambda: NS(id="dev-b", FriendlyName="USB Headset"),
    )
    monkeypatch.setitem(sys.modules, "pycaw", fake_pycaw)
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", fake_module)

    outputs = AudioTools._windows_audio_outputs()

    assert [item["name"] for item in outputs] == ["Speakers", "USB Headset"]
    assert outputs[0]["id"] == "dev-a"
    assert outputs[1]["default"] is True


def test_set_audio_output_windows_calls_policy_helper(monkeypatch):
    selected = []
    monkeypatch.setattr(AudioTools, "is_windows", lambda: True)
    monkeypatch.setattr(AudioTools, "is_linux", lambda: False)
    monkeypatch.setattr(
        AudioTools,
        "_windows_audio_outputs",
        lambda: [
            {"index": 1, "name": "Speakers", "id": "dev-a", "default": True},
            {"index": 2, "name": "USB", "id": "dev-b", "default": False},
        ],
    )
    monkeypatch.setattr(
        AudioTools, "_windows_set_default_output", lambda device_id: selected.append(device_id)
    )

    result = AudioTools.set_audio_output("2")

    assert result["success"] is True
    assert result["output"] == "USB"
    assert selected == ["dev-b"]


def test_windows_set_default_audio_output_uses_powershell_env(monkeypatch):
    captured = {}

    def fake_powershell(script, *, timeout=15.0, env=None, input_text=None, sta=False, strip=True):
        captured["script"] = script
        captured["env"] = env
        return ""

    monkeypatch.setattr(AudioTools, "run_powershell", fake_powershell)

    AudioTools._windows_set_default_output("dev-b")

    assert "IPolicyConfig" in captured["script"]
    assert "SetDefaultEndpoint" in captured["script"]
    assert "dev-b" not in captured["script"]
    assert captured["env"]["NLP_AUDIO_DEVICE_ID"] == "dev-b"


def test_send_notification_linux_builds_notify_send(monkeypatch):
    calls = []

    def fake_run(command, *, timeout=8.0, env=None):
        calls.append(command)
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(NotificationTools, "is_linux", lambda: True)
    monkeypatch.setattr(NotificationTools, "is_windows", lambda: False)
    monkeypatch.setattr(
        NotificationTools,
        "which",
        lambda name: "/usr/bin/notify-send" if name == "notify-send" else None,
    )
    monkeypatch.setattr(NotificationTools, "run_cmd", fake_run)

    result = NotificationTools.send_notification(
        "Tytuł", "Treść", urgency="critical", app_name="Agent"
    )

    assert result["success"] is True
    assert result["backend"] == "notify-send"
    assert calls == [
        ["notify-send", "-a", "Agent", "-u", "critical", "--", "Tytuł", "Treść"]
    ]


def test_send_notification_validates_limits(monkeypatch):
    monkeypatch.setattr(NotificationTools, "is_linux", lambda: True)
    monkeypatch.setattr(NotificationTools, "is_windows", lambda: False)

    assert NotificationTools.send_notification("", "msg")["success"] is False
    too_long_title = NotificationTools.send_notification("x" * 201, "msg")
    assert too_long_title["success"] is False
    assert "200" in too_long_title["error"]
    too_long_message = NotificationTools.send_notification("title", "x" * 2001)
    assert too_long_message["success"] is False
    assert "2000" in too_long_message["error"]
    bad_urgency = NotificationTools.send_notification("title", "msg", urgency="high")
    assert bad_urgency["success"] is False


def test_send_notification_linux_missing_command_has_hint(monkeypatch):
    monkeypatch.setattr(NotificationTools, "is_linux", lambda: True)
    monkeypatch.setattr(NotificationTools, "is_windows", lambda: False)
    monkeypatch.setattr(NotificationTools, "which", lambda name: None)

    result = NotificationTools.send_notification("title", "msg")

    assert result["success"] is False
    assert "notify-send" in result["error"]
    assert "libnotify" in result["error"]


def test_send_notification_windows_uses_env_not_script_interpolation(monkeypatch):
    captured = {}

    def fake_powershell(script, *, timeout=10.0, env=None, input_text=None, sta=False, strip=True):
        captured["script"] = script
        captured["env"] = env
        return ""

    monkeypatch.setattr(NotificationTools, "is_linux", lambda: False)
    monkeypatch.setattr(NotificationTools, "is_windows", lambda: True)
    monkeypatch.setattr(NotificationTools, "run_powershell", fake_powershell)

    result = NotificationTools.send_notification("Alarm", "Secret body", app_name="Agent")

    assert result["success"] is True
    assert result["backend"] == "powershell_toast"
    assert "ToastNotificationManager" in captured["script"]
    assert "Alarm" not in captured["script"]
    assert "Secret body" not in captured["script"]
    assert captured["env"]["NLP_NOTIFY_TITLE"] == "Alarm"
    assert captured["env"]["NLP_NOTIFY_MESSAGE"] == "Secret body"
    assert captured["env"]["NLP_NOTIFY_APP"] == "Agent"


def test_get_clipboard_linux_wayland_and_truncation(monkeypatch):
    calls = []

    def fake_run(command, *, timeout=8.0, env=None, input_text=None):
        calls.append((command, input_text))
        return NS(returncode=0, stdout="abcdef", stderr="")

    monkeypatch.setattr(ClipboardTools, "is_linux", lambda: True)
    monkeypatch.setattr(ClipboardTools, "is_windows", lambda: False)
    monkeypatch.setattr(ClipboardTools, "is_wayland", lambda: True)
    monkeypatch.setattr(ClipboardTools, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(ClipboardTools, "run_cmd", fake_run)

    result = ClipboardTools.get_clipboard(max_chars=3)

    assert result["success"] is True
    assert result["content"] == "abc"
    assert result["length"] == 6
    assert result["truncated"] is True
    assert result["backend"] == "wl-paste"
    assert calls[0][0] == ["wl-paste", "--no-newline"]
    assert calls[0][1] is None


def test_get_clipboard_linux_falls_back_to_xclip(monkeypatch):
    calls = []

    def fake_run(command, *, timeout=8.0, env=None, input_text=None):
        calls.append(command)
        if command[0] == "wl-paste":
            return NS(returncode=1, stdout="", stderr="no wayland")
        return NS(returncode=0, stdout="from-xclip", stderr="")

    monkeypatch.setattr(ClipboardTools, "is_linux", lambda: True)
    monkeypatch.setattr(ClipboardTools, "is_windows", lambda: False)
    monkeypatch.setattr(ClipboardTools, "is_wayland", lambda: True)
    monkeypatch.setattr(
        ClipboardTools,
        "which",
        lambda name: "/usr/bin/" + name if name in ("wl-paste", "xclip") else None,
    )
    monkeypatch.setattr(ClipboardTools, "run_cmd", fake_run)

    result = ClipboardTools.get_clipboard()

    assert result["success"] is True
    assert result["content"] == "from-xclip"
    assert result["backend"] == "xclip"
    assert [command[0] for command in calls] == ["wl-paste", "xclip"]


def test_get_clipboard_linux_missing_tools_has_hint(monkeypatch):
    monkeypatch.setattr(ClipboardTools, "is_linux", lambda: True)
    monkeypatch.setattr(ClipboardTools, "is_windows", lambda: False)
    monkeypatch.setattr(ClipboardTools, "which", lambda name: None)

    result = ClipboardTools.get_clipboard()

    assert result["success"] is False
    assert "wl-clipboard" in result["error"]
    assert "xclip" in result["error"]


def test_get_clipboard_validates_max_chars_bounds():
    assert ClipboardTools.get_clipboard(max_chars=0)["success"] is False
    assert ClipboardTools.get_clipboard(max_chars=True)["success"] is False
    assert ClipboardTools.get_clipboard(max_chars=ClipboardTools.MAX_READ_CHARS + 1)["success"] is False


def test_set_clipboard_linux_uses_writer_and_validates_limit(monkeypatch):
    calls = []

    def fake_writer(program, args, content, *, timeout=2.0):
        calls.append((program, args, content))
        return "ok"

    monkeypatch.setattr(ClipboardTools, "is_linux", lambda: True)
    monkeypatch.setattr(ClipboardTools, "is_windows", lambda: False)
    monkeypatch.setattr(ClipboardTools, "is_wayland", lambda: True)
    monkeypatch.setattr(
        ClipboardTools,
        "which",
        lambda name: "/usr/bin/wl-copy" if name == "wl-copy" else None,
    )
    monkeypatch.setattr(ClipboardTools, "_run_clipboard_writer", fake_writer)

    result = ClipboardTools.set_clipboard("hello")
    assert result["success"] is True
    assert result["length"] == 5
    assert calls == [("wl-copy", ["wl-copy"], "hello")]

    oversized = ClipboardTools.set_clipboard("x" * (ClipboardTools.MAX_WRITE_CHARS + 1))
    assert oversized["success"] is False
    assert str(ClipboardTools.MAX_WRITE_CHARS) in oversized["error"]
    assert ClipboardTools.set_clipboard(None)["success"] is False


def test_clipboard_writer_uses_stdin_and_treats_daemon_as_success(monkeypatch):
    captured = {}

    class FakeStdin:
        def __init__(self):
            self.data = ""
            self.closed = False

        def write(self, text):
            self.data += text

        def close(self):
            self.closed = True

    class FakeProcess:
        def __init__(self, args, kwargs):
            self.args = args
            self.stdin = FakeStdin()
            captured["process"] = self
            captured["kwargs"] = kwargs

        def wait(self, timeout=None):
            captured["wait_timeout"] = timeout
            raise subprocess.TimeoutExpired(self.args, timeout)

    monkeypatch.setattr(
        ClipboardTools.subprocess,
        "Popen",
        lambda args, **kwargs: FakeProcess(args, kwargs),
    )

    status = ClipboardTools._run_clipboard_writer(
        "wl-copy", ["wl-copy"], "hello", timeout=1.5
    )

    assert status == "daemon"
    process = captured["process"]
    assert process.stdin.data == "hello"
    assert process.stdin.closed is True
    assert captured["kwargs"]["stdin"] == subprocess.PIPE
    assert captured["kwargs"]["stdout"] == subprocess.DEVNULL
    assert captured["kwargs"]["stderr"] is not subprocess.PIPE
    assert "capture_output" not in captured["kwargs"]
    assert captured["wait_timeout"] == 1.5
    if ClipboardTools.os.name == "posix":
        assert captured["kwargs"]["start_new_session"] is True


def test_clipboard_writer_reports_nonzero_exit(monkeypatch):
    class FakeStdin:
        def write(self, text):
            pass

        def close(self):
            pass

    class FakeProcess:
        def __init__(self, kwargs):
            self.stdin = FakeStdin()
            kwargs["stderr"].write("no wayland")

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(
        ClipboardTools.subprocess,
        "Popen",
        lambda args, **kwargs: FakeProcess(kwargs),
    )

    with pytest.raises(ClipboardTools.PeripheralError, match="no wayland"):
        ClipboardTools._run_clipboard_writer("wl-copy", ["wl-copy"], "hello")


def test_set_clipboard_linux_falls_back_after_writer_error(monkeypatch):
    calls = []

    def fake_writer(program, args, content, *, timeout=2.0):
        calls.append(program)
        if program == "wl-copy":
            raise ClipboardTools.PeripheralError("wl-copy failed: no wayland")
        return "ok"

    monkeypatch.setattr(ClipboardTools, "is_linux", lambda: True)
    monkeypatch.setattr(ClipboardTools, "is_windows", lambda: False)
    monkeypatch.setattr(ClipboardTools, "is_wayland", lambda: True)
    monkeypatch.setattr(
        ClipboardTools,
        "which",
        lambda name: "/usr/bin/" + name if name in ("wl-copy", "xclip") else None,
    )
    monkeypatch.setattr(ClipboardTools, "_run_clipboard_writer", fake_writer)

    result = ClipboardTools.set_clipboard("hello")

    assert result["success"] is True
    assert result["backend"] == "xclip"
    assert calls == ["wl-copy", "xclip"]


def test_clipboard_windows_uses_powershell_sta(monkeypatch):
    captured = []

    def fake_powershell(script, *, timeout=5.0, env=None, input_text=None, sta=False, strip=True):
        captured.append({"script": script, "input": input_text, "sta": sta, "strip": strip})
        if "Get-Clipboard" in script:
            return "windows text"
        return ""

    monkeypatch.setattr(ClipboardTools, "is_linux", lambda: False)
    monkeypatch.setattr(ClipboardTools, "is_windows", lambda: True)
    monkeypatch.setattr(ClipboardTools, "run_powershell", fake_powershell)

    got = ClipboardTools.get_clipboard()
    assert got["success"] is True
    assert got["content"] == "windows text"
    assert captured[-1]["sta"] is True
    assert captured[-1]["strip"] is False

    set_result = ClipboardTools.set_clipboard("to windows")
    assert set_result["success"] is True
    assert captured[-1]["input"] == "to windows"
    assert captured[-1]["sta"] is True


def test_set_clipboard_approval_hides_content():
    tools = build_tools(
        workspace_dir=".",
        files=False,
        math=False,
        web=False,
        code=False,
        images=False,
        interactions=False,
    )
    prepared = tools.prepare_tool_call("set_clipboard", {"content": "secret text"})
    safe = safe_arguments(prepared.spec, prepared.arguments)

    assert prepared.requires_approval is True
    assert safe["content"]["length"] == len("secret text")
    assert safe["content"]["lines"] == 1
    assert "secret" not in json.dumps(safe)


def test_get_media_status_linux_uses_playerctl(monkeypatch):
    calls = []

    def fake_run(command, *, timeout=8.0, env=None, input_text=None):
        calls.append(command)
        if command == ["playerctl", "-l"]:
            return NS(returncode=0, stdout="spotify\nvlc\n", stderr="")
        if command == ["playerctl", "status"]:
            return NS(returncode=0, stdout="Playing\n", stderr="")
        if command[:2] == ["playerctl", "metadata"]:
            return NS(
                returncode=0,
                stdout="spotify\tArtist\tTitle\tAlbum\n",
                stderr="",
            )
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(MediaTools, "is_linux", lambda: True)
    monkeypatch.setattr(MediaTools, "is_windows", lambda: False)
    monkeypatch.setattr(
        MediaTools,
        "which",
        lambda name: "/usr/bin/playerctl" if name == "playerctl" else None,
    )
    monkeypatch.setattr(MediaTools, "run_cmd", fake_run)

    result = MediaTools.get_media_status()

    assert result["success"] is True
    assert result["players"] == ["spotify", "vlc"]
    assert result["player"] == "spotify"
    assert result["status"] == "playing"
    assert result["title"] == "Title"
    assert result["artist"] == "Artist"
    assert result["album"] == "Album"
    assert result["backend"] == "playerctl"


def test_get_media_status_linux_rejects_unknown_player(monkeypatch):
    monkeypatch.setattr(MediaTools, "is_linux", lambda: True)
    monkeypatch.setattr(MediaTools, "is_windows", lambda: False)
    monkeypatch.setattr(
        MediaTools,
        "which",
        lambda name: "/usr/bin/playerctl" if name == "playerctl" else None,
    )
    monkeypatch.setattr(
        MediaTools,
        "run_cmd",
        lambda command, **kwargs: NS(
            returncode=0, stdout="brave.instance3074\n", stderr=""
        ),
    )

    result = MediaTools.get_media_status(player="playerctl")

    assert result["success"] is False
    assert "brave.instance3074" in result["error"]


def test_get_media_status_linux_without_players(monkeypatch):
    monkeypatch.setattr(MediaTools, "is_linux", lambda: True)
    monkeypatch.setattr(MediaTools, "is_windows", lambda: False)
    monkeypatch.setattr(
        MediaTools,
        "which",
        lambda name: "/usr/bin/playerctl" if name == "playerctl" else None,
    )
    monkeypatch.setattr(
        MediaTools,
        "run_cmd",
        lambda command, **kwargs: NS(returncode=0, stdout="", stderr=""),
    )

    result = MediaTools.get_media_status()

    assert result["success"] is True
    assert result["players"] == []
    assert result["status"] is None


def test_media_control_validates_and_runs_playerctl(monkeypatch):
    calls = []

    def fake_run(command, *, timeout=8.0, env=None, input_text=None):
        calls.append(command)
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(MediaTools, "is_linux", lambda: True)
    monkeypatch.setattr(MediaTools, "is_windows", lambda: False)
    monkeypatch.setattr(
        MediaTools,
        "which",
        lambda name: "/usr/bin/playerctl" if name == "playerctl" else None,
    )
    monkeypatch.setattr(MediaTools, "run_cmd", fake_run)

    assert MediaTools.media_control("play-pause")["success"] is True
    assert calls == [["playerctl", "play-pause"]]

    assert MediaTools.media_control("invalid")["success"] is False
    assert MediaTools.media_control("play", player="-bad")["success"] is False


def test_media_control_windows_uses_smtc(monkeypatch):
    captured = {}

    def fake_powershell(script, *, timeout=15.0, env=None, input_text=None, sta=False, strip=True):
        captured["script"] = script
        captured["env"] = env
        return ""

    monkeypatch.setattr(MediaTools, "is_linux", lambda: False)
    monkeypatch.setattr(MediaTools, "is_windows", lambda: True)
    monkeypatch.setattr(MediaTools, "run_powershell", fake_powershell)

    result = MediaTools.media_control("next", player="Spotify.exe")

    assert result["success"] is True
    assert result["backend"] == "smtc"
    assert captured["env"]["NLP_MEDIA_ACTION"] == "next"
    assert captured["env"]["NLP_MEDIA_PLAYER"] == "Spotify.exe"
    assert "TrySkipNextAsync" in captured["script"]
    assert "Spotify.exe" not in captured["script"]


def test_get_media_status_windows_parses_json(monkeypatch):
    payload = {
        "sessions": [
            {
                "id": "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify",
                "status": "Playing",
                "title": "Song",
                "artist": "Artist",
                "album": "Album",
            }
        ],
        "current": {
            "id": "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify",
            "status": "Playing",
            "title": "Song",
            "artist": "Artist",
            "album": "Album",
        },
    }
    captured = {}

    def fake_powershell(script, *, timeout=15.0, env=None, input_text=None, sta=False, strip=True):
        captured["script"] = script
        return json.dumps(payload)

    monkeypatch.setattr(MediaTools, "is_linux", lambda: False)
    monkeypatch.setattr(MediaTools, "is_windows", lambda: True)
    monkeypatch.setattr(MediaTools, "run_powershell", fake_powershell)

    result = MediaTools.get_media_status()

    assert result["success"] is True
    assert result["players"] == ["SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"]
    assert result["status"] == "playing"
    assert result["title"] == "Song"
    assert result["backend"] == "smtc"
    assert "GlobalSystemMediaTransportControlsSessionManager" in captured["script"]


def test_lock_screen_linux_uses_loginctl(monkeypatch):
    calls = []

    def fake_run(command, *, timeout=8.0, env=None, input_text=None):
        calls.append(command)
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(SystemTools, "is_linux", lambda: True)
    monkeypatch.setattr(SystemTools, "is_windows", lambda: False)
    monkeypatch.setattr(
        SystemTools,
        "which",
        lambda name: "/usr/bin/loginctl" if name == "loginctl" else None,
    )
    monkeypatch.setattr(SystemTools, "run_cmd", fake_run)
    monkeypatch.delenv("XDG_SESSION_ID", raising=False)

    result = SystemTools.lock_screen()

    assert result["success"] is True
    assert result["backend"] == "loginctl"
    assert calls == [["loginctl", "lock-session"]]


def test_lock_screen_linux_falls_back_to_xdg(monkeypatch):
    calls = []

    def fake_run(command, *, timeout=8.0, env=None, input_text=None):
        calls.append(command)
        if command[0] == "loginctl":
            return NS(returncode=1, stdout="", stderr="not in a session")
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(SystemTools, "is_linux", lambda: True)
    monkeypatch.setattr(SystemTools, "is_windows", lambda: False)
    monkeypatch.setattr(
        SystemTools,
        "which",
        lambda name: "/usr/bin/" + name if name in ("loginctl", "xdg-screensaver") else None,
    )
    monkeypatch.setattr(SystemTools, "run_cmd", fake_run)
    monkeypatch.delenv("XDG_SESSION_ID", raising=False)

    result = SystemTools.lock_screen()

    assert result["success"] is True
    assert result["backend"] == "xdg-screensaver"
    assert calls == [
        ["loginctl", "lock-session"],
        ["xdg-screensaver", "lock"],
    ]


def test_lock_screen_linux_no_tool_has_hint(monkeypatch):
    monkeypatch.setattr(SystemTools, "is_linux", lambda: True)
    monkeypatch.setattr(SystemTools, "is_windows", lambda: False)
    monkeypatch.setattr(SystemTools, "which", lambda name: None)

    result = SystemTools.lock_screen()

    assert result["success"] is False
    assert "loginctl" in result["error"]


def test_lock_screen_windows_uses_lock_work_station(monkeypatch):
    calls = []

    def fake_run(command, *, timeout=8.0, env=None, input_text=None):
        calls.append(command)
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(SystemTools, "is_linux", lambda: False)
    monkeypatch.setattr(SystemTools, "is_windows", lambda: True)
    monkeypatch.setattr(SystemTools, "run_cmd", fake_run)

    result = SystemTools.lock_screen()

    assert result["success"] is True
    assert result["backend"] == "LockWorkStation"
    assert calls == [["rundll32.exe", "user32.dll,LockWorkStation"]]


def test_brightness_diagnostics_hint_mentions_i2c_group(monkeypatch):
    monkeypatch.setattr(PC, "is_linux", lambda: True)
    monkeypatch.setattr(PC.os.path, "isdir", lambda path: False)
    monkeypatch.setattr(PC.glob, "glob", lambda pattern: ["/dev/i2c-0"])
    monkeypatch.setattr(PC.os, "access", lambda path, mode: False)
    monkeypatch.setattr(PC.os, "getuid", lambda: 1000)
    monkeypatch.setattr(PC.pwd, "getpwuid", lambda uid: NS(pw_name="alice", pw_gid=1000))
    monkeypatch.setattr(PC.os, "getgrouplist", lambda name, gid: [1000])
    monkeypatch.setattr(PC.os, "getgroups", lambda: [1000])
    monkeypatch.setattr(
        PC.grp,
        "getgrnam",
        lambda name: NS(gr_name="i2c", gr_gid=2000, gr_mem=[]),
    )

    diagnostics = PC.brightness_diagnostics()
    hint = PC.brightness_hint(diagnostics)

    assert diagnostics["backlight_interfaces"] == []
    assert diagnostics["i2c"]["devices"] == [{"path": "/dev/i2c-0", "accessible": False}]
    assert diagnostics["i2c"]["user_in_group"] is False
    assert "usermod -aG i2c" in hint


def test_brightness_hint_distinguishes_session_and_ddc_cases():
    no_group = {
        "backlight_interfaces": [],
        "i2c": {
            "devices": [{"path": "/dev/i2c-0", "accessible": False}],
            "group_exists": True,
            "user_in_group": True,
            "session_in_group": False,
        },
    }
    assert "Log out and log in again" in PC.brightness_hint(no_group)

    accessible = {
        "backlight_interfaces": [],
        "i2c": {
            "devices": [{"path": "/dev/i2c-0", "accessible": True}],
            "group_exists": True,
            "user_in_group": True,
            "session_in_group": True,
        },
    }
    accessible_hint = PC.brightness_hint(accessible)
    assert "DDC/CI" in accessible_hint
    assert "usermod" not in accessible_hint

    no_devices = {
        "backlight_interfaces": [],
        "i2c": {"devices": [], "group_exists": False, "user_in_group": None, "session_in_group": None},
    }
    no_devices_hint = PC.brightness_hint(no_devices)
    assert "/sys/class/backlight" in no_devices_hint
    assert "i2c-dev" in no_devices_hint


def test_get_brightness_no_displays_uses_diagnostic_hint(monkeypatch):
    class FakeSBC:
        def get_brightness(self, display=None):
            raise RuntimeError("no displays found")

        def list_monitors(self):
            return []

    monkeypatch.setattr(DisplayTools, "_import_sbc", lambda: FakeSBC())
    monkeypatch.setattr(DisplayTools, "brightness_hint", lambda: "DIAGNOSTIC HINT")

    result = DisplayTools.get_brightness()

    assert result["success"] is False
    assert "DIAGNOSTIC HINT" in result["error"]


def test_list_displays_no_monitors_uses_diagnostic_hint(monkeypatch):
    monkeypatch.setattr(DisplayTools, "_mss_monitors", lambda: ([], ["no mss"]))
    monkeypatch.setattr(DisplayTools, "module_available", lambda name: False)
    monkeypatch.setattr(DisplayTools, "is_linux", lambda: True)
    monkeypatch.setattr(DisplayTools, "brightness_hint", lambda: "DIAGNOSTIC HINT")

    result = DisplayTools.list_displays()

    assert result["success"] is False
    assert "DIAGNOSTIC HINT" in result["error"]


def test_capabilities_include_new_backends(monkeypatch):
    monkeypatch.setattr(PC, "is_linux", lambda: True)
    monkeypatch.setattr(PC, "is_windows", lambda: False)
    monkeypatch.setattr(PC, "which", lambda name: f"/usr/bin/{name}" if name == "notify-send" else None)
    monkeypatch.setattr(PC, "module_available", lambda name: False)

    capabilities = PC.detect_capabilities()

    assert capabilities["notifications"]["available"] is True
    assert capabilities["notifications"]["backend"] == "notify-send"
    assert "clipboard" in capabilities
    assert "media" in capabilities
    assert "lock" in capabilities
    assert capabilities["audio"]["output_backend"] is None
    assert "diagnostics" in capabilities["brightness"]
