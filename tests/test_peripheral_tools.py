"""Testy narzędzi peryferyjnych: rejestracja, jasność, screenshot, audio, druk."""
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))

from handlers.ToolHandle import ToolHandle
from tools import AudioTools, DisplayTools, PrintTools
from tools.PeripheralCommon import detect_capabilities
from tools.ToolBuilder import build_tools

PERIPHERAL_TOOLS = {
    "get_peripheral_capabilities",
    "list_displays",
    "get_brightness",
    "set_brightness",
    "take_screenshot",
    "get_volume",
    "set_volume",
    "list_audio_outputs",
    "set_audio_output",
    "send_notification",
    "get_clipboard",
    "set_clipboard",
    "get_media_status",
    "media_control",
    "lock_screen",
    "list_printers",
    "print_document",
    "cancel_print_job",
}


def png_bytes(size=(8, 6)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "blue").save(buffer, format="PNG")
    return buffer.getvalue()


def test_peripheral_tools_are_registered_with_expected_risk():
    tools = build_tools(
        workspace_dir=".", files=False, math=False, web=False, code=False,
        images=False, interactions=False,
    )
    by_name = {item["function"]["name"]: item for item in tools.get_tools_list()}
    assert PERIPHERAL_TOOLS <= set(by_name)
    assert by_name["get_brightness"]["function"]["name"] == "get_brightness"

    assert tools.get_policy("get_brightness") == "allow"
    assert tools.get_policy("set_brightness") == "ask"
    assert tools.get_policy("take_screenshot") == "ask"
    assert tools.get_policy("print_document") == "ask"
    assert tools.get_policy("list_audio_outputs") == "allow"
    assert tools.get_policy("set_audio_output") == "ask"
    assert tools.get_policy("send_notification") == "allow"
    assert tools.get_policy("get_clipboard") == "ask"
    assert tools.get_policy("set_clipboard") == "ask"
    assert tools.get_policy("get_media_status") == "allow"
    assert tools.get_policy("media_control") == "ask"
    assert tools.get_policy("lock_screen") == "ask"


def test_capabilities_report_supported_print_formats():
    capabilities = detect_capabilities()
    assert capabilities["platform"]
    assert ".pdf" in capabilities["printing"]["formats"]
    assert ".docx" not in capabilities["printing"]["formats"]


def test_set_brightness_delta_clamps_at_100(monkeypatch):
    class FakeSBC:
        def __init__(self):
            self.values = [95]
            self.calls = []

        def list_monitors(self):
            return ["built-in"]

        def get_brightness(self, display=None):
            return self.values[0]

        def set_brightness(self, value, display=None):
            self.calls.append((value, display))
            self.values[0] = value

    fake = FakeSBC()
    monkeypatch.setattr(DisplayTools, "_import_sbc", lambda: fake)

    result = DisplayTools.set_brightness(delta=10)

    assert result["success"] is True
    assert fake.calls == [(100, None)]
    assert result["monitors"][0]["brightness"] == 100

    invalid = DisplayTools.set_brightness(value=150)
    assert invalid["success"] is False
    assert "between 0 and 100" in invalid["error"]


def test_take_screenshot_saves_png_and_converts_jpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(
        DisplayTools, "_capture_screenshot",
        lambda monitor, region: (png_bytes((12, 9)), "mss", []),
    )

    png_path = tmp_path / "shot.png"
    result = DisplayTools.take_screenshot(path=str(png_path))
    assert result["success"] is True
    assert result["width"] == 12 and result["height"] == 9
    assert png_path.read_bytes().startswith(b"\x89PNG")

    jpg_path = tmp_path / "shot.jpg"
    converted = DisplayTools.take_screenshot(path=str(jpg_path))
    assert converted["success"] is True
    assert Image.open(jpg_path).format == "JPEG"


def test_wayland_prefers_native_fallback_before_mss(monkeypatch):
    calls = []

    def fallback(monitor, region, warnings):
        calls.append("fallback")
        return png_bytes(), "grim", warnings

    def mss_capture(monitor, region, warnings):
        calls.append("mss")
        return png_bytes(), "mss", warnings

    monkeypatch.setattr(DisplayTools, "is_linux", lambda: True)
    monkeypatch.setattr(DisplayTools, "_is_wayland", lambda: True)
    monkeypatch.setattr(DisplayTools, "_capture_linux_fallback", fallback)
    monkeypatch.setattr(DisplayTools, "_capture_with_mss", mss_capture)

    _data, backend, _warnings = DisplayTools._capture_screenshot(0, None)

    assert backend == "grim"
    assert calls == ["fallback"]


def test_take_screenshot_default_path_uses_workspace(tmp_path, monkeypatch):
    tools = ToolHandle(
        primary_root=tmp_path,
        policy_overrides={"take_screenshot": "allow"},
    )
    DisplayTools.register_tools(tools)
    monkeypatch.setattr(
        DisplayTools, "_capture_screenshot",
        lambda monitor, region: (png_bytes(), "mss", []),
    )

    prepared = tools.prepare_tool_call("take_screenshot", {})
    assert prepared.requires_approval is False
    payload = json.loads(tools.execute_prepared(prepared))

    assert payload["success"] is True
    saved = Path(payload["result"]["path"])
    assert saved.parent == tmp_path / "screenshots"
    assert saved.exists()


def test_get_and_set_volume_use_pactl(monkeypatch):
    calls = []

    def pactl_run(command, *, timeout=8.0, env=None):
        calls.append(command)
        if command[:2] == ["pactl", "get-default-sink"]:
            return NS(returncode=0, stdout="alsa_output.pci\n", stderr="")
        if command[:2] == ["pactl", "get-sink-volume"]:
            return NS(
                returncode=0,
                stdout="Volume: front-left: 32768 / 50% / -18.06 dB\n",
                stderr="",
            )
        if command[:2] == ["pactl", "get-sink-mute"]:
            return NS(returncode=0, stdout="Mute: no\n", stderr="")
        return NS(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(AudioTools, "is_windows", lambda: False)
    monkeypatch.setattr(AudioTools, "is_linux", lambda: True)
    monkeypatch.setattr(AudioTools, "which", lambda name: "/usr/bin/pactl" if name == "pactl" else None)
    monkeypatch.setattr(AudioTools, "run_cmd", pactl_run)

    current = AudioTools.get_volume()
    assert current["success"] is True
    assert current["volume"] == 50
    assert current["muted"] is False
    assert current["backend"] == "pactl"

    changed = AudioTools.set_volume(delta=-10)
    assert changed["success"] is True
    assert ["pactl", "set-sink-volume", "alsa_output.pci", "-10%"] in calls


def test_print_document_rejects_docx(tmp_path):
    docx = tmp_path / "report.docx"
    docx.write_bytes(b"placeholder")

    result = PrintTools.print_document(str(docx))

    assert result["success"] is False
    assert "convert the file to pdf" in result["error"].lower()


def test_print_document_builds_lp_command(tmp_path, monkeypatch):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    calls = []

    def lp_run(command, *, timeout=8.0, env=None):
        calls.append(command)
        return NS(returncode=0, stdout="request id is Office-42 (1 file(s))\n", stderr="")

    monkeypatch.setattr(PrintTools, "is_linux", lambda: True)
    monkeypatch.setattr(PrintTools, "is_windows", lambda: False)
    monkeypatch.setattr(PrintTools, "which", lambda name: "/usr/bin/lp" if name == "lp" else None)
    monkeypatch.setattr(PrintTools, "run_cmd", lp_run)

    result = PrintTools.print_document(
        str(pdf), printer="Office", copies=2, pages="1-2", duplex="long-edge"
    )

    assert result["success"] is True
    assert result["job_id"] == "Office-42"
    assert calls == [[
        "lp", "-d", "Office", "-n", "2", "-P", "1-2",
        "-o", "sides=two-sided-long-edge", str(pdf),
    ]]


def test_list_printers_parses_lpstat(monkeypatch):
    def lpstat_run(command, *, timeout=8.0, env=None):
        if command == ["lpstat", "-p"]:
            return NS(
                returncode=0,
                stdout=(
                    "printer Office is idle. enabled since today\n"
                    "printer Home is idle. enabled since today\n"
                ),
                stderr="",
            )
        return NS(returncode=0, stdout="system default destination: Office\n", stderr="")

    monkeypatch.setattr(PrintTools, "is_linux", lambda: True)
    monkeypatch.setattr(PrintTools, "which", lambda name: "/usr/bin/lpstat")
    monkeypatch.setattr(PrintTools, "run_cmd", lpstat_run)

    result = PrintTools.list_printers()

    assert result["success"] is True
    assert [p["name"] for p in result["printers"]] == ["Office", "Home"]
    assert [p["default"] for p in result["printers"]] == [True, False]


def test_windows_print_rejects_unsupported_options(tmp_path, monkeypatch):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(PrintTools, "is_linux", lambda: False)
    monkeypatch.setattr(PrintTools, "is_windows", lambda: True)

    result = PrintTools.print_document(str(pdf), copies=2)

    assert result["success"] is False
    assert "not supported on windows" in result["error"].lower()
