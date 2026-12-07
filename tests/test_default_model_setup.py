from __future__ import annotations

import io
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS
from typing import Any
import zipfile

from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import Cli, HardwareDetector, ModelCatalog, ModelSetup, main as app_main
from core.AgentAdapter import AgentBase
from core.Attachments import AttachmentStore
from core.ChatStore import ChatStore, SettingsStore
from core.HardwareDetector import HardwareProfile
from core.Interactions import InteractionBroker
from core.ModelSetup import LlamaServerManager, ModelSetupService, OllamaManager
from core.WebGui import create_app
from handlers.ToolHandle import ToolHandle


def _hw(
    *,
    os_name: str = "Windows",
    arch: str = "AMD64",
    ram_gb: float = 16.0,
    free_disk_gb: float = 100.0,
    gpu_name: str | None = "NVIDIA GeForce RTX 4060",
    vram_gb: float | None = 8.0,
    gpu_active: bool = True,
    backend: str = "cuda",
    vulkan_available: bool = True,
) -> HardwareProfile:
    return HardwareProfile(
        os_name=os_name,
        os_version=f"{os_name}-test",
        arch=arch,
        cpu_name="Test CPU",
        cpu_cores=8,
        cpu_threads=16,
        ram_gb=ram_gb,
        free_disk_gb=free_disk_gb,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        gpu_active=gpu_active,
        backend=backend,
        vulkan_available=vulkan_available,
    )


class _FakeAgent(AgentBase):
    def __init__(self) -> None:
        self.model = ""

    def reset(self) -> None:
        pass

    def load_history(self, messages: list[dict]) -> None:
        pass

    def stream(self, user_text: str, attachments: Any = None):
        yield {"type": "token", "text": "ok"}


class _FakeProvider:
    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str = "http://127.0.0.1:11434/v1",
        models: list[str] | None = None,
        tool_handle: ToolHandle | None = None,
        api_key: str = "ollam",
        strict_models: bool = False,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.ToolsHandle = tool_handle
        self.api_key = api_key
        self._models = list(models) if models is not None else ([model] if model else [])
        self._strict_models = strict_models

    def GetModels(self) -> Any:
        return [NS(id=name) for name in self._models]

    def SetModel(self, name: str) -> bool:
        if self._strict_models and name not in self._models:
            return False
        self.model = name
        return True

    def GetNumCtx(self) -> int:
        return 16384

    def EnsureContextBudget(self, messages: Any, **_kwargs: Any) -> Any:
        return messages

    def Chat(self, messages: Any, **_kwargs: Any) -> Any:
        return ""

    def ChatStream(self, messages: Any, **_kwargs: Any) -> Any:
        return iter(())

    def ChatNoTools(self, messages: Any, **_kwargs: Any) -> Any:
        return ""

    def close(self) -> None:
        pass


# --- 1. HardwareDetector ---


def test_detect_hardware_windows_cuda(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(HardwareDetector.platform, "system", lambda: "Windows")
    monkeypatch.setattr(HardwareDetector.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(HardwareDetector, "_detect_ram_gb", lambda _os: 64.0)
    monkeypatch.setattr(HardwareDetector, "_detect_free_disk_gb", lambda _p: 150.0)
    monkeypatch.setattr(HardwareDetector, "_detect_nvidia_gpu", lambda: ("NVIDIA GeForce RTX 5070", 12.0))
    monkeypatch.setattr(HardwareDetector, "_detect_vulkan_gpu", lambda: (True, "NVIDIA GeForce RTX 5070"))

    profile = HardwareDetector.detect_hardware(tmp_path)
    assert profile.backend == "cuda"
    assert profile.gpu_active is True
    assert profile.gpu_name == "NVIDIA GeForce RTX 5070"
    assert profile.vram_gb == 12.0
    assert profile.ram_gb == 64.0
    assert profile.platform_label() == "Windows AMD64 + CUDA"


def test_detect_hardware_windows_wmi_4gb_cap_ignored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(HardwareDetector.platform, "system", lambda: "Windows")
    monkeypatch.setattr(HardwareDetector.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(HardwareDetector, "_detect_ram_gb", lambda _os: 32.0)
    monkeypatch.setattr(HardwareDetector, "_detect_free_disk_gb", lambda _p: 80.0)
    monkeypatch.setattr(HardwareDetector, "_detect_nvidia_gpu", lambda: None)
    monkeypatch.setattr(HardwareDetector, "_detect_vulkan_gpu", lambda: (False, None))
    monkeypatch.setattr(
        HardwareDetector,
        "_run_cmd",
        lambda args, timeout=2.0: json.dumps([
            {"Name": "Microsoft Basic Display Adapter", "AdapterRAM": 0},
            {"Name": "AMD Radeon RX 7800 XT", "AdapterRAM": 4293918720},
        ])
        if "Win32_VideoController" in " ".join(args)
        else None,
    )

    profile = HardwareDetector.detect_hardware(tmp_path)
    assert profile.gpu_name == "AMD Radeon RX 7800 XT"
    assert profile.vram_gb is None
    assert profile.backend == "vulkan"
    assert profile.gpu_active is True


def test_detect_hardware_linux_vulkan_and_drm_vram(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(HardwareDetector.platform, "system", lambda: "Linux")
    monkeypatch.setattr(HardwareDetector.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(HardwareDetector, "_detect_ram_gb", lambda _os: 32.0)
    monkeypatch.setattr(HardwareDetector, "_detect_free_disk_gb", lambda _p: 120.0)
    monkeypatch.setattr(HardwareDetector, "_detect_nvidia_gpu", lambda: None)
    monkeypatch.setattr(
        HardwareDetector,
        "_detect_vulkan_gpu",
        lambda: HardwareDetector._parse_vulkan_summary(
            "GPU0:\n  deviceName = AMD Radeon RX 7900 XTX\n  deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
            "GPU1:\n  deviceName = llvmpipe\n  deviceType = PHYSICAL_DEVICE_TYPE_CPU\n"
        ),
    )
    monkeypatch.setattr(HardwareDetector, "_detect_linux_drm_vram", lambda: 24.0)

    profile = HardwareDetector.detect_hardware(tmp_path)
    assert profile.os_name == "Linux"
    assert profile.backend == "vulkan"
    assert profile.vulkan_available is True
    assert profile.gpu_name == "AMD Radeon RX 7900 XTX"
    assert profile.vram_gb == 24.0
    assert profile.platform_label() == "Linux x86_64 + Vulkan"


def test_detect_hardware_cpu_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(HardwareDetector.platform, "system", lambda: "Linux")
    monkeypatch.setattr(HardwareDetector.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(HardwareDetector, "_detect_ram_gb", lambda _os: 8.0)
    monkeypatch.setattr(HardwareDetector, "_detect_free_disk_gb", lambda _p: 40.0)
    monkeypatch.setattr(HardwareDetector, "_detect_nvidia_gpu", lambda: None)
    monkeypatch.setattr(HardwareDetector, "_detect_vulkan_gpu", lambda: (False, None))
    monkeypatch.setattr(HardwareDetector, "_detect_linux_drm_vram", lambda: None)
    monkeypatch.setattr(HardwareDetector, "_detect_linux_lspci_gpu", lambda: None)

    profile = HardwareDetector.detect_hardware(tmp_path)
    assert profile.backend == "cpu"
    assert profile.gpu_active is False
    assert profile.gpu_name is None


# --- 2. ModelCatalog (8 GB - 32 GB VRAM & CPU) ---


def test_model_catalog_recommendations_across_vram_tiers() -> None:
    rec_8gb = ModelCatalog.recommend_packs(_hw(vram_gb=8.0, ram_gb=16.0))
    assert rec_8gb["recommended_pack_id"] == "balanced"
    assert rec_8gb["recommended_model_id"] == "qwen3.5:4b"

    rec_12gb = ModelCatalog.recommend_packs(_hw(vram_gb=11.9, ram_gb=64.0))
    assert rec_12gb["recommended_pack_id"] == "quality"
    assert rec_12gb["recommended_model_id"] == "qwen3.5:9b"
    quality_pack = next(p for p in rec_12gb["packs"] if p["id"] == "quality")
    qwen_14b = next(m for m in quality_pack["models"] if m["id"] == "qwen3:14b")
    assert qwen_14b["status"] == "compatible"

    rec_32gb = ModelCatalog.recommend_packs(_hw(vram_gb=32.0, ram_gb=64.0))
    assert rec_32gb["recommended_pack_id"] == "max"
    assert rec_32gb["recommended_model_id"] == "qwen3.5:27b"
    max_pack = next(p for p in rec_32gb["packs"] if p["id"] == "max")
    assert {m["id"] for m in max_pack["models"]} == {"qwen3.5:27b", "gemma4:31b"}

    rec_cpu = ModelCatalog.recommend_packs(_hw(gpu_name=None, vram_gb=None, gpu_active=False, backend="cpu", ram_gb=8.0))
    assert rec_cpu["recommended_pack_id"] == "fast"
    assert rec_cpu["recommended_model_id"] == "qwen3.5:2b"


def test_model_catalog_low_disk_marks_insufficient_disk() -> None:
    rec = ModelCatalog.recommend_packs(_hw(vram_gb=32.0, free_disk_gb=4.5))
    max_pack = next(p for p in rec["packs"] if p["id"] == "max")
    assert max_pack["status"] == "insufficient_disk"
    assert rec["recommended_pack_id"] == "fast"


# --- 3. OllamaManager ---


def test_ollama_manager_three_states_and_confirm_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mgr = OllamaManager()
    fake_bin = tmp_path / "ollama.exe"
    fake_bin.write_text("bin", encoding="utf-8")

    # 1) running
    monkeypatch.setattr(mgr, "find_binary", lambda: fake_bin)
    monkeypatch.setattr(
        ModelSetup.requests,
        "get",
        lambda *_a, **_kw: NS(status_code=200, json=lambda: {"models": [{"name": "qwen3.5:4b"}]}),
    )
    st_running = mgr.detect()
    assert st_running["status"] == "running"
    assert st_running["installed_models"] == ["qwen3.5:4b"]

    # 2) installed_not_running
    def _fail_get(*_a, **_kw):
        raise ConnectionError("offline")

    monkeypatch.setattr(ModelSetup.requests, "get", _fail_get)
    st_stopped = mgr.detect()
    assert st_stopped["status"] == "installed_not_running"
    assert st_stopped["binary_path"] == str(fake_bin)

    # 3) not_installed
    monkeypatch.setattr(mgr, "find_binary", lambda: None)
    st_missing = mgr.detect()
    assert st_missing["status"] == "not_installed"

    with pytest.raises(ValueError):
        mgr.install(confirmed=False)


def test_ollama_pull_ndjson_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = OllamaManager()
    lines = [
        json.dumps({"status": "pulling manifest"}),
        json.dumps({"status": "downloading", "completed": 50, "total": 100}),
        json.dumps({"status": "success", "completed": 100, "total": 100}),
    ]

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=True):
            return iter(lines)

    monkeypatch.setattr(ModelSetup.requests, "post", lambda *_a, **_kw: FakeResp())
    events: list[dict] = []
    mgr.pull_model("qwen3.5:4b", on_progress=events.append)
    assert events[1]["percent"] == 50.0
    assert events[-1]["status"] == "success"


def test_creation_flags_never_combines_no_window_and_detached() -> None:
    detached_flag = getattr(ModelSetup.subprocess, "DETACHED_PROCESS", 0)
    no_window_flag = getattr(ModelSetup.subprocess, "CREATE_NO_WINDOW", 0)
    flags = ModelSetup._creation_flags(detached=True)
    if no_window_flag and detached_flag:
        assert not ((flags & no_window_flag) and (flags & detached_flag))


def test_ollama_start_prefers_windows_tray_app_and_polls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mgr = OllamaManager()
    cli_exe = tmp_path / "ollama.exe"
    app_exe = tmp_path / "ollama app.exe"
    cli_exe.write_text("cli", encoding="utf-8")
    app_exe.write_text("app", encoding="utf-8")

    monkeypatch.setattr(ModelSetup.platform, "system", lambda: "Windows")
    monkeypatch.setattr(mgr, "find_binary", lambda: cli_exe)

    states = iter([
        {"status": "installed_not_running", "binary_path": str(cli_exe), "endpoint": "http://127.0.0.1:11434/v1", "installed_models": []},
        {"status": "installed_not_running", "binary_path": str(cli_exe), "endpoint": "http://127.0.0.1:11434/v1", "installed_models": []},
        {"status": "running", "binary_path": str(cli_exe), "endpoint": "http://127.0.0.1:11434/v1", "installed_models": []},
    ])
    monkeypatch.setattr(mgr, "detect", lambda _ep="": next(states))
    monkeypatch.setattr(ModelSetup.time, "sleep", lambda _s: None)

    spawned: list[list[str]] = []

    class FakeProc:
        returncode = 0

        def poll(self):
            return None

    def _fake_popen(cmd, **_kw):
        spawned.append(cmd)
        return FakeProc()

    monkeypatch.setattr(ModelSetup.subprocess, "Popen", _fake_popen)
    res = mgr.start(hw=_hw(), wait_seconds=5.0)
    assert res["status"] == "running"
    assert spawned == [[str(app_exe)]]


def test_setup_service_prefers_ollama_when_installed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ModelSetup, "detect_hardware", lambda _p=None: _hw(vram_gb=8.0))
    service = ModelSetupService(data_dir=tmp_path)
    monkeypatch.setattr(
        service.ollama,
        "detect",
        lambda endpoint="http://127.0.0.1:11434/v1": {
            "status": "installed_not_running",
            "binary_path": "C:/Ollama/ollama.exe",
            "endpoint": endpoint,
            "installed_models": [],
        },
    )
    st = service.get_status({"model_backend": "auto"})
    assert st["recommended_engine"] == "ollama"
    assert st["needs_setup"] is True

    monkeypatch.setattr(
        service.ollama,
        "detect",
        lambda endpoint="http://127.0.0.1:11434/v1": {
            "status": "not_installed",
            "binary_path": None,
            "endpoint": endpoint,
            "installed_models": [],
        },
    )
    st_missing = service.get_status({"model_backend": "auto"})
    assert st_missing["recommended_engine"] == "local"


# --- 4. LlamaServerManager ---


def test_llama_select_release_asset_windows_and_linux() -> None:
    assets = [
        {"name": "llama-b1234-bin-win-cpu-x64.zip", "browser_download_url": "https://example/win-cpu.zip"},
        {"name": "llama-b1234-bin-win-vulkan-x64.zip", "browser_download_url": "https://example/win-vk.zip"},
        {"name": "llama-b1234-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://example/lin-cpu.tar.gz"},
        {"name": "llama-b1234-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://example/lin-vk.tar.gz"},
    ]
    win_gpu = LlamaServerManager.select_release_asset(assets, _hw(os_name="Windows", backend="cuda", gpu_active=True))
    win_cpu = LlamaServerManager.select_release_asset(assets, _hw(os_name="Windows", backend="cpu", gpu_active=False))
    lin_gpu = LlamaServerManager.select_release_asset(assets, _hw(os_name="Linux", backend="vulkan", gpu_active=True))
    lin_cpu = LlamaServerManager.select_release_asset(assets, _hw(os_name="Linux", backend="cpu", gpu_active=False))

    assert win_gpu is not None and "win-vulkan-x64" in win_gpu["name"]
    assert win_cpu is not None and "win-cpu-x64" in win_cpu["name"]
    assert lin_gpu is not None and "ubuntu-vulkan-x64" in lin_gpu["name"]
    assert lin_cpu is not None and "ubuntu-x64" in lin_cpu["name"]


def test_llama_ensure_binary_skips_non_binary_release_and_cudart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mgr = LlamaServerManager(tmp_path)
    releases_payload = [
        {"tag_name": "v1.1.0", "draft": False, "assets": [{"name": "llama-v1.1.0.tar.gz", "browser_download_url": "https://example/src.tar.gz"}]},
        {
            "tag_name": "b12930",
            "draft": False,
            "assets": [
                {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/cudart.zip"},
                {"name": "llama-b12930-bin-win-vulkan-x64.zip", "browser_download_url": "https://example/win-vk.zip"},
            ],
        },
    ]

    monkeypatch.setattr(
        ModelSetup.requests,
        "get",
        lambda *_a, **_kw: NS(status_code=200, raise_for_status=lambda: None, json=lambda: releases_payload),
    )
    downloaded_urls: list[str] = []

    def _fake_stream(url, target_path, **_kw):
        downloaded_urls.append(url)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target_path, "w") as zf:
            zf.writestr("llama-server.exe", "stub")
        return target_path

    monkeypatch.setattr(ModelSetup, "_stream_download", _fake_stream)
    monkeypatch.setattr(ModelSetup.platform, "system", lambda: "Windows")
    binary = mgr.ensure_binary(_hw(os_name="Windows", backend="cuda", gpu_active=True))
    assert downloaded_urls == ["https://example/win-vk.zip"]
    assert binary.name == "llama-server.exe"
    assert binary.is_file()


def test_safe_extract_zip_rejects_traversal(tmp_path: Path) -> None:
    bad_zip = tmp_path / "bad.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.txt", "oops")
    bad_zip.write_bytes(buf.getvalue())

    with pytest.raises(ValueError, match="Niebezpieczna"):
        ModelSetup._safe_extract_zip(bad_zip, tmp_path / "out")


def test_llama_download_model_and_lifecycle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mgr = LlamaServerManager(tmp_path)
    spec = ModelCatalog.get_default_model()

    class FakeDownloadResp:
        headers = {"content-length": "8"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024):
            yield b"GGUF"
            yield b"DATA"

    monkeypatch.setattr(ModelSetup.requests, "get", lambda *_a, **_kw: FakeDownloadResp())
    progress_events: list[dict] = []
    model_path = mgr.download_model(spec, on_progress=progress_events.append)
    assert model_path.is_file()
    assert model_path.read_bytes() == b"GGUFDATA"
    assert not model_path.with_suffix(".gguf.part").exists()
    assert progress_events[-1]["percent"] == 100.0
    assert spec.gguf_filename in mgr.list_installed_files()

    # Lifecycle start -> health -> stop
    exe_name = "llama-server.exe" if ModelSetup.platform.system() == "Windows" else "llama-server"
    fake_exe = mgr.runtime_dir / exe_name
    fake_exe.parent.mkdir(parents=True, exist_ok=True)
    fake_exe.write_text("stub", encoding="utf-8")

    class FakeProc:
        def __init__(self) -> None:
            self.stderr = io.StringIO("")
            self._code: int | None = None

        def poll(self):
            return self._code

        def terminate(self):
            self._code = 0

        def wait(self, timeout=5):
            self._code = 0
            return 0

        def kill(self):
            self._code = -9

    fake_proc = FakeProc()
    monkeypatch.setattr(ModelSetup.subprocess, "Popen", lambda *_a, **_kw: fake_proc)
    monkeypatch.setattr(ModelSetup.requests, "get", lambda *_a, **_kw: NS(status_code=200))

    endpoint = mgr.start(model_path, spec.id, hw=_hw(), port=18080)
    assert endpoint == "http://127.0.0.1:18080/v1"
    assert mgr.is_running() is True
    mgr.stop()
    assert mgr.is_running() is False


# --- 5. API (TestClient) ---


def test_setup_api_status_and_install_local_and_ollama(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ModelSetup, "detect_hardware", lambda _p=None: _hw(vram_gb=12.0, ram_gb=32.0))
    settings_store = SettingsStore(tmp_path / "settings.json")
    chat_store = ChatStore(tmp_path / "chats")
    attachment_store = AttachmentStore(tmp_path / "attachments")
    tool_handle = ToolHandle()
    service = ModelSetupService(data_dir=tmp_path)

    monkeypatch.setattr(
        service.ollama,
        "detect",
        lambda endpoint="http://127.0.0.1:11434/v1": {
            "status": "not_installed",
            "binary_path": None,
            "endpoint": endpoint,
            "installed_models": [],
        },
    )
    monkeypatch.setattr(service.llama, "ensure_binary", lambda *_a, **_kw: tmp_path / "llama-server")
    fake_gguf = tmp_path / "models" / "Qwen3.5-9B-Q4_K_M.gguf"
    fake_gguf.parent.mkdir(parents=True, exist_ok=True)
    fake_gguf.write_bytes(b"gguf")
    monkeypatch.setattr(service.llama, "download_model", lambda *_a, **_kw: fake_gguf)
    monkeypatch.setattr(service.llama, "start", lambda *_a, **_kw: "http://127.0.0.1:19001/v1")

    provider = _FakeProvider(
        model=None,
        base_url="http://127.0.0.1:11434/v1",
        models=["qwen3.5:9b"],
        tool_handle=tool_handle,
    )
    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=chat_store,
        tool_handle=tool_handle,
        provider=provider,
        stt=app_main.DisabledSTT(),
        tts=app_main.DisabledTTS(),
        agent_factory=lambda _s: _FakeAgent(),
        attachment_store=attachment_store,
        audio_enabled=False,
        config_locked=False,
        provider_factory=lambda s: _FakeProvider(
            model=s.get("ollama_model"),
            base_url=str(s.get("ollama_endpoint") or "http://127.0.0.1:11434/v1"),
            models=[str(s.get("ollama_model") or "qwen3.5:9b")],
        ),
        setup_service=service,
    )
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        st = client.get("/api/setup/status").json()
        assert st["recommended_engine"] == "local"
        assert st["recommended_model_id"] == "qwen3.5:9b"
        assert st["needs_setup"] is True

        # Wymaga confirmed=True
        bad = client.post(
            "/api/setup/models/install",
            json={"engine": "local", "model_id": "qwen3.5:9b", "confirmed": False},
        )
        assert bad.status_code == 400

        # Instalacja synchroniczna przez serwis lub background z API
        res = service.install_and_activate("local", "qwen3.5:9b", settings_store, confirmed=True)
        assert res["ok"] is True
        saved = settings_store.get()
        assert saved["model_backend"] == "local"
        assert saved["ollama_model"] == "qwen3.5:9b"
        assert saved["ollama_endpoint"] == "http://127.0.0.1:19001/v1"


# --- 6. CLI parity (/hardware, /models, /setup, --setup, non-TTY) ---


def test_cli_parse_args_setup_flag() -> None:
    args, extra = app_main.parse_args(["--setup"])
    assert args.setup is True
    assert args.gui is False
    assert extra == []


def test_cli_hardware_models_and_setup_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ModelSetup, "detect_hardware", lambda _p=None: _hw(vram_gb=8.0, ram_gb=16.0))
    service = ModelSetupService(data_dir=tmp_path)
    monkeypatch.setattr(
        service.ollama,
        "detect",
        lambda endpoint="http://127.0.0.1:11434/v1": {
            "status": "not_installed",
            "binary_path": None,
            "endpoint": endpoint,
            "installed_models": [],
        },
    )
    monkeypatch.setattr(service.llama, "ensure_binary", lambda *_a, **_kw: tmp_path / "llama-server")
    fake_gguf = tmp_path / "models" / "Qwen3.5-4B-Q4_K_M.gguf"

    def _fake_download(*_a, **_kw):
        fake_gguf.parent.mkdir(parents=True, exist_ok=True)
        fake_gguf.write_bytes(b"gguf")
        return fake_gguf

    monkeypatch.setattr(service.llama, "download_model", _fake_download)
    monkeypatch.setattr(service.llama, "start", lambda *_a, **_kw: "http://127.0.0.1:19002/v1")

    settings_store = SettingsStore(tmp_path / "settings.json")
    chat_store = ChatStore(tmp_path / "chats")
    tool_handle = ToolHandle()
    provider = _FakeProvider(
        model=None,
        base_url="http://127.0.0.1:11434/v1",
        models=[],
        strict_models=True,
    )

    def _provider_factory(s: dict) -> _FakeProvider:
        model_id = str(s.get("ollama_model") or "")
        return _FakeProvider(
            model=model_id or None,
            base_url=str(s.get("ollama_endpoint") or "http://127.0.0.1:11434/v1"),
            models=[model_id] if model_id else [],
        )

    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=chat_store,
        tool_handle=tool_handle,
        provider=provider,
        stt=app_main.DisabledSTT(),
        tts=app_main.DisabledTTS(),
        agent_factory=lambda _s: _FakeAgent(),
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=False,
        interaction_broker=InteractionBroker(),
        provider_factory=_provider_factory,
        provider_warning="Brak połączenia z serwerem modeli.",
        setup_service=service,
    )

    # Non-TTY nie uruchamia kreatora na starcie
    monkeypatch.setattr(Cli.sys.stdin, "isatty", lambda: False)
    inputs = iter([
        "/hardware",
        "/models",   # brak pobranych modeli przed /setup
        "/setup",
        "1",         # llama-server
        "",          # Enter = polecany (qwen3.5:4b)
        "t",         # potwierdzenie
        "/models",   # po /setup pokazuje pobrany model
        "anuluj",
        "exit",
    ])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))

    try:
        rc = Cli.run_cli(runtime)
        assert rc == 0
        out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
        assert "Inspekcja systemu" in out
        assert "NVIDIA GeForce RTX 4060" in out
        assert "Brak pobranych modeli. Użyj /setup" in out
        assert "Pakiety modeli" in out
        assert "Aktywny model: qwen3.5:4b" in out
        assert "Dostępne pobrane modele:" in out
        assert "qwen3.5:4b (llama-server) [AKTYWNY]" in out
        assert "Anulowano wybór modelu." in out
        assert runtime.provider_warning is None
        assert settings_store.get()["ollama_model"] == "qwen3.5:4b"
        assert settings_store.get()["model_backend"] == "local"
    finally:
        runtime.close()


def test_cli_setup_reminds_running_ollama_and_models_switches_installed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ModelSetup, "detect_hardware", lambda _p=None: _hw(vram_gb=11.9, ram_gb=64.0))
    service = ModelSetupService(data_dir=tmp_path)
    monkeypatch.setattr(
        service.ollama,
        "detect",
        lambda endpoint="http://127.0.0.1:11434/v1": {
            "status": "running",
            "binary_path": "C:/Ollama/ollama.exe",
            "endpoint": endpoint,
            "installed_models": ["qwen3.5:4b", "qwen3.5:9b"],
        },
    )

    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.update({"ollama_model": "qwen3.5:4b", "model_backend": "ollama"})
    provider = _FakeProvider(
        model="qwen3.5:4b",
        base_url="http://127.0.0.1:11434/v1",
        models=["qwen3.5:4b", "qwen3.5:9b"],
    )
    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=ChatStore(tmp_path / "chats"),
        tool_handle=ToolHandle(),
        provider=provider,
        stt=app_main.DisabledSTT(),
        tts=app_main.DisabledTTS(),
        agent_factory=lambda _s: _FakeAgent(),
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=False,
        interaction_broker=InteractionBroker(),
        provider_factory=lambda s: _FakeProvider(
            model=s.get("ollama_model"),
            base_url=str(s.get("ollama_endpoint") or "http://127.0.0.1:11434/v1"),
            models=["qwen3.5:4b", "qwen3.5:9b"],
        ),
        setup_service=service,
    )

    monkeypatch.setattr(Cli.sys.stdin, "isatty", lambda: False)
    inputs = iter(["/setup", "anuluj", "/models", "2", "exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    try:
        assert Cli.run_cli(runtime) == 0
        out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
        assert "Masz już uruchomioną Ollamę (qwen3.5:4b, qwen3.5:9b)" in out
        assert "[1] qwen3.5:4b (Ollama) [AKTYWNY]" in out
        assert "[2] qwen3.5:9b (Ollama)" in out
        assert "Aktywny model: qwen3.5:9b." in out
        assert settings_store.get()["ollama_model"] == "qwen3.5:9b"
    finally:
        runtime.close()


def test_session_api_key_endpoint_never_persists_or_leaks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ModelSetup, "detect_hardware", lambda _p=None: _hw(vram_gb=8.0))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    settings_store = SettingsStore(tmp_path / "settings.json")
    chat_store = ChatStore(tmp_path / "chats")
    attachment_store = AttachmentStore(tmp_path / "attachments")
    tool_handle = ToolHandle()
    service = ModelSetupService(data_dir=tmp_path)
    monkeypatch.setattr(
        service.ollama,
        "detect",
        lambda endpoint="http://127.0.0.1:11434/v1": {
            "status": "not_installed",
            "binary_path": None,
            "endpoint": endpoint,
            "installed_models": [],
        },
    )

    api_key_state: dict[str, str | None] = {"value": None}

    def _provider_factory(s: dict) -> _FakeProvider:
        return _FakeProvider(
            model=s.get("ollama_model") or "gpt-4o-mini",
            base_url=str(s.get("ollama_endpoint") or "http://127.0.0.1:11434/v1"),
            models=["gpt-4o-mini"],
            api_key=api_key_state["value"] or "ollam",
        )

    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=chat_store,
        tool_handle=tool_handle,
        provider=_provider_factory(settings_store.get()),
        stt=app_main.DisabledSTT(),
        tts=app_main.DisabledTTS(),
        agent_factory=lambda _s: _FakeAgent(),
        attachment_store=attachment_store,
        audio_enabled=False,
        config_locked=False,
        provider_factory=_provider_factory,
        setup_service=service,
        _api_key_state=api_key_state,
    )
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        st0 = client.get("/api/setup/status").json()
        assert st0["has_api_key"] is False

        resp = client.post("/api/setup/api-key", json={"api_key": "sk-test-secret-123"})
        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "has_api_key": True}
        assert isinstance(runtime.provider, _FakeProvider)
        assert runtime.provider.api_key == "sk-test-secret-123"

        st1 = client.get("/api/setup/status")
        assert st1.json()["has_api_key"] is True
        assert "sk-test-secret-123" not in st1.text
        assert "sk-test-secret-123" not in client.get("/api/settings").text
        if settings_store.path.is_file():
            assert "sk-test-secret-123" not in settings_store.path.read_text(encoding="utf-8")

        cleared = client.post("/api/setup/api-key", json={"api_key": ""})
        assert cleared.status_code == 200
        assert cleared.json() == {"ok": True, "has_api_key": False}
        assert isinstance(runtime.provider, _FakeProvider)
        assert runtime.provider.api_key == "ollam"

        runtime.config_locked = True
        locked_resp = client.post("/api/setup/api-key", json={"api_key": "sk-blocked"})
        assert locked_resp.status_code == 200
        assert locked_resp.json() == {"ok": True, "has_api_key": True}
        assert isinstance(runtime.provider, _FakeProvider)
        assert runtime.provider.api_key == "sk-blocked"
        # Zamrożony endpoint/mdoel nie zmieniają się, mimo to klucz działa
        endpoint_resp = client.post("/api/setup/api-key", json={"api_key": "sk-rotated"})
        assert endpoint_resp.status_code == 200
        assert runtime.provider.api_key == "sk-rotated"
        text = settings_store.path.read_text(encoding="utf-8") if settings_store.path.is_file() else ""
        assert "sk-blocked" not in text
        assert "sk-rotated" not in text


def test_cli_apikey_sets_and_clears_without_echo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    api_key_state: dict[str, str | None] = {"value": None}
    settings_store = SettingsStore(tmp_path / "settings.json")
    provider = _FakeProvider(
        model="gpt-4o-mini",
        base_url="https://api.example.com/v1",
        models=["gpt-4o-mini"],
    )
    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=ChatStore(tmp_path / "chats"),
        tool_handle=ToolHandle(),
        provider=provider,
        stt=app_main.DisabledSTT(),
        tts=app_main.DisabledTTS(),
        agent_factory=lambda _s: _FakeAgent(),
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=False,
        interaction_broker=InteractionBroker(),
        provider_factory=lambda s: _FakeProvider(
            model=s.get("ollama_model") or "gpt-4o-mini",
            base_url=str(s.get("ollama_endpoint") or "https://api.example.com/v1"),
            models=["gpt-4o-mini"],
            api_key=api_key_state["value"] or "ollam",
        ),
        _api_key_state=api_key_state,
    )
    monkeypatch.setattr(Cli.sys.stdin, "isatty", lambda: False)
    inputs = iter(["/apikey", "sk-cli-secret", "/apikey", "", "exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    try:
        assert Cli.run_cli(runtime) == 0
        out = capsys.readouterr().out
        assert "Zastosowano klucz API w pamięci sesji." in out
        assert "Wyczyszczono klucz API sesji." in out
        assert "sk-cli-secret" not in out
        assert api_key_state["value"] is None
    finally:
        runtime.close()


def test_setup_ping_reports_tcp_reachability(tmp_path: Path) -> None:
    import socket

    settings_store = SettingsStore(tmp_path / "settings.json")
    chat_store = ChatStore(tmp_path / "chats")
    attachment_store = AttachmentStore(tmp_path / "attachments")
    tool_handle = ToolHandle()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}/v1"
    settings_store.update({"ollama_endpoint": endpoint})

    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=chat_store,
        tool_handle=tool_handle,
        provider=_FakeProvider(base_url=endpoint, models=[]),
        stt=app_main.DisabledSTT(),
        tts=app_main.DisabledTTS(),
        agent_factory=lambda _s: _FakeAgent(),
        attachment_store=attachment_store,
        audio_enabled=False,
        config_locked=False,
    )
    app = create_app(runtime=runtime)
    try:
        with TestClient(app) as client:
            up = client.get("/api/setup/ping")
            assert up.status_code == 200
            assert up.json() == {"reachable": True}

            srv.close()
            down = client.get("/api/setup/ping")
            assert down.status_code == 200
            assert down.json() == {"reachable": False}
            assert str(port) not in down.text
    finally:
        try:
            srv.close()
        except OSError:
            pass


def test_desktop_gui_api_open_external_url(monkeypatch: pytest.MonkeyPatch) -> None:
    import webbrowser
    from core.WebGui import _DesktopGuiApi

    opened: list[tuple[str, int]] = []

    def _fake_open(url: str, new: int = 0) -> bool:
        opened.append((url, new))
        return True

    monkeypatch.setattr(webbrowser, "open", _fake_open)
    gui_api = _DesktopGuiApi()

    assert gui_api.open_external_url("https://example.com/path") == {"opened": True}
    assert gui_api.open_external_url("mailto:test@example.com") == {"opened": True}
    assert opened == [("https://example.com/path", 2), ("mailto:test@example.com", 2)]

    for unsafe in ("file:///C:/Windows/win.ini", "javascript:alert(1)", ""):
        res = gui_api.open_external_url(unsafe)
        assert res["opened"] is False
    assert len(opened) == 2


def test_cli_models_switch_from_llama_to_ollama_ignores_stale_runtime_config_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from core.RuntimeConfig import RuntimeConfig

    monkeypatch.delenv("NLP_MODEL", raising=False)
    monkeypatch.setattr(ModelSetup, "detect_hardware", lambda _p=None: _hw(vram_gb=11.9, ram_gb=64.0))
    service = ModelSetupService(data_dir=tmp_path)
    monkeypatch.setattr(
        service.ollama,
        "detect",
        lambda endpoint="http://127.0.0.1:11434/v1": {
            "status": "running",
            "binary_path": "C:/Ollama/ollama.exe",
            "endpoint": endpoint,
            "installed_models": ["qwen3.5:9b"],
        },
    )
    monkeypatch.setattr(
        service.llama,
        "status",
        lambda: {
            "running": True,
            "endpoint": "http://127.0.0.1:62857/v1",
            "active_model_id": "qwen3.5:2b",
            "binary_installed": True,
            "installed_files": [],
        },
    )

    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.update({
        "model_backend": "local",
        "ollama_endpoint": "http://127.0.0.1:62857/v1",
        "ollama_model": "qwen3.5:2b",
    })

    def _make_provider(s: dict) -> _FakeProvider:
        endpoint = str(s.get("ollama_endpoint") or "")
        available = ["qwen3.5:9b"] if "11434" in endpoint else ["qwen3.5:2b"]
        return _FakeProvider(
            model=None,
            base_url=endpoint,
            models=available,
            strict_models=True,
        )

    initial_provider = _make_provider(settings_store.get())
    initial_provider.SetModel("qwen3.5:2b")

    cfg = RuntimeConfig(endpoint="http://127.0.0.1:62857/v1", model="qwen3.5:2b")
    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=ChatStore(tmp_path / "chats"),
        tool_handle=ToolHandle(),
        provider=initial_provider,
        stt=app_main.DisabledSTT(),
        tts=app_main.DisabledTTS(),
        agent_factory=lambda _s: _FakeAgent(),
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=False,
        interaction_broker=InteractionBroker(),
        config=cfg,
        config_locked=False,
        provider_factory=_make_provider,
        setup_service=service,
    )

    monkeypatch.setattr(Cli.sys.stdin, "isatty", lambda: False)
    inputs = iter(["/models", "1", "exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    try:
        assert Cli.run_cli(runtime) == 0
        out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
        assert runtime.provider_warning is None
        assert runtime.provider.model == "qwen3.5:9b"
        assert settings_store.get()["ollama_model"] == "qwen3.5:9b"
        assert "(offline)" not in out
        assert "Aktywny model: qwen3.5:9b." in out
    finally:
        runtime.close()


def test_cli_logs_toggle_show_and_audit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from core import Logger
    from core.AuditLog import AuditLog
    from core.RuntimeConfig import RuntimeConfig

    prev_verbose = Logger.VERBOSE
    log_file = tmp_path / "logs" / "app.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text(
        "2026-12-02 20:00:00,000 INFO line 1\n"
        "2026-12-02 20:00:01,000 WARNING line 2\n"
        "2026-12-02 20:00:02,000 ERROR line 3\n",
        encoding="utf-8",
    )

    audit_file = tmp_path / "audit" / "tool_audit.jsonl"
    audit_file.parent.mkdir(parents=True, exist_ok=True)
    audit_file.write_text(
        json.dumps({"ts": "2026-12-02T20:00:00+00:00", "kind": "tool", "tool": "read_file", "success": True}) + "\n"
        + json.dumps({"ts": "2026-12-02T20:01:00+00:00", "kind": "tool", "tool": "run_python", "success": False, "code": "denied"}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(Logger, "log_file_path", lambda: log_file)
    settings_store = SettingsStore(tmp_path / "settings.json")
    cfg = RuntimeConfig(data_dir=tmp_path)
    provider = _FakeProvider(model="qwen3.5:4b", models=["qwen3.5:4b"])
    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=ChatStore(tmp_path / "chats"),
        tool_handle=ToolHandle(),
        provider=provider,
        stt=app_main.DisabledSTT(),
        tts=app_main.DisabledTTS(),
        agent_factory=lambda _s: _FakeAgent(),
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=False,
        interaction_broker=InteractionBroker(),
        audit_log=AuditLog(audit_file),
        config=cfg,
    )

    monkeypatch.setattr(Cli.sys.stdin, "isatty", lambda: False)
    inputs = iter(["/logs", "/logs show 2", "/logs audit 1", "/logs path", "/logs off", "exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))
    try:
        assert Cli.run_cli(runtime) == 0
        out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
        assert "Logi diagnostyczne na żywo:" in out
        assert "line 1" not in out
        assert "line 2" in out
        assert "line 3" in out
        assert "read_file" not in out
        assert "run_python" in out
        assert str(log_file) in out
        assert Logger.VERBOSE == 1
    finally:
        Logger.VERBOSE = prev_verbose
        runtime.close()


def test_ollama_background_install_reports_progress_via_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time

    monkeypatch.setattr(ModelSetup, "detect_hardware", lambda _p=None: _hw(vram_gb=8.0))
    settings_store = SettingsStore(tmp_path / "settings.json")
    service = ModelSetupService(data_dir=tmp_path)
    monkeypatch.setattr(
        service.ollama,
        "detect",
        lambda endpoint="http://127.0.0.1:11434/v1": {
            "status": "not_installed",
            "binary_path": None,
            "endpoint": endpoint,
            "installed_models": [],
        },
    )

    seen_progress: list[dict] = []

    def _fake_install(*, confirmed: bool = False, on_progress=None, cancel_event=None):
        assert confirmed is True
        if on_progress is not None:
            payload = {
                "stage": "ollama_install",
                "status": "Pobieranie instalatora Ollama...",
                "completed": 50,
                "total": 100,
                "percent": 50.0,
                "engine": "ollama",
            }
            seen_progress.append(payload)
            on_progress(payload)
        return {"installed": True, "binary_path": "C:/Ollama/ollama.exe", "method": "installer"}

    monkeypatch.setattr(service.ollama, "install", _fake_install)

    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=ChatStore(tmp_path / "chats"),
        tool_handle=ToolHandle(),
        provider=_FakeProvider(),
        stt=app_main.DisabledSTT(),
        tts=app_main.DisabledTTS(),
        agent_factory=lambda _s: _FakeAgent(),
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=False,
        config_locked=False,
        setup_service=service,
    )
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        bad = client.post(
            "/api/setup/engine",
            json={"engine": "ollama", "action": "install", "confirmed": False},
        )
        assert bad.status_code == 400

        ok = client.post(
            "/api/setup/engine",
            json={"engine": "ollama", "action": "install", "confirmed": True},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["ok"] is True
        assert body["background"] is True

        final_task = None
        for _ in range(40):
            st = client.get("/api/setup/status").json()
            final_task = st["active_task"]
            if not final_task["running"] and final_task["stage"] == "done":
                break
            time.sleep(0.05)

        assert seen_progress
        assert final_task is not None
        assert final_task["stage"] == "done"
        assert final_task["percent"] == 100.0
