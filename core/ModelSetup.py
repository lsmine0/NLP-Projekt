"""Zarządzanie silnikami modeli (llama-server oraz Ollama)."""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable
import zipfile

import requests

from core import Logger
from core.HardwareDetector import HardwareProfile, detect_hardware
from core.ModelCatalog import ModelSpec, get_model, recommend_packs

ProgressCallback = Callable[[dict[str, Any]], None]

LLAMA_CPP_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
OLLAMA_WINDOWS_INSTALLER_URL = "https://ollama.com/download/OllamaSetup.exe"
OLLAMA_DOWNLOAD_PAGE = "https://ollama.com/download"


class SetupCancelledError(RuntimeError):
    """Przerwano pobieranie lub instalację na żądanie użytkownika."""


def _normalize_native_url(endpoint: str | None) -> str:
    url = (endpoint or "http://127.0.0.1:11434/v1").strip()
    if "://" not in url:
        url = f"http://{url}"
    url = re.sub(r"^(\w+://)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", url)
    return url.rstrip("/").removesuffix("/v1")


def _creation_flags(detached: bool = False) -> int:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if detached:
        flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return flags


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _emit_progress(
    callback: ProgressCallback | None,
    *,
    stage: str,
    status: str,
    completed: int = 0,
    total: int = 0,
    model_id: str = "",
    engine: str = "",
) -> dict[str, Any]:
    percent = round((completed / total) * 100.0, 1) if total > 0 else 0.0
    payload = {
        "stage": stage,
        "status": status,
        "completed": int(completed),
        "total": int(total),
        "percent": min(100.0, max(0.0, percent)),
        "model_id": model_id,
        "engine": engine,
    }
    if callback is not None:
        callback(payload)
    return payload


def _stream_download(
    url: str,
    target_path: Path,
    *,
    stage: str,
    status_label: str,
    model_id: str = "",
    engine: str = "",
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    timeout: tuple[float, float] = (15.0, 60.0),
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = target_path.with_suffix(target_path.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            _emit_progress(
                on_progress,
                stage=stage,
                status=status_label,
                completed=0,
                total=total,
                model_id=model_id,
                engine=engine,
            )
            with part_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 512):
                    if cancel_event is not None and cancel_event.is_set():
                        raise SetupCancelledError("Pobieranie zostało anulowane.")
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    _emit_progress(
                        on_progress,
                        stage=stage,
                        status=status_label,
                        completed=downloaded,
                        total=total,
                        model_id=model_id,
                        engine=engine,
                    )
        os.replace(part_path, target_path)
        return target_path
    except Exception:
        try:
            if part_path.exists():
                part_path.unlink()
        except OSError:
            pass
        raise


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(archive_path) as zf:
        for member in zf.infolist():
            target = (dest_root / member.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Niebezpieczna ścieżka w archiwum ZIP: {member.filename}")
        zf.extractall(dest_root)


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with tarfile.open(archive_path) as tf:
        for member in tf.getmembers():
            target = (dest_root / member.name).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Niebezpieczna ścieżka w archiwum TAR: {member.name}")
        tf.extractall(dest_root)


class OllamaManager:
    """Wykrywanie, uruchamianie, instalacja i pobieranie modeli przez Ollamę."""

    def __init__(self) -> None:
        self._start_lock = threading.Lock()

    @staticmethod
    def find_binary() -> Path | None:
        found = shutil.which("ollama")
        if found:
            return Path(found)

        os_name = platform.system()
        candidates: list[Path] = []
        if os_name == "Windows":
            local_app = os.environ.get("LOCALAPPDATA")
            prog_files = os.environ.get("ProgramFiles")
            if local_app:
                candidates.append(Path(local_app) / "Programs" / "Ollama" / "ollama.exe")
            if prog_files:
                candidates.append(Path(prog_files) / "Ollama" / "ollama.exe")
        elif os_name == "Darwin":
            candidates.extend(
                [
                    Path("/Applications/Ollama.app/Contents/MacOS/Ollama"),
                    Path("/opt/homebrew/bin/ollama"),
                    Path("/usr/local/bin/ollama"),
                ]
            )
        else:
            candidates.extend([Path("/usr/local/bin/ollama"), Path("/usr/bin/ollama")])

        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def detect(self, endpoint: str = "http://127.0.0.1:11434/v1") -> dict[str, Any]:
        native_url = _normalize_native_url(endpoint)
        binary = self.find_binary()
        installed_models: list[str] = []
        try:
            resp = requests.get(f"{native_url}/api/tags", timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                for item in data.get("models") or []:
                    name = item.get("name") or item.get("model")
                    if isinstance(name, str) and name.strip():
                        installed_models.append(name.strip())
                return {
                    "status": "running",
                    "binary_path": str(binary) if binary else None,
                    "endpoint": f"{native_url}/v1",
                    "installed_models": installed_models,
                }
        except Exception:
            pass

        status = "installed_not_running" if binary is not None else "not_installed"
        return {
            "status": status,
            "binary_path": str(binary) if binary else None,
            "endpoint": f"{native_url}/v1",
            "installed_models": [],
        }

    def start(
        self,
        hw: HardwareProfile | None = None,
        endpoint: str = "http://127.0.0.1:11434/v1",
        wait_seconds: float = 20.0,
    ) -> dict[str, Any]:
        with self._start_lock:
            current = self.detect(endpoint)
            if current["status"] == "running":
                return current

            binary = self.find_binary()
            if binary is None:
                raise RuntimeError("Ollama nie jest zainstalowana.")

            env = os.environ.copy()
            if hw is not None and hw.backend == "vulkan":
                env.setdefault("OLLAMA_VULKAN", "1")

            kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "env": env,
            }
            app_exe = binary.parent / "ollama app.exe"
            if platform.system() == "Windows":
                if app_exe.is_file():
                    cmd = [str(app_exe)]
                    used_serve = False
                    kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                else:
                    cmd = [str(binary), "serve"]
                    used_serve = True
                    kwargs["creationflags"] = _creation_flags(detached=True)
            else:
                cmd = [str(binary), "serve"]
                used_serve = True
                kwargs["start_new_session"] = True

            proc = subprocess.Popen(cmd, **kwargs)

            deadline = time.monotonic() + wait_seconds
            while time.monotonic() < deadline:
                state = self.detect(endpoint)
                if state["status"] == "running":
                    return state
                if used_serve and proc.poll() is not None and proc.returncode != 0:
                    raise RuntimeError(f"Ollama zakończyła działanie przed startem (kod {proc.returncode}).")
                time.sleep(0.5)

            raise RuntimeError("Uruchomiono proces Ollamy, ale serwer nie odpowiedział w wyznaczonym czasie.")

    def install(
        self,
        *,
        confirmed: bool = False,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if not confirmed:
            raise ValueError("Instalacja Ollamy wymaga wyraźnego potwierdzenia użytkownika.")

        existing = self.find_binary()
        if existing is not None:
            return {"installed": True, "binary_path": str(existing), "method": "existing"}

        os_name = platform.system()
        if os_name == "Windows":
            winget = shutil.which("winget")
            if winget:
                _emit_progress(
                    on_progress,
                    stage="ollama_install",
                    status="Instalowanie Ollamy przez winget...",
                    engine="ollama",
                )
                proc = subprocess.run(
                    [
                        winget,
                        "install",
                        "-e",
                        "--id",
                        "Ollama.Ollama",
                        "--accept-package-agreements",
                        "--accept-source-agreements",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=300,
                    creationflags=_creation_flags(),
                )
                binary = self.find_binary()
                if proc.returncode == 0 and binary is not None:
                    return {"installed": True, "binary_path": str(binary), "method": "winget"}

            with tempfile.TemporaryDirectory() as tmp_dir:
                setup_exe = Path(tmp_dir) / "OllamaSetup.exe"
                _stream_download(
                    OLLAMA_WINDOWS_INSTALLER_URL,
                    setup_exe,
                    stage="ollama_install",
                    status_label="Pobieranie instalatora Ollama...",
                    engine="ollama",
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise SetupCancelledError("Pobieranie zostało anulowane.")
                _emit_progress(
                    on_progress,
                    stage="ollama_install",
                    status="Uruchamianie instalatora Ollama...",
                    completed=1,
                    total=1,
                    engine="ollama",
                )
                proc = subprocess.run(
                    [str(setup_exe), "/VERYSILENT", "/NORESTART"],
                    capture_output=True,
                    text=True,
                    timeout=300,
                    creationflags=_creation_flags(),
                )
                binary = self.find_binary()
                if proc.returncode == 0 and binary is not None:
                    return {"installed": True, "binary_path": str(binary), "method": "installer"}
                raise RuntimeError(
                    "Instalator Ollamy zakończył się niepowodzeniem. "
                    f"Zainstaluj ją ręcznie z {OLLAMA_DOWNLOAD_PAGE}."
                )

        if os_name == "Linux":
            manual_cmd = "curl -fsSL https://ollama.com/install.sh | sh"
            geteuid = getattr(os, "geteuid", None)
            is_root = callable(geteuid) and geteuid() == 0
            if is_root and shutil.which("curl") and shutil.which("sh"):
                _emit_progress(
                    on_progress,
                    stage="ollama_install",
                    status="Uruchamianie skryptu instalacyjnego Ollama...",
                    engine="ollama",
                )
                proc = subprocess.run(
                    ["sh", "-c", manual_cmd],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                binary = self.find_binary()
                if proc.returncode == 0 and binary is not None:
                    return {"installed": True, "binary_path": str(binary), "method": "script"}
            return {
                "installed": False,
                "manual_required": True,
                "manual_command": manual_cmd,
                "download_url": OLLAMA_DOWNLOAD_PAGE,
                "message": f"Na Linuxie uruchom w terminalu (wymaga sudo): {manual_cmd}",
            }

        return {
            "installed": False,
            "manual_required": True,
            "manual_command": "brew install --cask ollama" if os_name == "Darwin" else "",
            "download_url": OLLAMA_DOWNLOAD_PAGE,
            "message": f"Pobierz i zainstaluj Ollamę ze strony: {OLLAMA_DOWNLOAD_PAGE}",
        }

    def pull_model(
        self,
        model_tag: str,
        *,
        endpoint: str = "http://127.0.0.1:11434/v1",
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        native_url = _normalize_native_url(endpoint)
        with requests.post(
            f"{native_url}/api/pull",
            json={"name": model_tag, "stream": True},
            stream=True,
            timeout=(15.0, 120.0),
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if cancel_event is not None and cancel_event.is_set():
                    raise SetupCancelledError("Pobieranie modelu zostało anulowane.")
                if not raw_line:
                    continue
                try:
                    event = json.loads(raw_line)
                except ValueError:
                    continue
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                status = str(event.get("status") or "Pobieranie modelu...")
                completed = int(event.get("completed") or 0)
                total = int(event.get("total") or 0)
                _emit_progress(
                    on_progress,
                    stage="model_pull",
                    status=status,
                    completed=completed,
                    total=total,
                    model_id=model_tag,
                    engine="ollama",
                )
                if status == "success":
                    return


class LlamaServerManager:
    """Serwer llama-server (llama.cpp: Vulkan/CPU/Metal) i pobieranie modeli GGUF."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.runtime_dir = self.data_dir / "runtime" / "llama"
        self.models_dir = self.data_dir / "models"
        self._process: subprocess.Popen[str] | None = None
        self._endpoint: str | None = None
        self._active_model_id: str | None = None
        self._active_model_path: Path | None = None
        self._lock = threading.Lock()

    def find_binary(self) -> Path | None:
        exe_name = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
        if self.runtime_dir.is_dir():
            direct = self.runtime_dir / exe_name
            if direct.is_file():
                return direct
            for match in self.runtime_dir.rglob(exe_name):
                if match.is_file():
                    return match
        found = shutil.which("llama-server")
        return Path(found) if found else None

    @staticmethod
    def select_release_asset(assets: list[dict[str, Any]], hw: HardwareProfile) -> dict[str, Any] | None:
        os_name = hw.os_name
        arch = hw.arch.lower()
        prefer_vulkan = hw.gpu_active and hw.backend in ("vulkan", "cuda")

        patterns: list[str] = []
        if os_name == "Windows":
            if "arm" in arch or "aarch64" in arch:
                patterns = ["win-arm64", "win-cpu-arm64"]
            elif prefer_vulkan:
                patterns = ["win-vulkan-x64", "win-cpu-x64", "win-avx2-x64"]
            else:
                patterns = ["win-cpu-x64", "win-avx2-x64"]
        elif os_name == "Linux":
            if "arm" in arch or "aarch64" in arch:
                patterns = ["ubuntu-arm64", "linux-arm64"]
            elif prefer_vulkan:
                patterns = ["ubuntu-vulkan-x64", "ubuntu-x64", "linux-x64"]
            else:
                patterns = ["ubuntu-x64", "linux-x64"]
        elif os_name == "Darwin":
            patterns = ["macos-arm64"] if ("arm" in arch or "aarch64" in arch) else ["macos-x64"]

        valid_assets = [
            a for a in assets
            if isinstance(a, dict)
            and isinstance(a.get("name"), str)
            and isinstance(a.get("browser_download_url"), str)
            and not a["name"].lower().startswith("cudart-")
            and a["name"].endswith((".zip", ".tar.gz", ".tgz"))
        ]
        for pattern in patterns:
            for asset in valid_assets:
                if pattern in asset["name"].lower():
                    return asset
        return None

    def ensure_binary(
        self,
        hw: HardwareProfile,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        existing = self.find_binary()
        if existing is not None:
            return existing

        _emit_progress(
            on_progress,
            stage="runtime_fetch",
            status="Sprawdzanie najnowszego wydania llama-server...",
            engine="local",
        )
        resp = requests.get(
            LLAMA_CPP_RELEASES_API,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "NLP-Projekt"},
            timeout=15.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        releases = payload if isinstance(payload, list) else [payload]
        asset = None
        for release in releases:
            if not isinstance(release, dict) or release.get("draft"):
                continue
            asset = self.select_release_asset(release.get("assets") or [], hw)
            if asset is not None:
                break
        if asset is None:
            raise RuntimeError(
                f"Nie znaleziono gotowej paczki llama-server dla {hw.os_name} ({hw.arch})."
            )

        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        archive_path = self.runtime_dir / str(asset["name"])
        try:
            _stream_download(
                str(asset["browser_download_url"]),
                archive_path,
                stage="runtime_download",
                status_label=f"Pobieranie silnika llama-server ({asset['name']})...",
                engine="local",
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            _emit_progress(
                on_progress,
                stage="runtime_extract",
                status="Rozpakowywanie llama-server...",
                completed=1,
                total=1,
                engine="local",
            )
            if archive_path.name.endswith(".zip"):
                _safe_extract_zip(archive_path, self.runtime_dir)
            else:
                _safe_extract_tar(archive_path, self.runtime_dir)
        finally:
            try:
                if archive_path.exists():
                    archive_path.unlink()
            except OSError:
                pass

        binary = self.find_binary()
        if binary is None:
            raise RuntimeError("Pobrano archiwum llama-server, ale nie znaleziono pliku wykonywalnego.")
        if platform.system() != "Windows":
            try:
                binary.chmod(binary.stat().st_mode | 0o755)
            except OSError:
                pass
        return binary

    def download_model(
        self,
        spec: ModelSpec,
        *,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        target = self.models_dir / spec.gguf_filename
        if target.is_file() and target.stat().st_size > 0:
            _emit_progress(
                on_progress,
                stage="model_download",
                status="Model jest już pobrany lokalnie.",
                completed=1,
                total=1,
                model_id=spec.id,
                engine="local",
            )
            return target

        usage = shutil.disk_usage(self.models_dir)
        free_gb = usage.free / (1024 ** 3)
        if free_gb < spec.disk_gb + 1.0:
            raise RuntimeError(
                f"Za mało miejsca na dysku ({free_gb:.1f} GB wolnego, wymagane ok. {spec.disk_gb + 1.0:.1f} GB)."
            )

        return _stream_download(
            spec.gguf_url,
            target,
            stage="model_download",
            status_label=f"Pobieranie modelu {spec.name}...",
            model_id=spec.id,
            engine="local",
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    def list_installed_files(self) -> list[str]:
        if not self.models_dir.is_dir():
            return []
        return sorted(p.name for p in self.models_dir.glob("*.gguf") if p.is_file() and p.stat().st_size > 0)

    def is_running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def start(
        self,
        model_path: Path,
        model_id: str,
        hw: HardwareProfile | None = None,
        *,
        port: int | None = None,
        ctx_size: int = 8192,
        wait_seconds: float = 45.0,
    ) -> str:
        binary = self.find_binary()
        if binary is None:
            raise RuntimeError("Brak pliku wykonywalnego llama-server.")
        model_file = Path(model_path)
        if not model_file.is_file():
            raise RuntimeError(f"Brak pliku modelu GGUF: {model_file}")

        self.stop()
        chosen_port = port or _free_local_port()
        gpu_layers = "99" if (hw is not None and hw.gpu_active) else "0"
        cmd = [
            str(binary),
            "--model",
            str(model_file),
            "--host",
            "127.0.0.1",
            "--port",
            str(chosen_port),
            "--jinja",
            "--ctx-size",
            str(ctx_size),
            "--alias",
            model_id,
            "--n-gpu-layers",
            gpu_layers,
        ]
        stderr_tail: deque[str] = deque(maxlen=25)
        proc = subprocess.Popen(
            cmd,
            cwd=str(binary.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            creationflags=_creation_flags(),
        )

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            try:
                for line in proc.stderr:
                    stderr_tail.append(line.rstrip())
            except Exception:
                pass

        threading.Thread(target=_drain_stderr, name="llama-stderr", daemon=True).start()

        with self._lock:
            self._process = proc
            self._endpoint = f"http://127.0.0.1:{chosen_port}/v1"
            self._active_model_id = model_id
            self._active_model_path = model_file

        health_url = f"http://127.0.0.1:{chosen_port}/health"
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            code = proc.poll()
            if code is not None:
                self.stop()
                tail = "\n".join(stderr_tail)
                raise RuntimeError(
                    f"llama-server zakończył działanie przed startem (kod {code})."
                    + (f"\n{tail}" if tail else "")
                )
            try:
                resp = requests.get(health_url, timeout=1.5)
                if resp.status_code == 200:
                    Logger.printInfo(f"Uruchomiono lokalny llama-server ({model_id}) na porcie {chosen_port}.")
                    return f"http://127.0.0.1:{chosen_port}/v1"
            except Exception:
                pass
            time.sleep(0.4)

        self.stop()
        raise RuntimeError("llama-server nie uruchomił się w wyznaczonym czasie.")

    def stop(self) -> None:
        with self._lock:
            proc = self._process
            self._process = None
            self._endpoint = None
            self._active_model_id = None
            self._active_model_path = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
        except Exception:
            pass

    def close(self) -> None:
        self.stop()

    def status(self) -> dict[str, Any]:
        binary = self.find_binary()
        with self._lock:
            running = self._process is not None and self._process.poll() is None
            endpoint = self._endpoint if running else None
            active_model = self._active_model_id if running else None
            active_path = str(self._active_model_path) if (running and self._active_model_path) else None
        return {
            "binary_installed": binary is not None,
            "binary_path": str(binary) if binary else None,
            "running": running,
            "endpoint": endpoint,
            "active_model_id": active_model,
            "active_model_path": active_path,
            "installed_files": self.list_installed_files(),
        }


class ModelSetupService:
    """Wspólna warstwa konfiguracji sprzętu, silników i modeli dla GUI, WebGui i CLI."""

    def __init__(
        self,
        data_dir: Path,
        *,
        ollama: OllamaManager | None = None,
        llama: LlamaServerManager | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.ollama = ollama or OllamaManager()
        self.llama = llama or LlamaServerManager(self.data_dir)
        self._lock = threading.Lock()
        self._cancel_event: threading.Event | None = None
        self._task: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "status": "",
            "completed": 0,
            "total": 0,
            "percent": 0.0,
            "model_id": "",
            "engine": "",
            "error": None,
        }

    def close(self) -> None:
        self.cancel_install()
        self.llama.close()

    def cancel_install(self) -> bool:
        with self._lock:
            if self._cancel_event is not None and self._task.get("running"):
                self._cancel_event.set()
                return True
        return False

    def task_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._task)

    def _update_task(self, **fields: Any) -> None:
        with self._lock:
            self._task.update(fields)

    def get_status(self, settings: dict[str, Any], *, locked: bool = False) -> dict[str, Any]:
        hw = detect_hardware(self.data_dir)
        configured_endpoint = str(settings.get("ollama_endpoint") or "http://127.0.0.1:11434/v1")
        llama_status = self.llama.status()

        # Jeśli aktualny endpoint należy do lokalnego llama-servera, sprawdzamy Ollamę na domyślnym porcie.
        ollama_probe_endpoint = (
            "http://127.0.0.1:11434/v1"
            if llama_status["running"] and configured_endpoint == llama_status["endpoint"]
            else configured_endpoint
        )
        ollama_status = self.ollama.detect(ollama_probe_endpoint)
        catalog = recommend_packs(
            hw,
            installed_ollama=ollama_status["installed_models"],
            installed_local_files=llama_status["installed_files"],
        )

        pref_backend = str(settings.get("model_backend") or "auto").strip().lower()
        if pref_backend in ("local", "ollama"):
            recommended_engine = pref_backend
        elif ollama_status["status"] in ("running", "installed_not_running"):
            recommended_engine = "ollama"
        else:
            # Brak Ollamy: domyślnie llama-server (#87).
            recommended_engine = "local"

        has_ready_ollama = ollama_status["status"] == "running" and bool(ollama_status["installed_models"])
        has_ready_local = bool(llama_status["running"])
        needs_setup = (not locked) and (not has_ready_ollama) and (not has_ready_local)

        return {
            "locked": locked,
            "platform_label": hw.platform_label(),
            "hardware": hw.to_dict(),
            "ollama": ollama_status,
            "llama": llama_status,
            "recommended_engine": recommended_engine,
            "preferred_backend": pref_backend,
            "current_model": settings.get("ollama_model") or "",
            "current_endpoint": configured_endpoint,
            "needs_setup": needs_setup,
            "active_task": self.task_snapshot(),
            **catalog,
        }

    def handle_engine_action(
        self,
        engine: str,
        action: str,
        *,
        confirmed: bool = False,
        settings_store: Any = None,
        endpoint: str = "http://127.0.0.1:11434/v1",
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        engine_norm = (engine or "").strip().lower()
        action_norm = (action or "select").strip().lower()
        if engine_norm not in ("local", "ollama"):
            raise ValueError("Nieobsługiwany silnik modeli (dozwolone: local, ollama).")

        hw = detect_hardware(self.data_dir)
        if engine_norm == "local":
            if action_norm == "select" and settings_store is not None:
                settings_store.update({"model_backend": "local"})
            return {"ok": True, "engine": "local", "llama": self.llama.status()}

        if action_norm == "start":
            state = self.ollama.start(hw=hw, endpoint=endpoint)
            if settings_store is not None:
                settings_store.update({"model_backend": "ollama", "ollama_endpoint": state["endpoint"]})
            return {"ok": True, "engine": "ollama", "ollama": state}

        if action_norm == "install":
            result = self.ollama.install(confirmed=confirmed, on_progress=on_progress)
            return {"ok": bool(result.get("installed")), "engine": "ollama", **result}

        if action_norm == "select":
            if settings_store is not None:
                settings_store.update({"model_backend": "ollama"})
            return {"ok": True, "engine": "ollama", "ollama": self.ollama.detect(endpoint)}

        raise ValueError(f"Nieznana akcja silnika: {action_norm}")

    def install_and_activate(
        self,
        engine: str,
        model_id: str,
        settings_store: Any,
        *,
        on_progress: ProgressCallback | None = None,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
        confirmed: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if not confirmed:
            raise ValueError("Instalacja modelu wymaga potwierdzenia użytkownika.")
        engine_norm = (engine or "").strip().lower()
        if engine_norm not in ("local", "ollama"):
            raise ValueError("Nieobsługiwany silnik modeli (dozwolone: local, ollama).")

        spec = get_model(model_id)
        if spec is None:
            raise ValueError(f"Nieznany model w katalogu: {model_id}")

        hw = detect_hardware(self.data_dir)
        settings = settings_store.get()

        def _report(payload: dict[str, Any]) -> None:
            self._update_task(**payload, running=True, error=None)
            if on_progress is not None:
                on_progress(payload)

        if engine_norm == "local":
            self.llama.ensure_binary(hw, on_progress=_report, cancel_event=cancel_event)
            model_path = self.llama.download_model(spec, on_progress=_report, cancel_event=cancel_event)
            _emit_progress(
                _report,
                stage="server_start",
                status=f"Uruchamianie lokalnego serwera ({spec.name})...",
                completed=1,
                total=1,
                model_id=spec.id,
                engine="local",
            )
            endpoint = self.llama.start(model_path, spec.id, hw=hw)
            updated = settings_store.update(
                {
                    "model_backend": "local",
                    "ollama_endpoint": endpoint,
                    "ollama_model": spec.id,
                    "local_model_id": spec.id,
                    "local_model_path": str(model_path),
                }
            )
        else:
            ollama_endpoint = str(settings.get("ollama_endpoint") or "http://127.0.0.1:11434/v1")
            if self.llama.is_running() and ollama_endpoint == self.llama.status().get("endpoint"):
                ollama_endpoint = "http://127.0.0.1:11434/v1"
            ollama_state = self.ollama.detect(ollama_endpoint)
            if ollama_state["status"] == "not_installed":
                raise RuntimeError("Ollama nie jest zainstalowana. Najpierw ją zainstaluj albo wybierz llama-server.")
            if ollama_state["status"] == "installed_not_running":
                _emit_progress(
                    _report,
                    stage="ollama_start",
                    status="Uruchamianie serwera Ollama...",
                    model_id=spec.ollama_tag,
                    engine="ollama",
                )
                ollama_state = self.ollama.start(hw=hw, endpoint=ollama_endpoint)

            if spec.ollama_tag not in ollama_state["installed_models"]:
                self.ollama.pull_model(
                    spec.ollama_tag,
                    endpoint=ollama_state["endpoint"],
                    on_progress=_report,
                    cancel_event=cancel_event,
                )
            self.llama.stop()
            updated = settings_store.update(
                {
                    "model_backend": "ollama",
                    "ollama_endpoint": ollama_state["endpoint"],
                    "ollama_model": spec.ollama_tag,
                }
            )

        if on_complete is not None:
            on_complete(updated)

        result = {
            "ok": True,
            "engine": engine_norm,
            "model_id": spec.id,
            "ollama_model": updated.get("ollama_model", ""),
            "ollama_endpoint": updated.get("ollama_endpoint", ""),
        }
        self._update_task(
            running=False,
            stage="done",
            status=f"Gotowe: aktywny model {updated.get('ollama_model')}",
            completed=1,
            total=1,
            percent=100.0,
            model_id=spec.id,
            engine=engine_norm,
            error=None,
        )
        return result

    def start_background_install(
        self,
        engine: str,
        model_id: str,
        settings_store: Any,
        *,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        if not confirmed:
            raise ValueError("Instalacja modelu wymaga potwierdzenia użytkownika.")
        if engine not in ("local", "ollama"):
            raise ValueError("Nieobsługiwany silnik modeli (dozwolone: local, ollama).")
        if get_model(model_id) is None:
            raise ValueError(f"Nieznany model w katalogu: {model_id}")

        with self._lock:
            if self._task.get("running"):
                raise RuntimeError("Trwa już inna instalacja modelu.")
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._task = {
                "running": True,
                "stage": "starting",
                "status": "Przygotowanie instalacji...",
                "completed": 0,
                "total": 0,
                "percent": 0.0,
                "model_id": model_id,
                "engine": engine,
                "error": None,
            }

        def _worker() -> None:
            try:
                self.install_and_activate(
                    engine,
                    model_id,
                    settings_store,
                    on_complete=on_complete,
                    confirmed=True,
                    cancel_event=cancel_event,
                )
            except SetupCancelledError as exc:
                self._update_task(
                    running=False,
                    stage="cancelled",
                    status=str(exc),
                    error=str(exc),
                )
            except Exception as exc:
                Logger.printWarning(f"Instalacja modelu nieudana: {exc}")
                self._update_task(
                    running=False,
                    stage="error",
                    status="Błąd instalacji",
                    error=str(exc),
                )

        threading.Thread(target=_worker, name="model-setup-install", daemon=True).start()
        return self.task_snapshot()

    def start_background_ollama_install(self, *, confirmed: bool = False) -> dict[str, Any]:
        if not confirmed:
            raise ValueError("Instalacja Ollamy wymaga wyraźnego potwierdzenia użytkownika.")
        with self._lock:
            if self._task.get("running"):
                raise RuntimeError("Trwa już inna instalacja.")
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._task = {
                "running": True,
                "stage": "ollama_install",
                "status": "Przygotowanie instalacji Ollamy...",
                "completed": 0,
                "total": 0,
                "percent": 0.0,
                "model_id": "",
                "engine": "ollama",
                "error": None,
            }

        def _report(payload: dict[str, Any]) -> None:
            self._update_task(**payload, running=True, error=None)

        def _worker() -> None:
            try:
                res = self.ollama.install(
                    confirmed=True,
                    on_progress=_report,
                    cancel_event=cancel_event,
                )
                if res.get("manual_required"):
                    self._update_task(
                        running=False,
                        stage="manual",
                        status=res.get("message") or res.get("manual_command") or "Wymagana instalacja ręczna.",
                        error=None,
                    )
                else:
                    self._update_task(
                        running=False,
                        stage="done",
                        status="Zainstalowano Ollamę.",
                        completed=1,
                        total=1,
                        percent=100.0,
                        error=None,
                    )
            except SetupCancelledError as exc:
                self._update_task(
                    running=False,
                    stage="cancelled",
                    status=str(exc),
                    error=str(exc),
                )
            except Exception as exc:
                Logger.printWarning(f"Instalacja Ollamy nieudana: {exc}")
                self._update_task(
                    running=False,
                    stage="error",
                    status="Błąd instalacji Ollamy",
                    error=str(exc),
                )

        threading.Thread(target=_worker, name="ollama-setup-install", daemon=True).start()
        return self.task_snapshot()

    def try_auto_start_saved_local(self, settings: dict[str, Any]) -> str | None:
        if str(settings.get("model_backend") or "").strip().lower() != "local":
            return None
        raw_path = str(settings.get("local_model_path") or "").strip()
        model_id = str(settings.get("local_model_id") or settings.get("ollama_model") or "").strip()
        if not raw_path or not model_id:
            return None
        model_path = Path(raw_path)
        if not model_path.is_file() or self.llama.find_binary() is None:
            return None
        try:
            hw = detect_hardware(self.data_dir)
            return self.llama.start(model_path, model_id, hw=hw)
        except Exception as exc:
            Logger.printWarning(f"Nie udało się uruchomić zapisanego lokalnego modelu: {exc}")
            return None
