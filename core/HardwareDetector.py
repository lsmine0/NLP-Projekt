"""Lekka detekcja sprzętu (Windows / Linux / macOS) bez ciężkich zależności."""
from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any

_WMI_4GB_CAP_BYTES = 4_100_000_000


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    os_version: str
    arch: str
    cpu_name: str
    cpu_cores: int
    cpu_threads: int
    ram_gb: float
    free_disk_gb: float
    gpu_name: str | None
    vram_gb: float | None
    gpu_active: bool
    backend: str  # "cuda" | "vulkan" | "metal" | "cpu"
    vulkan_available: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def platform_label(self) -> str:
        arch = self.arch or "unknown"
        backend_label = {
            "cuda": "CUDA",
            "vulkan": "Vulkan",
            "metal": "Metal",
            "cpu": "CPU",
        }.get(self.backend, self.backend.upper())
        return f"{self.os_name} {arch} + {backend_label}"


def _run_cmd(args: list[str], timeout: float = 2.0) -> str | None:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _detect_ram_gb(os_name: str) -> float:
    if os_name == "Windows":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        try:
            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
        except Exception:
            pass
    elif os_name == "Linux":
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            match = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
            if match:
                kb = int(match.group(1))
                return round(kb / (1024 ** 2), 1)
        except OSError:
            pass
    elif os_name == "Darwin":
        out = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if out and out.strip().isdigit():
            return round(int(out.strip()) / (1024 ** 3), 1)
    return 8.0


def _detect_free_disk_gb(disk_path: Path | None) -> float:
    target = disk_path or Path.cwd()
    while not target.exists() and target.parent != target:
        target = target.parent
    try:
        usage = shutil.disk_usage(target)
        return round(usage.free / (1024 ** 3), 1)
    except OSError:
        return 0.0


def _detect_cpu_name(os_name: str) -> str:
    if os_name == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
            if match:
                return match.group(1).strip()
        except OSError:
            pass
    elif os_name == "Darwin":
        out = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out and out.strip():
            return out.strip()
    elif os_name == "Windows":
        try:
            import winreg  # type: ignore[import-not-found]
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "CPU"


def _detect_cpu_cores(threads: int) -> int:
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            match = re.search(r"^cpu cores\s*:\s*(\d+)", text, re.MULTILINE)
            if match:
                cores = int(match.group(1))
                if cores > 0:
                    return cores
    except OSError:
        pass
    return max(1, threads // 2) if threads > 1 else 1


def _detect_nvidia_gpu() -> tuple[str, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    out = _run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    )
    if not out:
        return None
    best: tuple[str, float] | None = None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            vram_mb = float(parts[1])
        except ValueError:
            continue
        vram_gb = round(vram_mb / 1024.0, 1)
        if best is None or vram_gb > best[1]:
            best = (name, vram_gb)
    return best


def _parse_vulkan_summary(output: str) -> tuple[bool, str | None]:
    current_name: str | None = None
    current_type: str | None = None
    discrete: list[str] = []
    integrated: list[str] = []

    def _flush() -> None:
        if not current_name:
            return
        low_name = current_name.lower()
        low_type = (current_type or "").lower()
        if "cpu" in low_type or "llvmpipe" in low_name or "lavapipe" in low_name:
            return
        if "discrete" in low_type:
            discrete.append(current_name)
        else:
            integrated.append(current_name)

    for raw in output.splitlines():
        line = raw.strip()
        if line.startswith("GPU") and ":" in line:
            _flush()
            current_name = None
            current_type = None
            continue
        name_match = re.match(r"deviceName\s*=\s*(.+)$", line)
        if name_match:
            current_name = name_match.group(1).strip()
            continue
        type_match = re.match(r"deviceType\s*=\s*(.+)$", line)
        if type_match:
            current_type = type_match.group(1).strip()
    _flush()

    if discrete:
        return True, discrete[0]
    if integrated:
        return True, integrated[0]
    return False, None


def _detect_vulkan_gpu() -> tuple[bool, str | None]:
    if not shutil.which("vulkaninfo"):
        return False, None
    out = _run_cmd(["vulkaninfo", "--summary"], timeout=3.0)
    if not out:
        return False, None
    return _parse_vulkan_summary(out)


def _detect_linux_drm_vram() -> float | None:
    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return None
    best_gb: float | None = None
    for vram_file in drm_root.glob("card*/device/mem_info_vram_total"):
        try:
            raw = vram_file.read_text(encoding="utf-8").strip()
            vram_bytes = int(raw)
        except (OSError, ValueError):
            continue
        if vram_bytes <= 0:
            continue
        gb = round(vram_bytes / (1024 ** 3), 1)
        if best_gb is None or gb > best_gb:
            best_gb = gb
    return best_gb


def _detect_linux_lspci_gpu() -> str | None:
    if not shutil.which("lspci"):
        return None
    out = _run_cmd(["lspci"])
    if not out:
        return None
    for line in out.splitlines():
        if re.search(r"\b(VGA compatible controller|3D controller|Display controller)\b", line, re.I):
            parts = line.split(":", 2)
            if len(parts) >= 3:
                return parts[2].strip()
    return None


def _is_virtual_adapter(name: str) -> bool:
    low = name.lower()
    return any(
        token in low
        for token in (
            "microsoft basic",
            "microsoft remote",
            "virtual",
            "parsec",
            "citrix",
            "vnc",
        )
    )


def _detect_windows_wmi_gpu() -> tuple[str | None, float | None]:
    out = _run_cmd(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json",
        ],
        timeout=3.0,
    )
    if not out:
        return None, None
    try:
        parsed = json.loads(out)
    except ValueError:
        return None, None
    items = parsed if isinstance(parsed, list) else [parsed]
    candidates: list[tuple[int, str, float | None]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        if not name or _is_virtual_adapter(name):
            continue
        raw_ram = item.get("AdapterRAM")
        vram_gb: float | None = None
        if isinstance(raw_ram, (int, float)) and raw_ram > 0:
            # Win32_VideoController.AdapterRAM jest 32-bitowy (max ~4 GiB = 4293918720).
            if raw_ram < _WMI_4GB_CAP_BYTES:
                vram_gb = round(float(raw_ram) / (1024 ** 3), 1)
        low = name.lower()
        priority = 2 if any(k in low for k in ("nvidia", "radeon", "rx ", "geforce", "arc")) else 1
        candidates.append((priority, name, vram_gb))
    if not candidates:
        return None, None
    candidates.sort(key=lambda c: (c[0], c[2] or 0.0), reverse=True)
    _, best_name, best_vram = candidates[0]
    return best_name, best_vram


def detect_hardware(disk_path: Path | None = None) -> HardwareProfile:
    os_name = platform.system() or "Unknown"
    os_version = platform.platform()
    arch = platform.machine() or "unknown"
    cpu_threads = os.cpu_count() or 1
    cpu_cores = _detect_cpu_cores(cpu_threads)
    cpu_name = _detect_cpu_name(os_name)
    ram_gb = _detect_ram_gb(os_name)
    free_disk_gb = _detect_free_disk_gb(disk_path)

    gpu_name: str | None = None
    vram_gb: float | None = None
    gpu_active = False
    backend = "cpu"
    vulkan_available = False

    nvidia = _detect_nvidia_gpu()
    if nvidia is not None:
        gpu_name, vram_gb = nvidia
        gpu_active = True
        backend = "cuda"

    vk_ok, vk_name = _detect_vulkan_gpu()
    if vk_ok:
        vulkan_available = True
        if not gpu_active:
            gpu_active = True
            backend = "vulkan"
            gpu_name = vk_name

    if os_name == "Linux" and vram_gb is None:
        drm_vram = _detect_linux_drm_vram()
        if drm_vram is not None:
            vram_gb = drm_vram
            if not gpu_active:
                gpu_active = True
                backend = "vulkan"
        if gpu_name is None:
            lspci_gpu = _detect_linux_lspci_gpu()
            if lspci_gpu:
                gpu_name = lspci_gpu
                if not gpu_active and any(
                    k in lspci_gpu.lower() for k in ("amd", "radeon", "nvidia", "intel", "arc")
                ):
                    gpu_active = True
                    backend = "vulkan"

    if os_name == "Darwin" and arch.lower() in ("arm64", "aarch64"):
        backend = "metal"
        gpu_active = True
        gpu_name = gpu_name or "Apple Silicon"

    if os_name == "Windows" and gpu_name is None:
        wmi_name, wmi_vram = _detect_windows_wmi_gpu()
        if wmi_name is not None:
            gpu_name = wmi_name
            if vram_gb is None:
                vram_gb = wmi_vram
            if not gpu_active and any(
                k in wmi_name.lower() for k in ("nvidia", "amd", "radeon", "intel", "arc")
            ):
                gpu_active = True
                backend = "vulkan"

    return HardwareProfile(
        os_name=os_name,
        os_version=os_version,
        arch=arch,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        cpu_threads=cpu_threads,
        ram_gb=ram_gb,
        free_disk_gb=free_disk_gb,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        gpu_active=gpu_active,
        backend=backend,
        vulkan_available=vulkan_available,
    )
