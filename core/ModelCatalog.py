"""Katalog paczek i modeli (wspierających tool calling) dopasowany do sprzętu."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

from core.HardwareDetector import HardwareProfile


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str
    pack_id: str
    is_pack_primary: bool
    is_default: bool
    ollama_tag: str
    hf_repo: str
    gguf_filename: str
    disk_gb: float
    min_memory_gb: float
    supports_vision: bool
    supports_tools: bool
    description: str

    @property
    def gguf_url(self) -> str:
        return f"https://huggingface.co/{self.hf_repo}/resolve/main/{self.gguf_filename}"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "gguf_url": self.gguf_url}


@dataclass(frozen=True)
class PackSpec:
    id: str
    label: str
    summary: str


PACKS: tuple[PackSpec, ...] = (
    PackSpec("fast", "Szybko", "Najlżejsze modele dla CPU i kart 4–6 GB VRAM."),
    PackSpec("balanced", "Zrównoważony", "Domyślny wybór na karty 8 GB VRAM lub 12–16 GB RAM."),
    PackSpec("quality", "Jakość", "Lepsze rozumowanie i narzędzia dla 10–16 GB VRAM."),
    PackSpec("max", "Maksimum", "Modele 27B–31B dla kart 24–32 GB VRAM."),
)

# (id, name, family, pack_id, primary, default, hf_repo, gguf_file, disk_gb, min_mem_gb, vision, desc)
_MODEL_ROWS: tuple[tuple[str, str, str, str, bool, bool, str, str, float, float, bool, str], ...] = (
    ("qwen3.5:2b", "Qwen 3.5 2B", "Qwen 3.5", "fast", True, False,
     "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf", 1.9, 4.0, True,
     "Lekki model startowy: szybka odpowiedź na CPU i słabszych GPU."),
    ("gemma4:e2b", "Gemma 4 E2B", "Gemma 4", "fast", False, False,
     "unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q4_K_M.gguf", 3.1, 5.5, True,
     "Kompaktowa Gemma 4 z obsługą tekstu, obrazu i narzędzi."),
    ("qwen3.5:4b", "Qwen 3.5 4B", "Qwen 3.5", "balanced", True, True,
     "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", 2.8, 6.0, True,
     "Domyślny model startowy: pewny tool calling, vision i zapas na kontekst przy 8 GB VRAM."),
    ("gemma4:e4b", "Gemma 4 E4B", "Gemma 4", "balanced", False, False,
     "unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", 5.0, 8.0, True,
     "Alternatywa Gemma 4 dla kart 8 GB VRAM z obsługą obrazów."),
    ("qwen3.5:9b", "Qwen 3.5 9B", "Qwen 3.5", "quality", True, False,
     "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", 5.7, 10.0, True,
     "Optymalny model dla kart 12–16 GB VRAM (np. RTX 5070 / 4070 Ti)."),
    ("qwen3:14b", "Qwen 3 14B", "Qwen 3", "quality", False, False,
     "unsloth/Qwen3-14B-GGUF", "Qwen3-14B-Q4_K_M.gguf", 9.0, 12.0, False,
     "Gęsty model 14B z mocnym tool callingiem dla kart 12-16 GB VRAM."),
    ("qwen3.5:27b", "Qwen 3.5 27B", "Qwen 3.5", "max", True, False,
     "unsloth/Qwen3.5-27B-GGUF", "Qwen3.5-27B-Q4_K_M.gguf", 17.0, 22.0, True,
     "Wysoka precyzja z dużym zapasem na kontekst przy 24–32 GB VRAM."),
    ("gemma4:31b", "Gemma 4 31B", "Gemma 4", "max", False, False,
     "unsloth/gemma-4-31B-it-GGUF", "gemma-4-31B-it-Q4_K_M.gguf", 19.5, 26.0, True,
     "Największy model z rodziny Gemma 4 na karty 32 GB VRAM."),
)

MODELS: tuple[ModelSpec, ...] = tuple(
    ModelSpec(
        id=r[0], name=r[1], family=r[2], pack_id=r[3], is_pack_primary=r[4], is_default=r[5],
        ollama_tag=r[0], hf_repo=r[6], gguf_filename=r[7], disk_gb=r[8], min_memory_gb=r[9],
        supports_vision=r[10], supports_tools=True, description=r[11],
    )
    for r in _MODEL_ROWS
)

_MODELS_BY_ID: dict[str, ModelSpec] = {m.id: m for m in MODELS}
_DISK_BUFFER_GB = 2.0


def get_model(model_id: str) -> ModelSpec | None:
    return _MODELS_BY_ID.get((model_id or "").strip())


def get_default_model() -> ModelSpec:
    return next((m for m in MODELS if m.is_default), MODELS[0])


def effective_memory_gb(hw: HardwareProfile) -> tuple[float, str]:
    if hw.backend in ("cuda", "vulkan") and hw.vram_gb is not None:
        return round(float(hw.vram_gb), 1), "VRAM"
    return round(float(hw.ram_gb) * 0.65, 1), "RAM"


def recommend_packs(
    hw: HardwareProfile,
    *,
    installed_ollama: Iterable[str] = (),
    installed_local_files: Iterable[str] = (),
) -> dict[str, Any]:
    usable_gb, memory_source = effective_memory_gb(hw)
    ollama_set = {str(x).strip() for x in installed_ollama if str(x).strip()}
    local_set = {str(x).strip() for x in installed_local_files if str(x).strip()}

    by_pack: dict[str, list[dict[str, Any]]] = {p.id: [] for p in PACKS}
    for m in MODELS:
        in_ollama = m.ollama_tag in ollama_set or (":" not in m.ollama_tag and f"{m.ollama_tag}:latest" in ollama_set)
        in_local = m.gguf_filename in local_set
        fits_mem = (usable_gb + 0.5) >= m.min_memory_gb
        fits_disk = in_ollama or in_local or hw.free_disk_gb >= m.disk_gb + _DISK_BUFFER_GB
        status = "too_heavy" if not fits_mem else ("insufficient_disk" if not fits_disk else "compatible")
        by_pack[m.pack_id].append({
            **m.to_dict(),
            "fits_memory": fits_mem,
            "fits_disk": fits_disk,
            "installed_ollama": in_ollama,
            "installed_local": in_local,
            "installed": in_ollama or in_local,
            "status": status,
            "is_recommended": False,
        })

    rec_pack_id = "fast"
    for pack in PACKS:
        primary = next((m for m in by_pack[pack.id] if m["is_pack_primary"]), by_pack[pack.id][0])
        if primary["fits_memory"] and primary["fits_disk"]:
            rec_pack_id = pack.id

    packs_payload: list[dict[str, Any]] = []
    rec_model_id = get_default_model().id
    rec_label = "Szybko"
    for pack in PACKS:
        items = by_pack[pack.id]
        primary = next((m for m in items if m["is_pack_primary"]), items[0])
        is_rec = pack.id == rec_pack_id
        if is_rec:
            primary["is_recommended"] = True
            if primary["status"] == "compatible":
                primary["status"] = "recommended"
            rec_model_id = primary["id"]
            rec_label = pack.label
        packs_payload.append({
            "id": pack.id,
            "label": pack.label,
            "summary": pack.summary,
            "status": "recommended" if is_rec else primary["status"],
            "is_recommended": is_rec,
            "primary_model_id": primary["id"],
            "installed": any(m["installed"] for m in items),
            "models": items,
        })

    if hw.gpu_active and hw.gpu_name:
        mem_txt = f"{hw.vram_gb:.1f} GB VRAM" if hw.vram_gb is not None else f"{hw.ram_gb:.1f} GB RAM"
        hw_desc = f"{hw.gpu_name} ({mem_txt}, {hw.backend.upper()})"
    else:
        hw_desc = f"CPU ({hw.ram_gb:.1f} GB RAM)"

    return {
        "recommended_pack_id": rec_pack_id,
        "recommended_model_id": rec_model_id,
        "default_model_id": get_default_model().id,
        "usable_memory_gb": usable_gb,
        "memory_source": memory_source,
        "reason": f"Wykryto {hw_desc} - rekomendowany pakiet: {rec_label} ({rec_model_id}).",
        "packs": packs_payload,
    }
