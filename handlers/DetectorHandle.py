"""Osobny detektor obiektów do wycinania ze zdjęć (#108).

Grounding DINO dostaje zdjęcie i opis obiektu, a zwraca ramki w pikselach. Nie zależy
od modelu czatu, więc ramka ma ten sam format przy każdym modelu. W pomiarze #108 na 15
zdjęciach trafił 13 z 14 obiektów (qwen3.5:9b też 13), ok. 0,13 s na zdjęcie i ok. 2 GB
pamięci karty. Nie rozumie „po lewej” ani polskich opisów: dostaje angielską nazwę
obiektu i osobno położenie (AgentFlow._DetectorQuery), a ramkę wybiera pick_box.

Pakiety torch i transformers są opcjonalne (requirements-detector.txt) i wczytywane
dopiero przy pierwszym użyciu. Model pobiera się z Hugging Face przy pierwszym wczytaniu.
"""
from __future__ import annotations

import functools
import importlib.util
import io
import threading
from typing import Optional, Sequence

from core import Logger

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
BOX_THRESHOLD = 0.35   # domyślne progi Grounding DINO; tak mierzono w #108
TEXT_THRESHOLD = 0.25
REQUIRED_PACKAGES = ("torch", "transformers")


class LocatorUnavailableError(RuntimeError):
    """Detektora nie da się użyć: brak pakietów albo model się nie wczytał."""


@functools.lru_cache(maxsize=1)  # sprawdzane przy każdej wiadomości z obrazem; instalacja wymaga restartu
def missing_dependencies() -> tuple[str, ...]:
    return tuple(name for name in REQUIRED_PACKAGES if importlib.util.find_spec(name) is None)


def candidates(scores: Sequence[float], boxes: Sequence[Sequence[float]],
               width: int, height: int) -> list[tuple]:
    """Ramki z pikseli na ułamki 0-1 przycięte do obrazu: [(wynik, (x0, y0, x1, y1))]."""
    found = []
    for score, box in zip(scores, boxes):
        x0, y0, x1, y1 = (float(value) for value in box)
        x0, x1 = max(0.0, x0) / width, min(float(width), x1) / width
        y0, y1 = max(0.0, y0) / height, min(float(height), y1) / height
        if x0 < x1 and y0 < y1:
            found.append((float(score), (x0, y0, x1, y1)))
    return found


# Klucz wyboru dla położenia; bez położenia wygrywa najwyższy wynik detektora.
_POSITION_KEYS = {
    "left": lambda box: -(box[0] + box[2]),
    "right": lambda box: box[0] + box[2],
    "top": lambda box: -(box[1] + box[3]),
    "bottom": lambda box: box[1] + box[3],
    "center": lambda box: -(abs((box[0] + box[2]) / 2 - 0.5) + abs((box[1] + box[3]) / 2 - 0.5)),
    "largest": lambda box: (box[2] - box[0]) * (box[3] - box[1]),
}


def pick_box(found: Sequence[tuple], position: Optional[str] = None) -> Optional[tuple]:
    """Ramka z kandydatów (#108): skrajna w podanym położeniu albo o najwyższym wyniku.

    W pomiarze #108 przy zapytaniu „face.” detektor widział wszystkie trzy twarze z grupy
    (wyniki 0,47-0,57), więc wystarczy wybrać środek ramki najbardziej po lewej/prawej.
    """
    if not found:
        return None
    key = _POSITION_KEYS.get(position or "")
    if key is None:
        return max(found, key=lambda item: item[0])[1]
    return max(found, key=lambda item: key(item[1]))[1]


def _query(description: str) -> str:
    """Grounding DINO oczekuje małych liter i kropki na końcu frazy."""
    text = " ".join(description.split()).lower()
    return text if text.endswith(".") else f"{text}."


class ObjectDetector:
    """Wczytuje model raz i trzyma go w pamięci; bezpieczny dla wielu wątków."""

    def __init__(self, model_id: str = MODEL_ID) -> None:
        self.model_id = model_id
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()  # jedno wywołanie modelu naraz na GPU
        self._model = None
        self._processor = None
        self._device = "cpu"
        self._preloading = False

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.loaded:
            return
        with self._load_lock:
            if self.loaded:
                return
            missing = missing_dependencies()
            if missing:
                raise LocatorUnavailableError(
                    f"Detektor obiektów jest niedostępny (brak pakietów: {', '.join(missing)}). "
                    "Zainstaluj requirements-detector.txt albo zmień lokalizator w ustawieniach.")
            try:
                import torch
                from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

                device = "cuda" if torch.cuda.is_available() else "cpu"
                processor = AutoProcessor.from_pretrained(self.model_id)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
                self._model, self._processor, self._device = model.to(device).eval(), processor, device
            except Exception as error:
                Logger.printWarning(f"Nie udało się wczytać detektora {self.model_id}: {error}")
                raise LocatorUnavailableError(
                    "Nie udało się wczytać detektora obiektów. Przy pierwszym użyciu model "
                    "pobiera się z Hugging Face (ok. 0,7 GB), więc potrzebny jest internet.") from error
            Logger.printInfo(f"Detektor obiektów {self.model_id} wczytany ({self._device}).")

    def preload(self) -> None:
        """Wczytanie w tle, żeby pierwsze wycięcie nie czekało ok. 15 s."""
        if self.loaded or self._preloading or missing_dependencies():
            return
        self._preloading = True

        def run():
            try:
                self.load()
            except LocatorUnavailableError:
                pass  # ostrzeżenie już w logu; locate() spróbuje jeszcze raz
            finally:
                self._preloading = False

        threading.Thread(target=run, name="detector-preload", daemon=True).start()

    def locate(self, image_bytes: bytes, description: str, position: Optional[str] = None) -> Optional[tuple]:
        """Ramka opisanego obiektu jako ułamki 0-1 albo None, gdy go nie ma.

        description: angielska nazwa obiektu; position: left/right/top/bottom/center/largest.
        """
        self.load()
        import torch
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as source:
            image = source.convert("RGB")
        with self._run_lock:
            inputs = self._processor(images=image, text=_query(description), return_tensors="pt").to(self._device)
            with torch.no_grad():
                outputs = self._model(**inputs)
            found = self._processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
                target_sizes=[(image.height, image.width)])[0]
        return pick_box(candidates(found["scores"].tolist(), found["boxes"].tolist(), image.width, image.height),
                        position)


_shared: Optional[ObjectDetector] = None
_shared_lock = threading.Lock()


def shared_detector() -> ObjectDetector:
    """Jeden detektor na proces - każdy czat tworzy własnego agenta, model ładujemy raz."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = ObjectDetector()
        return _shared
