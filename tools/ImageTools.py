"""Narzędzia załączników obrazów (#51, #70) - dostęp ID-based, bez ścieżek z dysku u modelu.

Model nie "otwiera" plików: narzędzia operują wyłącznie na ID załącznika z bieżącego
czatu, a zakres sesji (chat_id + AttachmentStore) ustawia AgentFlow przed wykonaniem
tool callu. Zwracane metadane (id, nazwa, MIME, wymiary, rozmiar) NIGDY nie zawierają
ścieżki ani katalogu store - to twarde wymaganie #51.

Edycja (#70): crop_image i resize_image zapisują wynik jako NOWY załącznik tego samego
czatu - oryginał zostaje nietknięty. Oba mają etykietę ryzyka "write", więc przechodzą
przez politykę zgód (#53); przy odmowie funkcja nie jest wywoływana i plik nie powstaje.

OCR (extract_text_ocr) pozostaje follow-upem zgodnie z checklistem #51.
"""
from __future__ import annotations

import io
import math
from typing import Any, Dict, Optional, Tuple

from PIL import Image

from core.Attachments import (  # noqa: F401
    ALLOWED_FORMATS,
    MAX_PIXELS,
    SEND_MAX_SIDE,
    AttachmentError,
)
from core.PromptBuilder import LocateFormatError
from handlers.DetectorHandle import LocatorUnavailableError
from handlers.ToolHandle import ToolHandle, current_tool_session

# list_attachments zwraca najwyżej tyle pozycji - wynik trafia w kontekst modelu.
MAX_LISTED_ATTACHMENTS = 20


def _session_scope() -> Tuple[Optional[object], Optional[str], list]:
    """Zwraca (attachment_store, chat_id, ID załączników z bieżącej wiadomości) albo (None, None, [])."""
    scope = current_tool_session() or {}
    return (
        scope.get("attachment_store"),
        scope.get("chat_id"),
        list(scope.get("attachment_ids") or []),
    )


def _failure(message: str) -> Dict[str, Any]:
    """Błędny wynik narzędzia: komunikat bez ścieżki, katalogu i tracebacku (#51)."""
    return {"success": False, "error": message}


def _record(attachment, index: Optional[int] = None) -> Dict[str, Any]:
    """Metadata-only record of an attachment - deliberately no filesystem path."""
    record: Dict[str, Any] = {
        "id": attachment.id,
        "name": attachment.name or "",
        "mime_type": attachment.mime,
        "width": attachment.width,
        "height": attachment.height,
        "aspect_ratio": (
            round(attachment.width / attachment.height, 3) if attachment.height else None
        ),
        "size_bytes": attachment.size,
        "created_at": attachment.created_at,
    }
    if index is not None:
        record["index"] = index
    return record


def inspect_image(index: int = 1, attachment_id: str = "") -> Dict[str, Any]:
    """Zwraca metadane obrazu z bieżącego czatu - po numeracji w wiadomości albo po ID.

    Args:
        index: 1-based pozycja załącznika (domyślnie pierwszy obraz w bieżącej
            wiadomości; gdy sesja nie zna kolejności - najnowszy obraz czatu).
        attachment_id: pełne 32-hex ID załącznika z tego czatu; ignoruje index,
            gdy podane.

    Returns:
        success + id/name/mime_type/width/height/aspect_ratio/size_bytes/created_at
        oraz normalized_max_side_px (obraz może być zmniejszony przed wysyłką #51).
        Ścieżki na dysku nie są zwracane nigdy.
    """
    store, chat_id, current_ids = _session_scope()
    if store is None or chat_id is None:
        return _failure(
            "Załączniki nie są dostępne w tej sesji agenta (brak przypisanego czatu)."
        )

    target_id: Optional[str] = None
    identifier = (attachment_id or "").strip()
    if identifier:
        target_id = identifier
    else:
        try:
            position = int(index)
        except (TypeError, ValueError):
            return _failure("index musi być liczbą całkowitą (1-based).")
        if current_ids:
            if 1 <= position <= len(current_ids):
                target_id = current_ids[position - 1]
            else:
                return _failure(
                    f"W bieżącej wiadomości jest {len(current_ids)} załączników; "
                    f"index {position} poza zakresem."
                )
        else:
            records = store.list_for_chat(chat_id)
            if not records:
                return _failure("W tym czacie nie ma załączników.")
            if 1 <= position <= len(records):
                target_id = records[position - 1].id
            else:
                return _failure(
                    f"W tym czacie jest {len(records)} załączników; "
                    f"index {position} poza zakresem."
                )

    try:
        attachment = store.get(chat_id, target_id)
    except AttachmentError:
        # Jawnie: nie mówimy modelowi, gdzie plik leży na dysku (#51).
        return _failure("Nie znaleziono załącznika w bieżącym czacie.")

    result = _record(attachment)
    result["normalized_max_side_px"] = SEND_MAX_SIDE
    result["note"] = (
        "Obraz wysyłany do modelu jako data URL; obraz większy niż "
        f"{SEND_MAX_SIDE} px po najdłuższym boku zostaje zmniejszony."
    )
    return {"success": True, **result}


def list_attachments() -> Dict[str, Any]:
    """Listuje załączniki bieżącego czatu (tylko metadane, najnowsze najpierw).

    Zwraca count, attachments[] oraz current_attachment_ids (ID z ostatniej
    wiadomości użytkownika) - wszystko bez ścieżek na dysku (#51).
    """
    store, chat_id, current_ids = _session_scope()
    if store is None or chat_id is None:
        return _failure(
            "Załączniki nie są dostępne w tej sesji agenta (brak przypisanego czatu)."
        )
    records = store.list_for_chat(chat_id)[:MAX_LISTED_ATTACHMENTS]
    return {
        "success": True,
        "count": len(records),
        "attachments": [_record(item, index=i + 1) for i, item in enumerate(records)],
        "current_attachment_ids": current_ids,
    }


# ------------------------------------------------------------ edycja (#70)
# Format wyniku = format źródła; GIF zapisujemy jako PNG (jedna klatka, bez
# kwantyzacji palety przy skalowaniu), co jest jawnie zgłaszane w wyniku.
_OUTPUT_FORMAT_FOR = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP", "image/gif": "PNG"}
JPEG_QUALITY = 95


def _int_param(name: str, value: Any, *, minimum: int) -> int:
    """Liczba całkowita >= minimum. Ułamki i bool odrzucamy - zero cichego zaokrąglania (#70)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} musi być liczbą całkowitą.")
    if isinstance(value, str):
        text = value.strip()
        if not text.lstrip("-").isdigit():
            raise ValueError(f"{name} musi być liczbą całkowitą.")
        value = int(text)
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{name} musi być liczbą całkowitą (otrzymano {value}).")
        value = int(value)
    elif not isinstance(value, int):
        raise ValueError(f"{name} musi być liczbą całkowitą.")
    if value < minimum:
        raise ValueError(f"{name} musi być >= {minimum} (otrzymano {value}).")
    return value


def _load_source(attachment_id: Any):
    """Zwraca (store, chat_id, attachment, bytes) albo słownik błędu."""
    store, chat_id, _ = _session_scope()
    if store is None or chat_id is None:
        return _failure(
            "Załączniki nie są dostępne w tej sesji agenta (brak przypisanego czatu)."
        )
    identifier = attachment_id.strip() if isinstance(attachment_id, str) else ""
    if not identifier:
        return _failure("attachment_id jest wymagane (ID z list_attachments).")
    try:
        attachment = store.get(chat_id, identifier)
        data = store.read_bytes(chat_id, identifier)
    except (AttachmentError, OSError):
        return _failure("Nie znaleziono załącznika w bieżącym czacie.")
    if attachment.mime not in _OUTPUT_FORMAT_FOR:
        return _failure("Nieobsługiwany format obrazu.")
    return store, chat_id, attachment, data


def _only_image_if_lost(attachment_id: Any) -> Any:
    """Gdy model zgubił albo przekręcił ID, a zdjęcie jest jedno, zwraca jego ID (#98)."""
    store, chat_id, current = _session_scope()
    if store is None or chat_id is None:
        return attachment_id
    known = [item.id for item in store.list_for_chat(chat_id)]
    if isinstance(attachment_id, str) and attachment_id.strip() in known:
        return attachment_id
    candidates = current or known  # najpierw zdjęcia z bieżącej wiadomości
    return candidates[0] if len(candidates) == 1 else attachment_id


def _derived_name(source_name: str, suffix: str, extension: str) -> str:
    stem = (source_name or "obraz").rsplit(".", 1)[0] or "obraz"
    return f"{stem}-{suffix}.{extension}"


def _save_result(store, chat_id, source, image, suffix: str, operation: str) -> Dict[str, Any]:
    """Koduje obraz i zapisuje jako nowy załącznik czatu; oryginał nie jest modyfikowany."""
    output_format = _OUTPUT_FORMAT_FOR[source.mime]
    buffer = io.BytesIO()
    if output_format == "JPEG":
        image.convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
    else:
        if output_format == "PNG" and image.mode not in ("1", "L", "LA", "P", "RGB", "RGBA", "I", "I;16"):
            image = image.convert("RGBA")
        image.save(buffer, format=output_format)
    extension = ALLOWED_FORMATS[output_format][1]
    try:
        created = store.save(
            buffer.getvalue(),
            name=_derived_name(source.name, suffix, extension),
            chat_id=chat_id,
        )
    except AttachmentError as error:
        # Limity bajtów/pikseli z Attachments (validate_image) - komunikat bez ścieżek.
        return _failure(f"Nie zapisano wyniku: {error}")
    result = _record(created)
    result["source_attachment_id"] = source.id
    result["operation"] = operation
    # Konwencja dla AgentFlow: ID nowych załączników do pokazania w GUI i historii (#70).
    result["created_attachment_ids"] = [created.id]
    if source.mime == "image/gif":
        result["note"] = "Źródło GIF zapisano jako PNG (tylko pierwsza klatka)."
    return {"success": True, **result}


def resize_image(attachment_id: str = "", width: Any = None, height: Any = None) -> Dict[str, Any]:
    """Tworzy nowy załącznik ze zmienionym rozmiarem obrazu (dokładnie width x height px).

    Oryginał pozostaje bez zmian. Wymiary muszą być dodatnimi liczbami całkowitymi,
    a wynik mieścić się w limicie pikseli i bajtów załączników.
    """
    try:
        target_width = _int_param("width", width, minimum=1)
        target_height = _int_param("height", height, minimum=1)
    except ValueError as error:
        return _failure(str(error))
    if target_width * target_height > MAX_PIXELS:
        return _failure(
            f"Wynik {target_width}x{target_height} przekracza limit {MAX_PIXELS} pikseli."
        )
    loaded = _load_source(attachment_id)
    if isinstance(loaded, dict):
        return loaded
    store, chat_id, source, data = loaded
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.mode in ("1", "P"):
            image = image.convert("RGBA" if "transparency" in image.info else "RGB")
        resized = image.resize((target_width, target_height), Image.Resampling.LANCZOS)
    return _save_result(
        store, chat_id, source, resized,
        suffix=f"{target_width}x{target_height}", operation="resize",
    )


def _locate(attachment, description: str):
    """Ramka opisanego obiektu w pikselach albo słownik błędu (#98).

    Obiektu szuka model w osobnym zapytaniu (AgentFlow.LocateObject), dostępnym dla
    narzędzia przez zakres sesji. Krawędzie zaokrąglamy na zewnątrz, żeby nie obciąć obiektu.
    """
    locate = (current_tool_session() or {}).get("locate_object")
    if not callable(locate):
        return _failure("Wskazywanie obiektu opisem nie jest dostępne w tej sesji.")
    try:
        found = locate(attachment.id, description)
    except LocateFormatError:  # #108: inny model, inna skala - nie udajemy, że obiektu nie ma
        return _failure("Model podał ramkę w nieobsługiwanym formacie (oczekiwana skala 0-1000). "
                        "Nic nie wycięto.")
    except LocatorUnavailableError as error:  # #108: wybrany detektor, a nie da się go użyć
        return _failure(f"{error} Nic nie wycięto.")
    except Exception:  # błąd providera - bez szczegółów połączenia w wyniku narzędzia
        return _failure("Nie udało się ustalić położenia obiektu: błąd modelu.")
    if found is None:
        return _failure(f"Nie znaleziono na obrazie: {description}. Nic nie wycięto.")
    x0, y0, x1, y1 = found
    return (
        math.floor(x0 * attachment.width), math.floor(y0 * attachment.height),
        math.ceil(x1 * attachment.width), math.ceil(y1 * attachment.height),
    )


def crop_image(
    attachment_id: str = "",
    left: Any = None,
    top: Any = None,
    right: Any = None,
    bottom: Any = None,
    object: Any = "",
) -> Dict[str, Any]:
    """Tworzy nowy załącznik z obiektem albo prostokątem (left, top, right, bottom) obrazu.

    object: opis tego, co wyciąć; ramkę ustala wtedy osobne zapytanie do modelu, a
    podane obok współrzędne są pomijane (#98). Użyta ramka wraca w wyniku jako box_px.

    Współrzędne w pikselach od lewego górnego rogu; right i bottom są wyłączne,
    więc wynik ma (right - left) x (bottom - top) px. Prostokąt musi mieścić się
    w obrazie - nic nie jest po cichu przycinane do granic.
    """
    description = object.strip() if isinstance(object, str) else ""
    if description:
        attachment_id = _only_image_if_lost(attachment_id)
        loaded = _load_source(attachment_id)
        if isinstance(loaded, dict):
            return loaded
        box = _locate(loaded[2], description)
        if isinstance(box, dict):
            return box
        left, top, right, bottom = box
    elif left is None and top is None and right is None and bottom is None:
        return _failure("Podaj object (co wyciąć) albo left, top, right i bottom w pikselach.")
    try:
        box = tuple(
            _int_param(name, value, minimum=0)
            for name, value in (("left", left), ("top", top), ("right", right), ("bottom", bottom))
        )
    except ValueError as error:
        return _failure(str(error))
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return _failure("Musi być left < right oraz top < bottom.")
    loaded = _load_source(attachment_id)
    if isinstance(loaded, dict):
        return loaded
    store, chat_id, source, data = loaded
    if x1 > source.width or y1 > source.height:
        return _failure(
            f"Prostokąt ({x0}, {y0}, {x1}, {y1}) wychodzi poza obraz "
            f"{source.width}x{source.height} px."
        )
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        cropped = image.crop(box)
    result = _save_result(
        store, chat_id, source, cropped,
        suffix=f"crop-{x0}-{y0}-{x1}-{y1}", operation="crop",
    )
    if result["success"]:
        result["box_px"] = list(box)
    return result


IMAGE_TOOL_DEFINITIONS: list = [
    {
        "name": "inspect_image",
        "description": (
            "Inspects one image attachment of the CURRENT chat by its id or 1-based "
            "position. Returns only metadata (id, name, mime type, width, height, "
            "aspect ratio, size in bytes, created time) - never a filesystem path. "
            "Use it to confirm what an attached image is before describing it."
        ),
        "properties": {
            "index": {
                "type": "integer",
                "description": (
                    "1-based position of the attachment in the current message "
                    "(default 1). Ignored when attachment_id is provided."
                ),
            },
            "attachment_id": {
                "type": "string",
                "description": (
                    "32-character hex attachment id from this chat. Optional; omit "
                    "to inspect the first image of the current message."
                ),
            },
        },
        "required": [],
    },
    {
        "name": "list_attachments",
        "description": (
            "Lists image attachments available in the current chat (most recent "
            "first) with metadata only - id, name, mime type, dimensions and size. "
            "No filesystem paths are returned."
        ),
        "properties": {},
        "required": [],
    },
    {
        "name": "resize_image",
        "description": (
            "Resizes an image attachment of the CURRENT chat to exactly width x height "
            "pixels and saves the result as a NEW attachment (the original is kept). "
            "Returns the new attachment id, mime type and dimensions. To keep the aspect "
            "ratio, compute height from the original size (see inspect_image)."
        ),
        "properties": {
            "attachment_id": {
                "type": "string",
                "description": "32-character hex attachment id from this chat (see list_attachments).",
            },
            "width": {"type": "integer", "description": "Target width in pixels (positive integer)."},
            "height": {"type": "integer", "description": "Target height in pixels (positive integer)."},
        },
        "required": ["attachment_id", "width", "height"],
        "risk": ("write",),
    },
    {
        "name": "crop_image",
        "description": (
            # Model widzi tylko pierwsze 60 znaków (SHORT_DESCRIPTION_LIMIT).
            "Cuts out of an image: object=what to cut, or a pixel box. "
            "Give object (a short description, e.g. 'the red mug') and the box is found "
            "automatically; give left, top, right and bottom only when the user named "
            "exact pixels. Works on an image attachment of the CURRENT chat and saves the "
            "result as a NEW attachment (the original is kept). Coordinates are pixels from the top-left corner; right "
            "and bottom are exclusive, so the result is (right-left) x (bottom-top) px. "
            "The rectangle must lie inside the image."
        ),
        "properties": {
            "attachment_id": {
                "type": "string",
                "description": "32-character hex attachment id from this chat (see list_attachments).",
            },
            "object": {
                "type": "string",
                "description": (
                    "What to cut out, in the user's words, including its position if "
                    "given, e.g. 'face of the person on the left'."
                ),
            },
            "left": {"type": "integer", "description": "Left edge in pixels (inclusive, >= 0)."},
            "top": {"type": "integer", "description": "Top edge in pixels (inclusive, >= 0)."},
            "right": {"type": "integer", "description": "Right edge in pixels (exclusive, <= image width)."},
            "bottom": {"type": "integer", "description": "Bottom edge in pixels (exclusive, <= image height)."},
        },
        "required": ["attachment_id"],
        "risk": ("write",),
    },
]

AVAILABLE_IMAGE_TOOLS = {
    "inspect_image": inspect_image,
    "list_attachments": list_attachments,
    "resize_image": resize_image,
    "crop_image": crop_image,
}


def register_tools(tool_handle: ToolHandle) -> None:
    """Rejestruje narzędzia obrazowe przez ToolHandle (#51).

    Zakres (store + chat_id) rozwiązujemy przy każdym wywołaniu przez session
    scope (handlers.ToolHandle), więc jedna rejestracja obsługuje wszystkie czaty
    bez przeciekania stanu między sesjami.
    """
    for definition in IMAGE_TOOL_DEFINITIONS:
        definition = dict(definition)
        definition.setdefault("risk", ("read",))
        tool_handle.create_tool(**definition)
        name = definition["name"]
        tool_handle.register_function(name, AVAILABLE_IMAGE_TOOLS[name])
