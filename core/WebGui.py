from __future__ import annotations

from typing import Any, Callable
import asyncio
import json
import os
import re
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn
from fastapi import APIRouter, FastAPI, File, UploadFile, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import handlers.ContextHandle as Contx
from core import Logger
from core import Attachments
from core.Attachments import Attachment, AttachmentError, AttachmentStore
from core.AgentAdapter import AgentBase, STTBase, TTSBase, create_agent, create_stt, create_tts
from core.AgentFlow import CROP_LOCATORS
from core.ChatStore import ChatStore, SettingsStore
from core.RuntimeConfig import RuntimeConfig
from core.Interactions import InteractionBroker
from core.AuditLog import AuditLog
from core.ToolPolicy import DEFAULT_RISK_POLICIES, RISK_LABELS, normalize_policy
from handlers.MCPHandle import (
    DEFAULT_MCP_STARTUP_TIMEOUT,
    DEFAULT_MCP_TIMEOUT,
    MCP_SERVER_FIELDS,
    read_servers_raw,
)
from core.ModelProvider import get_model_names
from core.VoiceControl import VoiceCommandResult, VoiceControl
from handlers.WakeWord import WakeWordDependencyError, WakeWordError
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from contextlib import asynccontextmanager

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
FRONTEND_VENDOR = FRONTEND.parent / "vendor"
HOST = "127.0.0.1"
PORT = 8000

router = APIRouter()


class TextIndexDrivesRequest(BaseModel):
    roots: list[str]
    rebuild: bool = False


class TextIndexLegacyRequest(BaseModel):
    trust: bool


@router.get("/api/text-search/index-status")
def text_search_index_status(request: Request):
    runtime = _state(request).runtime
    handle = getattr(runtime, "tool_handle", None)
    index = getattr(handle, "text_search_index", None)
    if index is None:
        return {"state": "unavailable"}
    return index.status()


@router.post("/api/text-search/legacy")
def resolve_text_search_legacy(body: TextIndexLegacyRequest, request: Request):
    runtime = _state(request).runtime
    index = getattr(getattr(runtime, "tool_handle", None), "text_search_index", None)
    if index is None:
        return error("Indeksowanie jest niedostępne.", 503)
    try:
        index.resolve_legacy(body.trust)
    except ValueError as exc:
        return error(str(exc), 409)
    return index.status()


@router.post("/api/text-search/stop")
def stop_text_search_index(request: Request):
    runtime = _state(request).runtime
    index = getattr(getattr(runtime, "tool_handle", None), "text_search_index", None)
    if index is None:
        return error("Indeksowanie jest niedostępne.", 503)
    try:
        with index.config_lock:
            index.stop()
    except ValueError as exc:
        return error(str(exc), 409)
    return index.status()


@router.get("/api/text-search/drives")
def text_search_drives(request: Request):
    from tools.FileTools import available_text_index_roots, valid_text_index_root

    state = _state(request)
    if getattr(getattr(state.runtime, "tool_handle", None), "text_search_index", None) is None:
        return error("Indeksowanie jest niedostępne.", 503)
    try:
        available = available_text_index_roots()
    except OSError as exc:
        return error(str(exc), 500)
    saved = state.settings_store.get().get("text_index_roots")
    selected = ([root for root in saved if isinstance(root, str) and valid_text_index_root(root)]
                if isinstance(saved, list) else [])
    return {"available": available, "selected": selected, "configured": isinstance(saved, list)}


@router.put("/api/text-search/drives")
def set_text_search_drives(body: TextIndexDrivesRequest, request: Request):
    from tools.FileTools import available_text_index_roots, valid_text_index_root

    state = _state(request)
    index = getattr(getattr(state.runtime, "tool_handle", None), "text_search_index", None)
    if index is None:
        return error("Indeksowanie jest niedostępne.", 503)
    try:
        with index.config_lock:
            available = available_text_index_roots()
            saved = state.settings_store.get().get("text_index_roots")
            previous = saved if isinstance(saved, list) else []
            allowed = {root.casefold(): root for root in [*available, *previous]
                       if isinstance(root, str) and valid_text_index_root(root)}
            roots = []
            for root in body.roots:
                match = allowed.get(root.casefold())
                if match is None:
                    return error("Wybierz wyłącznie dostępne lub wcześniej wybrane dyski.")
                if match not in roots:
                    roots.append(match)
            state.settings_store.update({"text_index_roots": roots})
            index.configure([Path(root) for root in roots], rebuild=body.rebuild)
    except OSError as exc:
        return error(f"Nie można zapisać ustawień indeksowania: {exc}", 500)
    return {"selected": roots, "configured": True}


# Zgodność z dotychczasowymi bezpośrednimi wywołaniami/testami.
# Nowe instancje ASGI używają wyłącznie własnego app.state.api w lifespan.
store: ChatStore = None  # type: ignore[assignment]
settings_store: SettingsStore = None  # type: ignore[assignment]
stt: STTBase = None  # type: ignore[assignment]
tts: TTSBase = None  # type: ignore[assignment]
attachment_store: AttachmentStore = None  # type: ignore[assignment]
agent_factory: Callable[[dict], AgentBase] = create_agent
audio_enabled: bool = True
sessions: dict[str, AgentBase] = {}
interaction_broker: InteractionBroker = None  # type: ignore[assignment]
audit_log: AuditLog = None  # type: ignore[assignment]
voice_control: VoiceControl | None = None


@dataclass
class ApiState:
    store: ChatStore
    settings_store: SettingsStore
    stt: STTBase
    tts: TTSBase
    attachment_store: AttachmentStore
    agent_factory: Callable[[dict], AgentBase]
    audio_enabled: bool
    runtime: object
    sessions: dict = field(default_factory=dict)
    runs: dict = field(default_factory=dict)
    interaction_broker: InteractionBroker | None = None
    audit_log: AuditLog | None = None
    setup_service: Any = None
    voice_control: VoiceControl | None = None
    wake_word: Any = None
    voice_subscribers: set = field(default_factory=set)
    voice_subscribers_lock: Any = field(default_factory=threading.Lock)
    resume_wake_word_after_stt: bool = False
    mcp_handle: Any = None


def _runs(state) -> dict:
    """Per-chat tokens; compatibility for lightweight test states."""
    runs = getattr(state, "runs", None)
    if not isinstance(runs, dict):
        runs = {}
        try:
            state.runs = runs
        except Exception:
            pass
    return runs


def _state(request=None):
    if request is not None and hasattr(request.app.state, 'api'):
        return request.app.state.api
    return SimpleNamespace(store=store, settings_store=settings_store, stt=stt,
                           tts=tts, attachment_store=attachment_store,
                           agent_factory=agent_factory, audio_enabled=audio_enabled,
                           sessions=sessions, runtime=None,
                           interaction_broker=interaction_broker,
                           audit_log=audit_log,
                           voice_control=voice_control,
                           wake_word=None,
                           voice_subscribers=set(),
                           voice_subscribers_lock=threading.Lock(),
                           resume_wake_word_after_stt=False)



class ChatRequest(BaseModel):
    chat_id: str | None = None
    message: str = ""
    attachments: list[str] = Field(default_factory=list)  # ID z POST /api/attachments
    retry: bool = False


class MermaidRepairRequest(BaseModel):
    source: str = Field(max_length=6000)
    error: str = Field(max_length=2000)


class MermaidSourceUpdateRequest(BaseModel):
    original_source: str = Field(max_length=6000)
    corrected_source: str = Field(max_length=6000)


class SetupEngineRequest(BaseModel):
    engine: str
    action: str = "select"
    confirmed: bool = False


class SetupInstallRequest(BaseModel):
    engine: str
    model_id: str
    confirmed: bool = False


class SetupApiKeyRequest(BaseModel):
    api_key: str = ""


class SpeakRequest(BaseModel):
    text: str


class VoiceCommandRequest(BaseModel):
    text: str = ""


class ApprovalDecisionRequest(BaseModel):
    decision: str


class QuestionAnswerRequest(BaseModel):
    answer: str = ""
    option_index: int | None = None
    cancelled: bool = False


class ToolPoliciesRequest(BaseModel):
    policies: dict[str, str] = Field(default_factory=dict)
    risk_policies: dict[str, str] = Field(default_factory=dict)


class MCPServerRequest(BaseModel):
    """Wpis serwera MCP w formatie `mcp_servers.json`.

    Pola nie wysłane przez klienta zostają niezmienione (`model_fields_set`),
    więc GUI może edytować tylko fragment konfiguracji.
    """

    model_config = {"extra": "ignore"}

    name: str = Field(default="", max_length=64)
    transport: str = Field(default="stdio", max_length=24)
    command: str | None = Field(default=None, max_length=512)
    args: list[str] | None = Field(default=None, max_length=64)
    cwd: str | None = Field(default=None, max_length=512)
    env: dict[str, str] | None = None
    url: str | None = Field(default=None, max_length=512)
    headers_env: dict[str, str] | None = None
    enabled: bool | None = None
    timeout_s: float | None = Field(default=None, gt=0, le=86400)
    startup_timeout_s: float | None = Field(default=None, gt=0, le=86400)
    risk: list[str] | None = Field(default=None, max_length=8)
    tools: dict[str, Any] | list[str] | None = None

    def as_entry(self) -> dict[str, Any]:
        sent = self.model_dump(exclude_unset=True)
        sent.pop("name", None)
        entry: dict[str, Any] = {}
        for key, value in sent.items():
            if key in MCP_SERVER_FIELDS:
                entry[key] = value
        return entry


class MCPToggleRequest(BaseModel):
    enabled: bool


class MCPActionRequest(BaseModel):
    action: str = Field(pattern="^(connect|disconnect|reload)$")


class MCPToolPolicyRequest(BaseModel):
    bucket: str = Field(pattern="^(allow|deny|ask)$")
    tool: str = Field(min_length=1, max_length=128)


def error(message: str, status: int = 400, code: str | None = None) -> JSONResponse:
    body = {"error": message}
    if code:
        body["code"] = code
    return JSONResponse(body, status_code=status)


# Kody AttachmentError -> status HTTP (GUI rozróżnia błędy po polu "code")
_ATTACHMENT_STATUS = {
    "empty": 400,
    "bad_format": 415,
    "too_large": 413,
    "not_found": 404,
    # #51: model bez capability 'vision' - obraz nie wysłany, message nie zapisana.
    "vision_unsupported": 415,
}


def attachment_error(exc: AttachmentError) -> JSONResponse:
    return error(str(exc), _ATTACHMENT_STATUS.get(exc.code, 400), exc.code)


def agent_vision_support(agent) -> bool | None:
    """Próbujemy dowiedzieć się, czy model agenta akceptuje obrazki (#51).

    Zwraca True/False albo None, gdy probe nie jest możliwa (atrapa w testach,
    provider bez metadanych) – wtedy GUI nie blokuje wysyłki. False = jawnie
    unsupported, więc obraz nie poleci jako plain text.
    """
    probe = getattr(agent, "supports_vision", None)
    if not callable(probe):
        return None
    try:
        result = probe()
    except Exception:
        Logger.printWarning("Nie można ustalić capability 'vision' modelu.")
        return None
    return result if isinstance(result, bool) else None


def public_attachment(attachment: Attachment) -> dict:
    return {
        key: value for key, value in attachment.to_dict().items()
        if key in ("id", "mime", "size", "width", "height", "name")
    }


def _compatible_model_names(name: str, names: list) -> bool:
    """Czy nazwa z ustawień pasuje do listy modeli serwera: dokładnie albo w
    postaci bazowej przed ':' (np. 'unsloth/Inkling-2-Mini-GGUF' pasuje do
    'unsloth/Inkling-2-Mini-GGUF:UD-IQ2_XXS')."""
    name = str(name or '').strip()
    if not name:
        return False
    for item in names or ():
        item_name = str(item or '').strip()
        if not item_name:
            continue
        if item_name == name:
            return True
        if item_name.split(':', 1)[0] == name:
            return True
    return False


def public_settings(settings: dict, request: Request = None) -> dict:
    state = _state(request)
    audio_enabled = state.audio_enabled
    configuration = model_configuration(state)

    if state.runtime is not None:
        config = getattr(state.runtime, "config", None)

        settings = dict(settings)

        # Zamrożone z env (NLP_ENDPOINT/NLP_MODEL) wartości pozostają wskazywane
        # w widoku; resztę ustawień podmienia w pamięci magazyn.
        if os.environ.get("NLP_ENDPOINT") and config is not None:
            settings["ollama_endpoint"] = config.endpoint
        if os.environ.get("NLP_MODEL") and config is not None:
            settings["ollama_model"] = (
                config.model or settings.get("ollama_model", "")
            )

        if os.environ.get("NLP_ALLOWED_DIRS") and config is not None:
            settings = dict(
                settings,
                allowed_directories=[
                    str(path)
                    for path in getattr(config, "allowed_directories", ())
                    if path != getattr(config, "workspace", None)
                ],
            )

        if os.environ.get("NLP_OUTSIDE_READ_POLICY") and config is not None:
            settings = dict(
                settings,
                outside_read_policy=config.outside_read_policy,
            )
    return {
        **{k: v for k, v in settings.items() if k in SettingsStore.defaults()},
        "audio_enabled": audio_enabled,
        "model_configuration": model_configuration(state),
        # te same limity co walidacja na backendzie - frontend nie trzyma własnych
        "attachment_limits": {
            "max_bytes": Attachments.MAX_BYTES,
            "max_pixels": Attachments.MAX_PIXELS,
            "max_per_message": Attachments.MAX_PER_MESSAGE,
            "mime_types": [mime for mime, _ in Attachments.ALLOWED_FORMATS.values()],
        },
    }


def model_configuration(state) -> dict:
    runtime = state.runtime
    process_locked = bool(runtime is not None and getattr(runtime, 'config_locked', False))
    endpoint_locked = process_locked or bool(os.environ.get('NLP_ENDPOINT'))
    model_locked = process_locked or bool(os.environ.get('NLP_MODEL'))
    locked_reason = 'Konfiguracja modelu jest zablokowana w tym trybie pracy.'
    return {
        'endpoint_editable': not endpoint_locked,
        'model_editable': not model_locked,
        'endpoint_reason': (
            locked_reason if process_locked else
            'Adres serwera jest ustawiany przy starcie procesu przez NLP_ENDPOINT.'
            if endpoint_locked else ''
        ),
        'model_reason': (
            locked_reason if process_locked else
            'Model jest ustawiany przy starcie procesu przez NLP_MODEL.'
            if model_locked else ''
        ),
    }


def run_cleanup(request: Request = None) -> None:
    state = _state(request)
    store = state.store
    settings_store = state.settings_store
    attachment_store = state.attachment_store
    sessions = state.sessions
    cfg = settings_store.get()
    broker = state.interaction_broker
    for chat_id in store.cleanup(cfg["max_chats"], cfg["max_age_days"]):
        sessions.pop(chat_id, None)
        _runs(state).pop(chat_id, None)
        attachment_store.delete_for_chat(chat_id)
        if broker is not None:
            broker.cancel_chat(chat_id)
            broker.forget_chat(chat_id)
    attachment_store.cleanup_pending()


def warmup_model(request: Request = None) -> None:
    state = _state(request)
    if state.runtime is None:
        return
    warmup_state = getattr(state, 'warmup_state', None)
    if warmup_state is None:
        warmup_state = {'loading': False, 'model': ''}
        try:
            state.warmup_state = warmup_state
        except Exception:
            pass

    def _mark(loading, model=''):
        try:
            warmup_state['loading'] = loading
            if model:
                warmup_state['model'] = model
        except Exception:
            pass

    _mark(True)
    try:
        handler = state.runtime.provider
        configuration = model_configuration(state)
        target = (
            state.runtime.config.model
            if not configuration['model_editable']
            else ''
        ) or state.settings_store.get().get('ollama_model', '')
        if not target:
            names = get_model_names(handler.GetModels())
            target = names[0] if names else ''
        if target and handler.SetModel(target):
            _apply_reasoning(
                handler,
                str(state.settings_store.get().get('reasoning', '') or ''),
            )
            _mark(True, target)
            warmup = getattr(handler, 'Warmup', None)
            if callable(warmup):
                warmup()
        self_attempt = getattr(handler, 'InvalidateCapabilityCaches', None)
        if callable(self_attempt):
            try:
                self_attempt()
            except Exception:
                pass
        _mark(False)
    except Exception as exc:
        Logger.printWarning(f'Warmup modelu nieudany ({type(exc).__name__}).')
        _mark(False)


def get_agent(chat_id: str, request: Request = None) -> AgentBase:
    state = _state(request)
    store = state.store
    settings_store = state.settings_store
    sessions = state.sessions
    agent_factory = state.agent_factory
    attachment_store = state.attachment_store
    agent = sessions.get(chat_id)
    if agent is None:
        agent = agent_factory(settings_store.get())
        handler = getattr(agent, 'handler', None)
        if handler is not None and callable(getattr(handler, 'SetModel', None)):
            model = (
                state.runtime.config.model
                if state.runtime is not None and not model_configuration(state)['model_editable']
                else settings_store.get().get('ollama_model', '')
            )
            if not model:
                try:
                    names = get_model_names(handler.GetModels())
                except Exception as exc:
                    Logger.printWarning(
                        f'Nie można pobrać listy modeli ({type(exc).__name__}).'
                    )
                    raise RuntimeError('Provider modelu jest niedostępny.') from exc
                model = names[0] if names else ''
            if not model:
                raise RuntimeError('Serwer nie udostępnia żadnego modelu.')
            try:
                selected = handler.SetModel(model)
            except Exception as exc:
                Logger.printWarning(
                    f'Nie można wybrać modelu ({type(exc).__name__}).'
                )
                raise RuntimeError('Provider modelu jest niedostępny.') from exc
            if not selected:
                raise RuntimeError('Skonfigurowany model nie jest dostępny na serwerze.')
            _apply_reasoning(
                handler,
                str(settings_store.get().get('reasoning', '') or ''),
            )
        # #51: spina store z sesją agenta (per czat) - ID -> data URL przy wysyłce,
        # nigdy ścieżka z dysku. Agenci-atrapy bez bindera pracują jak dotychczas.
        binder = getattr(agent, "bind_attachments", None)
        if callable(binder):
            try:
                binder(attachment_store, chat_id)
            except Exception as exc:
                Logger.printWarning(
                    f"Nie można spiąć magazynu załączników z sesją: {exc}"
                )
        agent.load_history(store.get(chat_id)["messages"])
        sessions[chat_id] = agent
    return agent


@router.get("/")
def index() -> FileResponse:
    # Desktop WebView must not keep a stale JS/HTML bundle after an upgrade.
    return FileResponse(FRONTEND, headers={"Cache-Control": "no-store"})


# Endpointy ustawień i listy modeli
@router.get("/api/settings")
def get_settings(request: Request = None):
    state = _state(request)
    settings_store = state.settings_store
    return public_settings(settings_store.get(), request)


def _effective_settings_value(runtime, settings_store, key):
    """Bieżna wartość klucza konfiguracji z uwzględnieniem env/lock procesu."""
    process_locked = bool(runtime is not None and getattr(runtime, 'config_locked', False))
    env_pinned = bool(os.environ.get('NLP_ENDPOINT' if key == 'ollama_endpoint' else 'NLP_MODEL'))
    if env_pinned and runtime is not None:
        return (
            runtime.config.endpoint if key == 'ollama_endpoint'
            else (runtime.config.model or settings_store.get().get('ollama_model', ''))
        )
    if process_locked and runtime is not None:
        return (
            runtime.config.endpoint if key == 'ollama_endpoint'
            else (runtime.config.model or settings_store.get().get('ollama_model', ''))
        )
    return settings_store.get().get(key, '')


@router.put("/api/settings")
def put_settings(changes: dict, request: Request = None):
    state = _state(request)
    settings_store = state.settings_store
    sessions = state.sessions
    runtime = state.runtime
    config = model_configuration(state)
    if "text_index_roots" in changes:
        return error("Dyski indeksowania należy zmieniać przez /api/text-search/drives.")

    # Zamrożone wartości (env/process lock) tylko wtedy, gdy zmieniana jest innej wartości.
    for key, editable, reason in (
        ('ollama_endpoint', config['endpoint_editable'], config['endpoint_reason']),
        ('ollama_model', config['model_editable'], config['model_reason']),
    ):
        if key in changes and not editable:
            current = _effective_settings_value(runtime, settings_store, key)
            if changes[key] != current:
                return error(reason)

    # Klucz API sesji — w pamięci, nigdy w settings.json.
    api_key_raw = None
    for key in list(changes):
        if str(key).lower() in ('api_key', 'openai_api_key', 'ollama_api_key', 'authorization', 'token'):
            api_key_raw = changes.pop(key)
            break
    changes = dict(changes)
    if api_key_raw is not None:
        set_key = getattr(runtime, 'set_api_key', None) if runtime is not None else None
        if callable(set_key):
            set_key(api_key_raw)

    if any(key in changes for key in ('tool_policies', 'tool_risk_policies')):
        return error('Polityki narzędzi zmieniaj przez PUT /api/tools/policies.')
    if 'ollama_endpoint' in changes:
        try:
            RuntimeConfig(endpoint=str(changes['ollama_endpoint']))
        except ValueError:
            return error('Nieprawidłowy endpoint (wymagany HTTP(S), bez danych logowania).')
    if "ollama_endpoint" in changes and not str(changes["ollama_endpoint"]).strip():
        return error("Adres serwera nie może być pusty.")
    if "system_prompt" in changes and not isinstance(changes["system_prompt"], str):
        return error("Prompt systemowy musi być tekstem.")
    if "ollama_model" in changes and not isinstance(changes["ollama_model"], str):
        return error("Model musi być tekstem.")

    stored_settings = settings_store.get()
    current_model = _effective_settings_value(runtime, settings_store, 'ollama_model')
    current_endpoint = _effective_settings_value(runtime, settings_store, 'ollama_endpoint')
    endpoint_changed = (
        'ollama_endpoint' in changes
        and changes['ollama_endpoint'] != current_endpoint
    )
    model_changed = (
        'ollama_model' in changes
        and bool(changes.get('ollama_model'))
        and changes['ollama_model'] != current_model
        and config['model_editable']
        and runtime is not None
    )

    if "max_response_tokens" in changes:
        try:
            tokens = int(changes["max_response_tokens"])
        except (TypeError, ValueError):
            return error("Limit tokenów odpowiedzi musi być liczbą całkowitą.")
        if not 0 <= tokens <= 131072:
            return error("Limit tokenów odpowiedzi musi być liczbą 0..131072.")
        changes = dict(changes, max_response_tokens=tokens)

    if "max_tool_calls" in changes:
        try:
            calls = int(changes["max_tool_calls"])
        except (TypeError, ValueError):
            return error("Limit wywołań narzędzi musi być liczbą całkowitą.")
        if isinstance(changes["max_tool_calls"], bool) or not 1 <= calls <= 1000:
            return error("Limit wywołań narzędzi musi być liczbą 1..1000.")
        changes = dict(changes, max_tool_calls=calls)

    if "tool_char_limit" in changes:
        try:
            chars = int(changes["tool_char_limit"])
        except (TypeError, ValueError):
            return error("Limit znaków wyników narzędzi musi być liczbą całkowitą.")
        if isinstance(changes["tool_char_limit"], bool) or not 500 <= chars <= 100000:
            return error("Limit znaków wyników narzędzi musi być liczbą 500..100000.")
        changes = dict(changes, tool_char_limit=chars)

    if "crop_locator" in changes and changes["crop_locator"] not in CROP_LOCATORS:
        return error("Lokalizator wycinania musi być jednym z: auto, model, detector.")

    for key, label in (
        ("response_timeout", "Timeout odpowiedzi"),
        ("stream_idle_timeout", "Timeout ciszy strumienia"),
        ("tool_timeout", "Timeout narzędzia"),
    ):
        if key not in changes:
            continue
        try:
            value = float(changes[key])
        except (TypeError, ValueError):
            return error(f"{label} musi być liczbą.")
        if not 0 < value <= 86400:
            return error(f"{label} musi być liczbą większą od 0 (maks. 86400 s).")
        changes = dict(changes, **{key: value})

    if "allowed_directories" in changes:
        if os.environ.get("NLP_ALLOWED_DIRS"):
            return error(
                "Katalogi robocze są ustawione przez NLP_ALLOWED_DIRS. "
                "Zmień zmienną środowiskową i uruchom aplikację ponownie."
            )
        raw_directories = changes["allowed_directories"]
        if not isinstance(raw_directories, list):
            return error("Lista katalogów roboczych musi być tablicą ścieżek.")
        runtime_config = getattr(state.runtime, "config", None)
        base = getattr(runtime_config, "workspace", None) or Path.cwd()
        resolved_directories: list[str] = []
        for item in raw_directories:
            if not isinstance(item, str) or not item.strip():
                return error("Każdy katalog roboczy musi być niepustą ścieżką.")
            path = Path(item).expanduser()
            if not path.is_absolute():
                path = base / path
            try:
                resolved = path.resolve(strict=True)
            except OSError:
                return error(f"Katalog nie istnieje: {item}")
            if not resolved.is_dir():
                return error(f"Ścieżka nie jest katalogiem: {item}")
            text = str(resolved)
            if text not in resolved_directories:
                resolved_directories.append(text)
        changes = dict(changes, allowed_directories=resolved_directories)

    if "reasoning" in changes:
        val = changes["reasoning"]
        if not isinstance(val, str):
            return error("Rozumowanie musi być tekstem (np. 'low', 'medium', 'high').")
        val = val.strip()
        if len(val) > 64:
            return error("Rozumowanie jest za długie.")
        changes = dict(changes, reasoning=val)

    if "outside_read_policy" in changes:
        if os.environ.get("NLP_OUTSIDE_READ_POLICY"):
            return error(
                "Polityka odczytu poza workspace jest ustawiona przez "
                "NLP_OUTSIDE_READ_POLICY."
            )
        policy = normalize_policy(changes["outside_read_policy"])
        if policy is None:
            return error("Polityka odczytu musi być allow, ask lub deny.")
        changes = dict(changes, outside_read_policy=policy)

    if "wake_word_model" in changes:
        if not isinstance(changes["wake_word_model"], str) or not changes["wake_word_model"].strip():
            return error("Nazwa lub ścieżka modelu wake word nie może być pusta.")
        changes = dict(changes, wake_word_model=changes["wake_word_model"].strip())

    if "wake_word_threshold" in changes:
        try:
            threshold = float(changes["wake_word_threshold"])
        except (TypeError, ValueError):
            return error("Próg wake word musi być liczbą z zakresu 0.05..0.99.")
        if isinstance(changes["wake_word_threshold"], bool) or not 0.05 <= threshold <= 0.99:
            return error("Próg wake word musi być liczbą z zakresu 0.05..0.99.")
        changes = dict(changes, wake_word_threshold=threshold)

    if "stt_silence_timeout" in changes:
        try:
            silence_timeout = float(changes["stt_silence_timeout"])
        except (TypeError, ValueError):
            return error("Timeout ciszy STT musi być liczbą z zakresu 0.3..10.0 s.")
        if isinstance(changes["stt_silence_timeout"], bool) or not 0.3 <= silence_timeout <= 10.0:
            return error("Timeout ciszy STT musi być liczbą z zakresu 0.3..10.0 s.")
        changes = dict(changes, stt_silence_timeout=silence_timeout)

    if "stt_max_seconds" in changes:
        try:
            max_seconds = int(changes["stt_max_seconds"])
        except (TypeError, ValueError):
            return error("Maksymalny czas nagrania musi być liczbą całkowitą (5..300 s).")
        if isinstance(changes["stt_max_seconds"], bool) or not 5 <= max_seconds <= 300:
            return error("Maksymalny czas nagrania musi być liczbą całkowitą (5..300 s).")
        changes = dict(changes, stt_max_seconds=max_seconds)

    candidate_provider = None
    provider = runtime.provider if runtime is not None else None
    if provider is not None and (endpoint_changed or model_changed):
        factory = getattr(runtime, 'provider_factory', None)
        if endpoint_changed and factory is not None:
            candidate_settings = dict(stored_settings, **changes)
            try:
                candidate_provider = factory(candidate_settings)
            except Exception as exc:
                Logger.printWarning(
                    f'Nie można utworzyć providera dla zmienionego endpointu ({type(exc).__name__}).'
                )
                return error('Provider modelu jest niedostępny.', 502)
            provider = candidate_provider
        # Model może nie być obecny na liście serwera (np. serwer zwraca variant
        # `model:UD-IQ2_XXS`) — promujemy wpis, a nie odrzucamy.
        try:
            names = get_model_names(provider.GetModels())
        except Exception as exc:
            Logger.printWarning(
                f'Nie można pobrać listy modeli ({type(exc).__name__}) - zapisuję mimo wszystko.'
            )
            names = None
        if names is not None and model_changed and changes['ollama_model'] not in names:
            Logger.printWarning(
                f'Wybrany model {changes["ollama_model"]!r} nie jest obecny na liście serwera - zapisuję mimo wszystko.'
            )

    settings = settings_store.update(changes)
    if "allowed_directories" in changes or "outside_read_policy" in changes:
        handle = _runtime_tool_handle(request)
        if handle is not None:
            runtime_config = getattr(state.runtime, "config", None)
            workspace = getattr(runtime_config, "workspace", None) or Path.cwd()
            directories = [workspace] + [
                Path(item) for item in settings.get("allowed_directories", [])
            ]
            handle.configure_security(
                allowed_directories=directories,
                primary_root=workspace,
                outside_read_policy=settings.get("outside_read_policy", "ask"),
            )
    if (
        api_key_raw is not None
        or any(
            key in changes
            for key in (
                "ollama_endpoint",
                "ollama_model",
                "system_prompt",
                "max_response_tokens",
                "response_timeout",
                "stream_idle_timeout",
                "tool_timeout",
                "max_tool_calls",
                "tool_char_limit",
                "crop_locator",
                "reasoning",
            )
        )
    ):
        sessions.clear()
        _runs(state).clear()
        if state.interaction_broker is not None:
            state.interaction_broker.cancel_all_pending()
            state.interaction_broker.clear_session_allows()
    if endpoint_changed or model_changed or api_key_raw is not None:
        runtime = getattr(state, "runtime", None)
        if runtime is not None and callable(getattr(runtime, "provider_factory", None)):
            try:
                runtime.provider = (
                    candidate_provider
                    if candidate_provider is not None
                    else runtime.provider_factory(settings)
                )
            except Exception as exc:
                Logger.printWarning(f"Nie udało się odświeżyć providera po zmianie ustawień: {exc}")
        # Warmup startuje synchronicznie - oznaczmy 'w ładowaniu' PRZED
        # wyrazeniem wątku, żeby GUI nie musiało czekać na przyjazd wątku.
        warmup_state = getattr(state, 'warmup_state', None)
        if warmup_state is None:
            warmup_state = {'loading': False, 'model': ''}
            try:
                state.warmup_state = warmup_state
            except Exception:
                pass
        try:
            warmup_state['loading'] = True
            warmup_state['model'] = (
                str(changes.get('ollama_model', '') or changes.get('ollama_endpoint', '') or '')
                if (model_changed or endpoint_changed) else ''
            )
        except Exception:
            pass
        threading.Thread(target=warmup_model, args=(request,), daemon=True).start()
    run_cleanup(request)
    wake_word = getattr(state, "wake_word", None)
    if wake_word is not None and any(
        key in changes
        for key in (
            "wake_word_model",
            "wake_word_threshold",
            "stt_silence_timeout",
            "stt_max_seconds",
            "stt_input_device",
        )
    ):
        _apply_wake_word_settings(state)
    if "wake_word_enabled" in changes and state.audio_enabled and wake_word is not None:
        if bool(changes["wake_word_enabled"]):
            _apply_wake_word_settings(state)
            try:
                wake_word.start()
            except WakeWordDependencyError as exc:
                settings = settings_store.update({"wake_word_enabled": False})
                return error(str(exc), 503, "wake_word_dependency_missing")
            except WakeWordError as exc:
                settings = settings_store.update({"wake_word_enabled": False})
                return error(str(exc), 500, "wake_word_error")
        else:
            wake_word.stop()
    return public_settings(settings, request)


def _setup_service(state):
    runtime = getattr(state, "runtime", None)
    service = getattr(runtime, "setup_service", None) if runtime is not None else None
    if service is None:
        service = getattr(state, "setup_service", None)
    if service is None:
        from core.ModelSetup import ModelSetupService

        cfg = getattr(runtime, "config", None) if runtime is not None else None
        data_dir = getattr(cfg, "data_dir", None)
        if data_dir is None:
            data_dir = state.settings_store.path.parent
        service = ModelSetupService(data_dir=data_dir)
        try:
            state.setup_service = service
        except Exception:
            pass
    return service


def _refresh_runtime_provider(state, updated_settings: dict) -> None:
    sessions = getattr(state, "sessions", None)
    if isinstance(sessions, dict):
        sessions.clear()
    _runs(state).clear()
    runtime = getattr(state, "runtime", None)
    if runtime is None:
        return
    runtime.provider_warning = None
    factory = getattr(runtime, "provider_factory", None)
    if callable(factory):
        try:
            runtime.provider = factory(updated_settings)
        except Exception as exc:
            Logger.printWarning(f"Nie udało się odświeżyć providera po konfiguracji modelu: {exc}")


def _effective_provider_endpoint(state) -> str:
    runtime = getattr(state, "runtime", None)
    if runtime is not None and not model_configuration(state)["endpoint_editable"]:
        cfg = getattr(runtime, "config", None)
        if cfg is not None:
            return str(getattr(cfg, "endpoint", "") or "").strip()
    provider = getattr(runtime, "provider", None) if runtime is not None else None
    base_url = getattr(provider, "base_url", None)
    if isinstance(base_url, str) and base_url.strip():
        return base_url.strip()
    return str(state.settings_store.get().get("ollama_endpoint", "") or "").strip()


def _is_endpoint_reachable(endpoint: str) -> bool:
    parsed = urlsplit(endpoint)
    host = parsed.hostname
    if not host:
        return False
    if host.lower() == "localhost":
        host = "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    timeout = 0.4 if host in ("127.0.0.1", "::1") else 2.0
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@router.get("/api/setup/ping")
def get_setup_ping(request: Request = None):
    state = _state(request)
    return {"reachable": _is_endpoint_reachable(_effective_provider_endpoint(state))}


@router.get("/api/setup/status")
def get_setup_status(request: Request = None):
    state = _state(request)
    cfg = model_configuration(state)
    locked = (not cfg["model_editable"]) or (not cfg["endpoint_editable"])
    service = _setup_service(state)
    status = service.get_status(state.settings_store.get(), locked=locked)
    runtime = getattr(state, "runtime", None)
    has_key_fn = getattr(runtime, "has_api_key", None) if runtime is not None else None
    status["has_api_key"] = (
        bool(has_key_fn())
        if callable(has_key_fn)
        else bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OLLAMA_API_KEY"))
    )
    return status


@router.post("/api/setup/api-key")
def post_setup_api_key(req: SetupApiKeyRequest, request: Request = None):
    state = _state(request)
    runtime = getattr(state, "runtime", None)
    set_key = getattr(runtime, "set_api_key", None) if runtime is not None else None
    if callable(set_key):
        set_key(req.api_key)
    if runtime is not None:
        _refresh_runtime_provider(state, state.settings_store.get())
    has_key_fn = getattr(runtime, "has_api_key", None) if runtime is not None else None
    return {"ok": True, "has_api_key": bool(has_key_fn()) if callable(has_key_fn) else False}


@router.post("/api/setup/engine")
def post_setup_engine(req: SetupEngineRequest, request: Request = None):
    state = _state(request)
    cfg = model_configuration(state)
    if not cfg["model_editable"] or not cfg["endpoint_editable"]:
        return error(cfg["model_reason"] or cfg["endpoint_reason"] or "Konfiguracja modelu jest zablokowana.", 409)
    service = _setup_service(state)
    engine_norm = (req.engine or "").strip().lower()
    action_norm = (req.action or "select").strip().lower()
    if engine_norm == "ollama" and action_norm == "install":
        try:
            task = service.start_background_ollama_install(confirmed=req.confirmed)
            return {"ok": True, "engine": "ollama", "background": True, "task": task}
        except ValueError as exc:
            return error(str(exc), 400)
        except RuntimeError as exc:
            return error(str(exc), 409)
    try:
        endpoint = state.settings_store.get().get("ollama_endpoint", "http://127.0.0.1:11434/v1")
        result = service.handle_engine_action(
            req.engine,
            req.action,
            confirmed=req.confirmed,
            settings_store=state.settings_store,
            endpoint=endpoint,
        )
    except ValueError as exc:
        return error(str(exc), 400)
    except Exception as exc:
        return error(str(exc), 500)
    if engine_norm == "ollama" and action_norm == "start" and result.get("ok"):
        _refresh_runtime_provider(state, state.settings_store.get())
    return result


@router.post("/api/setup/models/install")
def post_setup_model_install(req: SetupInstallRequest, request: Request = None):
    state = _state(request)
    cfg = model_configuration(state)
    if not cfg["model_editable"] or not cfg["endpoint_editable"]:
        return error(cfg["model_reason"] or cfg["endpoint_reason"] or "Konfiguracja modelu jest zablokowana.", 409)
    service = _setup_service(state)
    try:
        task = service.start_background_install(
            req.engine,
            req.model_id,
            state.settings_store,
            confirmed=req.confirmed,
            on_complete=lambda updated: _refresh_runtime_provider(state, updated),
        )
        return {"ok": True, "task": task}
    except ValueError as exc:
        return error(str(exc), 400)
    except RuntimeError as exc:
        return error(str(exc), 409)


@router.post("/api/setup/models/cancel")
def post_setup_model_cancel(request: Request = None):
    state = _state(request)
    service = _setup_service(state)
    return {"cancelled": service.cancel_install()}


def _capability_map(handler, method, label, names, preferred=None):
    getter = getattr(handler, method, None) if handler is not None else None
    if not callable(getter):
        return {}
    try:
        value = getter(names, preferred) if preferred is not None else getter(names)
    except TypeError:
        value = getter(names)
    except Exception as exc:
        Logger.printWarning(
            f'Nie można ustalić {label} dla modeli ({type(exc).__name__}).'
        )
        return {}
    return value if isinstance(value, dict) else {}


def _reasoning_levels(handler, model: str = "") -> list:
    """Poziomy rozumowania obsługiwane przez bieżący model (lista poziomów).

    `model` to hint (aktualnie wybrany model): GetThinking() jest powiazany
    z handler.model i zwraca None, gdy provider nie ma jeszcze ustawionego
    modelu (świeży start, przed warmupem/chatem). Wtedy probujemy bezpośrednio
    przez get_info_cache(model), żeby pasek reasoning dostawał prawdziwą
    drabinę poziomów zamiast pustej listy.
    """
    if handler is None:
        return []
    getter = getattr(handler, "GetThinking", None)
    info = None
    if callable(getter):
        try:
            info = getter()
        except Exception:
            info = None
    if not isinstance(info, dict) or not info:
        probe = getattr(handler, "get_info_cache", None)
        target = model or str(getattr(handler, "model", "") or "")
        if callable(probe) and target:
            try:
                info = probe(target)
            except Exception:
                info = None
        # get_info_cache oddaje pełne metadane modelu - poziomy rozumowania
        # siedzą w zagnieżdżonym słowniku 'thinking' (tak samo jak w GetThinking).
        if isinstance(info, dict) and "thinking" in info:
            info = info.get("thinking")
    values: list[str] = []
    supported = False
    if isinstance(info, dict):
        raw = info.get("values")
        if isinstance(raw, (list, tuple)):
            values = [str(v) for v in raw if v is not None and str(v).strip()]
        if "supported" in info:
            supported = bool(info.get("supported"))
        else:
            enabled = info.get("enabled")
            supported = bool(enabled) if enabled is not None else False
    if values:
        return values
    # Model supports thinking but does not list levels - give a sensible ladder.
    if supported:
        return ["low", "medium", "high"]
    return []


def _apply_reasoning(handler, reasoning: str) -> None:
    """Aplikuje wybrany poziom rozumowania na handlerze (gdy go obsługuje)."""
    setter = getattr(handler, "SetThinking", None) if handler is not None else None
    if not callable(setter):
        return
    try:
        setter(str(reasoning or "").strip() or None)
    except Exception as exc:
        Logger.printWarning(f"Nie można ustawić rozumowania ({type(exc).__name__}).")


@router.get("/api/models")
def get_models(request: Request = None):
    state = _state(request)
    settings_store = state.settings_store
    try:
        handler = state.runtime.provider
        names = get_model_names(handler.GetModels())
    except Exception:
        return error('Provider modelu jest niedostępny.', 502)
    locked_model = (
        state.runtime.config.model
        if state.runtime is not None and not model_configuration(state)['model_editable']
        else ''
    )
    configured = locked_model or settings_store.get().get('ollama_model', '') or ''
    if not configured and state.runtime is not None:
        cfg = getattr(state.runtime, 'config', None)
        configured = cfg.model if cfg is not None else ''
    current = configured or (names[0] if names else '')
    vision_map = {}
    thinking_map = {}
    tools_map = {}
    # Zapisane metadane - każdemu modelowi przypisujemy ostatnie znane
    # fakty; po odświeżeniu załadowanego modelu aktualizujemy tylko jego
    # entry, reszta trwa jak wypadło. Nie kasujemy niczego - tylko aktualizujemy.
    stored_raw = settings_store.get().get('model_capabilities') or {}
    stored = (
        {str(name): entry for name, entry in stored_raw.items() if isinstance(entry, dict)}
        if isinstance(stored_raw, dict)
        else {}
    )

    if names:
        preferred = (
            current
            if current
            and current in names
            else getattr(handler, 'model', None) or ''
        )
        # Świeży probe tylko dla aktualnego modelu.
        raw_vision = _capability_map(handler, 'GetVisionMap', 'vision', names, preferred=preferred)
        raw_thinking = _capability_map(handler, 'GetThinkingMap', 'thinking', names, preferred=preferred)
        raw_tools = _capability_map(handler, 'GetToolsMap', 'tools', names, preferred=preferred)
        for name in names:
            entry = stored.get(name, {})
            # Świeży probe wygrywa; brak danych z proby - zapisana meta.
            if raw_vision.get(name) is not None:
                vision_map[name] = raw_vision[name]
            elif entry.get('vision') is not None:
                vision_map[name] = bool(entry['vision'])
            if raw_thinking.get(name) is not None:
                thinking_map[name] = raw_thinking[name]
            elif entry.get('thinking') is not None:
                thinking_map[name] = bool(entry['thinking'])
            if raw_tools.get(name) is not None:
                tools_map[name] = raw_tools[name]
            elif entry.get('tools') is not None:
                tools_map[name] = bool(entry['tools'])

    # Zapisane metadane dla modeli niewidocznych na liście (np. inne nazwy
    # serwera, custom nazwy) zostawiamy nienaruszone.
    capability_map = {}
    for name, entry in stored.items():
        caps = {}
        for key in ('vision', 'thinking', 'tools'):
            if isinstance(entry.get(key), bool):
                caps[key] = entry[key]
        saved_levels = entry.get('reasoning_levels')
        if isinstance(saved_levels, list):
            clean_levels = [str(v).strip() for v in saved_levels if str(v).strip()]
            if clean_levels:
                caps['reasoning_levels'] = clean_levels
        if caps:
            capability_map[name] = caps
    if names:
        for name in names:
            entry = {}
            for key, cap in (
                ('vision', vision_map.get(name)),
                ('thinking', thinking_map.get(name)),
                ('tools', tools_map.get(name)),
            ):
                if cap is not None:
                    entry[key] = bool(cap)
            if entry:
                capable_type = capability_map.get(name, {})
                # Merge: znany nowy wynik proby nadpisze starą wartość w zapisanym razie
                merged = {**capable_type, **entry}
                if merged:
                    capability_map[name] = merged
    # Poziomy rozumowania aktywnego modelu: na żywo z proby serwera, a gdy
    # probe zawiedzie (śpiący model, timeout) - z metadanych zapisanych w
    # settings.json. Dzięki temu /api/models nie oddaje pustej listy poziomów,
    # którą frontend myliłby z pełną domyślną drabiną (mylne wartości paska).
    live_levels = _reasoning_levels(handler, current)
    if not live_levels and current:
        saved_live = (stored.get(current) or {}).get('reasoning_levels')
        if isinstance(saved_live, list):
            live_levels = [str(v).strip() for v in saved_live if str(v).strip()]
    if live_levels and current:
        entry = dict(capability_map.get(current) or {})
        entry['reasoning_levels'] = live_levels
        capability_map[current] = entry
    # Zapis metadanych capability (vision/thinking/tools/reasoning_levels) do
    # settings.json - GUI i ponowny start mogą je pokazywać bez re-probat.
    try:
        stored = settings_store.get().get('model_capabilities') or {}
        if stored != capability_map:
            settings_store.update({'model_capabilities': capability_map})
    except Exception as exc:
        Logger.printWarning(
            f'Nie można zapisać metadanych capability do settings.json ({type(exc).__name__}).'
        )

    vision = vision_map.get(current) if current else None
    return {
        'models': names,
        'current': current,
        'model_configuration': model_configuration(state),
        'current_vision': vision,
        'vision_by_model': vision_map,
        'thinking_by_model': thinking_map,
        'tools_by_model': tools_map,
        'reasoning_levels': live_levels,
    }


@router.get("/api/warmup/status")
def get_warmup_status(request: Request = None):
    state = _state(request)
    warmup_state = getattr(state, 'warmup_state', None) or {}
    return {'loading': bool(warmup_state.get('loading')), 'model': warmup_state.get('model', '')}


# Endpointy czatów i wiadomości
@router.get("/api/chats")
def list_chats(request: Request = None):
    state = _state(request)
    store = state.store
    summaries = store.list()
    return _decorate_chat_summaries(summaries, state)


def _decorate_chat_summaries(summaries: list[dict], state) -> list[dict]:
    """Dodaje flagi `generating`/`pending` do podsumowań czatów (GUI multi-chat)."""

    runs = _runs(state)
    broker = state.interaction_broker
    try:
        pending = broker.pending_overview() if broker is not None else {}
    except Exception:
        pending = {}
    decorated = []
    for chat in summaries:
        chat_id = chat.get("id")
        entry = dict(chat)
        entry["generating"] = bool(runs.get(chat_id))
        interaction = pending.get(chat_id)
        entry["pending"] = interaction["kind"] if interaction else None
        decorated.append(entry)
    return decorated


@router.post("/api/chats/{chat_id}/read")
def mark_chat_read(chat_id: str, request: Request = None):
    """Oznacza czat jako przeczytany (kasuje nieprzeczytaną kropkę w GUI)."""

    state = _state(request)
    store = state.store
    try:
        chat = store.mark_read(chat_id)
    except KeyError:
        return error("Nie znaleziono czatu.", 404)
    return {"ok": True, "read_at": chat.get("read_at", "")}


@router.get("/api/chats/{chat_id}/pending")
def get_pending_interactions(chat_id: str, request: Request = None):
    """Zgoda/pytania, które wciąż czekają na decyzję w tym czacie.

    GUI używa tego przy otwieraniu czatu generującego w tle, żeby modal zgody
    wrócił nawet wtedy, gdy użytkownik przełączył się na inny czat.
    """

    state = _state(request)
    store = state.store
    broker = state.interaction_broker
    try:
        store.get(chat_id)
    except KeyError:
        return error("Nie znaleziono czatu.", 404)
    if broker is None:
        return {"pending": []}
    return {"pending": broker.pending_events_for_chat(chat_id)}


@router.get("/api/chats/{chat_id}")
def get_chat(chat_id: str, request: Request = None):
    state = _state(request)
    store = state.store
    try:
        return store.get(chat_id)
    except KeyError:
        return error("Nie znaleziono czatu.", 404)


@router.get("/api/chats/{chat_id}/export")
def export_chat(chat_id: str, format: str = "md", request: Request = None):
    state = _state(request)
    store = state.store
    attachment_store = state.attachment_store
    try:
        exported = store.export_chat(
            chat_id, format, attachment_store=attachment_store
        )
    except ValueError as exc:
        return error(str(exc), 400, "invalid_format")
    except KeyError:
        return error("Nie znaleziono czatu.", 404)
    return Response(
        content=exported.content.encode("utf-8"),
        media_type=exported.media_type,
        headers={
            "Content-Disposition": (
                f'attachment; filename="{exported.filename}"; '
                f"filename*=UTF-8''{quote(exported.filename)}"
            ),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


@router.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, request: Request = None):
    state = _state(request)
    store = state.store
    attachment_store = state.attachment_store
    sessions = state.sessions
    try:
        if not store.delete(chat_id):
            return error("Nie znaleziono czatu.", 404)
    except KeyError:
        return error("Nie znaleziono czatu.", 404)
    sessions.pop(chat_id, None)
    attachment_store.delete_for_chat(chat_id)
    broker = state.interaction_broker
    if broker is not None:
        broker.cancel_chat(chat_id)
        broker.forget_chat(chat_id)
    return {"ok": True}


# Załączniki: upload jako oczekujący, przypisanie do czatu dopiero w POST /api/chat
@router.post("/api/attachments")
def upload_attachment(file: UploadFile = File(...), request: Request = None):
    state = _state(request)
    attachment_store = state.attachment_store
    # czytamy o bajt więcej niż limit - wystarczy, żeby wykryć za duży plik
    data = file.file.read(Attachments.MAX_BYTES + 1)
    try:
        attachment = attachment_store.save(data, name=file.filename or "")
    except AttachmentError as exc:
        return attachment_error(exc)
    return public_attachment(attachment)


@router.delete("/api/attachments/{attachment_id}")
def delete_pending_attachment(attachment_id: str, request: Request = None):
    state = _state(request)
    attachment_store = state.attachment_store
    try:
        if not attachment_store.delete(None, attachment_id):
            return error("Nie znaleziono załącznika.", 404, "not_found")
    except AttachmentError as exc:
        return attachment_error(exc)
    return {"ok": True}


@router.get("/api/chats/{chat_id}/attachments/{attachment_id}")
def get_attachment(chat_id: str, attachment_id: str, request: Request = None):
    state = _state(request)
    attachment_store = state.attachment_store
    try:
        attachment = attachment_store.get(chat_id, attachment_id)
        data = attachment_store.read_bytes(chat_id, attachment_id)
    except AttachmentError as exc:
        return attachment_error(exc)
    return Response(
        content=data,
        media_type=attachment.mime,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": "inline",
            "Cache-Control": "private, max-age=86400",
        },
    )


def check_attachments(chat_id: str | None, attachment_ids: list[str], request: Request = None) -> None:
    state = _state(request)
    attachment_store = state.attachment_store
    # Sprawdza wszystkie ID przed bind(), żeby błąd nie zostawił części przypisanej do czatu
    for attachment_id in attachment_ids:
        if chat_id is not None:
            try:
                attachment_store.get(chat_id, attachment_id)
                continue
            except AttachmentError:
                pass
        attachment_store.get(None, attachment_id)


# Strumieniowanie odpowiedzi agenta (NDJSON)
@router.post("/api/chat")
def chat(request: ChatRequest, http_request: Request = None):
    state = _state(http_request)
    store = state.store
    attachment_store = state.attachment_store
    runs = _runs(state)
    message = request.message.strip()
    attachment_ids = list(dict.fromkeys(request.attachments))
    chat_id = request.chat_id
    retry = bool(request.retry)
    if retry and not chat_id:
        return error("Ponowienie wymaga istniejącego czatu.", 400, "retry_unavailable")

    try:
        if chat_id:
            store.get(chat_id)
        if retry:
            # Unieważnij ewentualny stary generator, zanim usuniemy <stopped/>.
            runs[chat_id] = uuid.uuid4().hex
            try:
                rewound = store.rewind_for_retry(chat_id)
            except ValueError as exc:
                return error(str(exc), 409, "retry_unavailable")
            message = str(rewound["content"]).strip()
            attachment_ids = list(dict.fromkeys(rewound["attachments"]))
            # Nowa sesja wczyta historię bez usuniętej, przerwanej odpowiedzi.
            state.sessions.pop(chat_id, None)
        if not message and not attachment_ids:
            return error("Wiadomość jest pusta.")
        if len(attachment_ids) > Attachments.MAX_PER_MESSAGE:
            return error(
                f"Za dużo załączników (maks. {Attachments.MAX_PER_MESSAGE}).",
                400,
                "too_many",
            )
        check_attachments(chat_id, attachment_ids, http_request)
        created = not chat_id
        if created:
            chat_id = store.create()["id"]
        bound = attachment_store.bind(attachment_ids, chat_id)
        # sprzątanie po bind(), żeby cleanup_pending nie usunął sprawdzonych już załączników
        if created:
            run_cleanup(http_request)
    except KeyError:
        return error("Nie znaleziono czatu.", 404)
    except AttachmentError as exc:
        return attachment_error(exc)
    append_user = not retry
    run_token = uuid.uuid4().hex
    runs[chat_id] = run_token

    try:
        agent = get_agent(chat_id, http_request)
    except RuntimeError as exc:
        Logger.printWarning(f'Nie można przygotować modelu dla nowej sesji: {exc}')
        return error(str(exc), 502)
    # #51: pre-flight capability 'vision' PRZED zapisaniem message w history - model
    # bez vision nie może dostać obrazu jako plain text (defence-in-depth: identyczny
    # gate jest tez w AgentAdapter.OllamaAgent.stream()).
    if attachment_ids and agent_vision_support(agent) is False:
        Logger.printWarning("Model bez capability 'vision' - wysyłka obrazu zablokowana.")
        return error(
            "Wybrany model nie obsługuje analizy obrazów (capability 'vision'). "
            "Zmień model w ustawieniach albo usuń załączniki.",
            415,
            "vision_unsupported",
        )

    if append_user:
        # Zapis wiadomości usera OD RAZU, a nie w leniwym generatorze strumienia
        # (events()): klient, który rozłączy się lub przeładuje stronę zanim
        # strumień zacznie się czytać, nie może tracić wiadomości z historii.
        try:
            store.append(chat_id, "user", message, attachments=[a.id for a in bound])
        except KeyError:
            return error("Nie znaleziono czatu.", 404)

    run_id = uuid.uuid4().hex
    flow = getattr(agent, "flow", None)
    if flow is not None:
        flow.run_id = run_id
        flow._run_id_preassigned = True

    broker = state.interaction_broker

    def tool_metadata(event_type, event, collected):
        name = event.get("tool")
        if not name:
            return
        fields = {
            "name": name,
            "source": event.get("source") or "builtin",
            "server": event.get("server"),
            "risk": list(event.get("risk") or []),
            "status": "running" if event_type == "tool_start" else event.get("status", "ok"),
        }
        if event.get("code"):
            fields["code"] = event["code"]
        if event.get("result") is not None:
            # #3: fragment wyjścia narzędzia - GUI pokazuje go w podglądzie
            # pigułki (także po przeładowaniu historii z metadanych wiadomości).
            fields["result"] = str(event["result"])[:8000]
        if event.get("attachments"):
            # #70: obrazy utworzone przez narzędzie - tylko ID i metadane do wyświetlenia
            # (GUI pobiera je z /api/chats/{chat_id}/attachments/{id}), bez ścieżek.
            fields["attachments"] = [
                {key: item.get(key) for key in ("id", "name", "mime_type", "width", "height")}
                for item in event["attachments"]
                if isinstance(item, dict) and item.get("id")
            ]
        if event_type == "tool_start":
            collected.append(fields)
            return
        for item in reversed(collected):
            if item.get("name") == name and item.get("status") == "running":
                item.update(fields)
                return
        collected.append(fields)

    async def events():
        yield json.dumps({"type": "chat_id", "id": chat_id}) + "\n"

        def _ctx_payload() -> dict | None:
            # Incremental kontekst: suma tokenów historii (system + rozmowa),
            # a nie tylko prompt ostatniego wywołania.
            flow = getattr(agent, "flow", None)
            if flow is None:
                return None
            total = int(getattr(flow, "num_ctx", 0) or 0)
            if total <= 0:
                return None
            try:
                hist = list(getattr(flow, "context", []) or [])
                used = int(Contx.ContextHandle.HistoryTokens(hist)) if hist else 0
            except Exception:
                used = 0
            if not used:
                last = getattr(flow, "last_prompt_tokens", None)
                if last:
                    used = int(last)
            if not used:
                return None
            return {"type": "ctx", "used": int(used), "total": int(total)}

        initial_ctx = _ctx_payload()
        if initial_ctx:
            yield json.dumps(initial_ctx, ensure_ascii=False) + "\n"

        reply: list[str] = []
        thinking: list[str] = []
        # #3: chronologiczne bloki - GUI renderuje myślenie/odpowiedź/narzędzia
        # w kolejności, w jakiej zdarzenia płyną ze strumienia.
        segments: list[dict] = []

        def _segment(kind: str) -> dict:
            if segments and segments[-1]["kind"] == kind:
                return segments[-1]
            segment: dict = {"kind": kind}
            if kind == "tools":
                segment["tools"] = []
            else:
                segment["text"] = ""
            segments.append(segment)
            return segment

        completed = False
        hard_timeout = False
        end_reason = None
        interrupted = False
        last_event_at = time.monotonic()
        runtime_config = getattr(state.runtime, "config", None)
        # Watchdog GUI jest ostatnią linią obrony dla agentów, które nie kończą
        # generatora (np. zawieszony provider). Heartbeaty zgód/pytań liczą się
        # jako aktywność, więc oczekiwanie na decyzję użytkownika nie jest cięte.
        idle_limit = max(
            0.05, float(getattr(runtime_config, "stream_idle_timeout", 30) or 30)
        )
        tool_limit = max(
            0.05, float(getattr(runtime_config, "tool_timeout", 10) or 10)
        )
        hard_idle_limit = max(idle_limit, tool_limit) + 0.25

        stream = agent.stream(message, bound) if bound else agent.stream(message)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        sentinel = object()
        stop_emitting = threading.Event()

        def emit(item) -> None:
            if stop_emitting.is_set():
                return
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass

        def worker() -> None:
            try:
                for event in stream:
                    emit(event)
            except Exception:
                Logger.printError("Provider modelu zgłosił błąd.")
                emit({"type": "error", "message": "Błąd modelu."})
            finally:
                emit(sentinel)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    disconnected = False
                    if http_request is not None:
                        try:
                            disconnected = await http_request.is_disconnected()
                        except Exception:
                            disconnected = False
                    if disconnected:
                        if broker is not None:
                            broker.cancel_run(run_id)
                        break
                    if time.monotonic() - last_event_at >= hard_idle_limit:
                        hard_timeout = True
                        if broker is not None:
                            broker.cancel_run(run_id)
                        break
                    continue

                if event is sentinel:
                    completed = True
                    break

                last_event_at = time.monotonic()
                if event["type"] == "thinking":
                    thinking.append(event["text"])
                    _segment("thinking")["text"] += event["text"]
                elif event["type"] == "token":
                    reply.append(event["text"])
                    _segment("answer")["text"] += event["text"]
                elif event["type"] == "answer_reset":
                    # The model described a tool call as text; discard that draft
                    # before the corrective tool_calls response.
                    reply.clear()
                    thinking.clear()
                    segments[:] = [s for s in segments if s["kind"] == "tools"]
                elif event["type"] in ("tool_start", "tool_result"):
                    tool_metadata(event["type"], event, _segment("tools")["tools"])
                elif event["type"] == "stream_end":
                    end_reason = event.get("reason") or "error"
                    interrupted = end_reason not in ("complete", "length")
                elif event["type"] == "error":
                    end_reason = end_reason or "error"
                    interrupted = True
                yield json.dumps(event, ensure_ascii=False) + "\n"
                _ctx_now = _ctx_payload()
                if _ctx_now:
                    yield json.dumps(_ctx_now, ensure_ascii=False) + "\n"

                if http_request is not None:
                    try:
                        if await http_request.is_disconnected():
                            if broker is not None:
                                broker.cancel_run(run_id)
                            break
                    except Exception:
                        pass

            # Kontekst: po pracy agenta prześlij użycie kontekstu (używane / całkowite).
            try:
                final_ctx = _ctx_payload()
                if final_ctx:
                    yield json.dumps(final_ctx, ensure_ascii=False) + "\n"
            except Exception:
                pass

            if completed:
                done_event = {"type": "done"}
                if end_reason and end_reason != "complete":
                    done_event["reason"] = end_reason
                yield json.dumps(done_event) + "\n"
            elif hard_timeout:
                timeout_message = (
                    "Przekroczono limit czasu oczekiwania na odpowiedź modelu. "
                    "Możesz wysłać kolejną wiadomość."
                )
                yield json.dumps(
                    {"type": "error", "message": timeout_message}, ensure_ascii=False
                ) + "\n"
                yield json.dumps({"type": "done", "reason": "timeout"}) + "\n"
                interrupted = True
                end_reason = "timeout"
        finally:
            stop_emitting.set()
            if not completed:
                if broker is not None:
                    broker.cancel_run(run_id)
                # The worker may still be unwinding after a client disconnect.
                # Drop the session so the next message cannot mutate it concurrently.
                if state.sessions.get(chat_id) is agent:
                    state.sessions.pop(chat_id, None)
            if flow is not None:
                flow._run_id_preassigned = False
            # Persist only if a retry/new run did not already take over this chat.
            # Bez tego stary generator po rozłączeniu mógł dopisać <stopped/>
            # już po tym, jak retry usunął przerwaną odpowiedź.
            current_run = runs.get(chat_id) == run_token
            try:
                flat_tools = [
                    item
                    for segment in segments
                    if segment["kind"] == "tools"
                    for item in segment["tools"]
                ]
                for item in flat_tools:
                    if item.get("status") == "running":
                        item["status"] = "error"
                if current_run and (reply or thinking or flat_tools or not completed):
                    text = "".join(reply)
                    if thinking and "< think>" not in text:
                        text = f"< think>{''.join(thinking)}< /think>\n{text}"
                    if not completed or interrupted:
                        text = f"{text}\n<stopped/>".strip()
                    store.append(
                        chat_id,
                        "assistant",
                        text,
                        tools=[dict(item) for item in flat_tools],
                        blocks=[dict(segment) for segment in segments],
                    )
            except KeyError:
                pass
            if current_run:
                runs.pop(chat_id, None)
            join_wait = 0.25 if hard_timeout else 2.0
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(thread.join, join_wait),
                    timeout=join_wait + 0.25,
                )
            except BaseException:
                pass

    return StreamingResponse(events(), media_type="application/x-ndjson")


# Narzędzia: publiczne metadane ryzyka/polityk i edycja allow/ask/deny
def _runtime_tool_handle(request: Request = None):
    state = _state(request)
    runtime = state.runtime
    return getattr(runtime, "tool_handle", None) if runtime is not None else None


def _resolve_status(code: str) -> tuple[int, str]:
    if code == "ok":
        return 200, "ok"
    if code == "not_found":
        return 404, "Nie znaleziono oczekującej interakcji."
    if code == "expired":
        return 410, "Oczekująca interakcja wygasła."
    if code == "already_resolved":
        return 409, "Ta interakcja została już rozstrzygnięta."
    if code == "cancelled":
        return 409, "Ta interakcja została anulowana."
    return 400, "Nieprawidłowa decyzja."


@router.get("/api/tools")
def list_tools(request: Request = None):
    state = _state(request)
    handle = _runtime_tool_handle(request)
    if handle is None:
        return error("Rejestr narzędzi jest niedostępny.", 503)
    runtime = state.runtime
    config = getattr(runtime, "config", None)
    directories = getattr(handle, "allowed_directories", ())
    if not directories:
        directories = tuple(getattr(config, "allowed_directories", ()) or ())
    return {
        "tools": handle.public_tools(),
        "risk_labels": list(RISK_LABELS),
        "risk_policy_defaults": dict(DEFAULT_RISK_POLICIES),
        "allowed_directories": [str(path) for path in directories],
        "workspace": str(
            getattr(handle, "primary_root", None)
            or getattr(config, "workspace", "")
            or ""
        ),
        "outside_read_policy": getattr(
            handle, "outside_read_policy", getattr(config, "outside_read_policy", "ask")
        ),
        "directories_locked": bool(os.environ.get("NLP_ALLOWED_DIRS")),
        "outside_read_locked": bool(os.environ.get("NLP_OUTSIDE_READ_POLICY")),
        "approval_timeout": getattr(config, "approval_timeout", 300),
    }


def _runtime_mcp_handle(request: Request = None):
    """Zwraca uchwyt MCP (istniejący nawet wtedy, gdy pliku jeszcze nie ma)."""

    state = _state(request)
    handle = getattr(state, "mcp_handle", None)
    if handle is not None:
        return handle
    runtime = state.runtime
    handle = getattr(runtime, "mcp_handle", None) if runtime is not None else None
    if handle is None and runtime is not None:
        clients = getattr(runtime, "mcp_clients", None) or []
        handle = clients[0] if clients else None
    return handle


def _mcp_unavailable():
    return error(
        "Obsługa MCP nie jest dostępna w tym procese (brak pakietu `mcp`, "
        "NLP_NO_MCP=1 lub --no-mcp). Zależności: pip install -r requirements-mcp.txt.",
        503,
        "mcp_unavailable",
    )


@router.get("/api/mcp/servers")
def list_mcp_servers(request: Request = None):
    """Lista serwerów MCP z pliku, stan połączenia i metainformacje konfiguracyjne."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    try:
        return {
            "servers": handle.config_status(),
            "file_error": handle.file_error(),
            "config": handle.config_summary(),
            "risk_labels": list(RISK_LABELS),
            "defaults": {
                "timeout_s": DEFAULT_MCP_TIMEOUT,
                "startup_timeout_s": DEFAULT_MCP_STARTUP_TIMEOUT,
            },
        }
    except Exception as exc:
        Logger.printWarning(f"Nie udało się wczytać konfiguracji MCP: {exc}")
        return error(str(exc), 500, "mcp_config_error")


@router.get("/api/mcp/servers/{server_name}")
def get_mcp_server(server_name: str, request: Request = None):
    """Wpis jednego serwera w postaci edytowalnej (wartości secretów puste)."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    try:
        entry = handle.read_entry(server_name)
    except Exception as exc:
        status = 404 if "Nie znaleziono" in str(exc) else 400
        return error(str(exc), status, "mcp_config_error")
    return {"server": {"name": server_name, **entry}}


@router.post("/api/mcp/servers")
def create_mcp_server(body: MCPServerRequest, request: Request = None):
    """Dodaje nowy wpis serwera MCP i natychmiast próbuje się z nim połączyć."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    name = body.name.strip()
    if not name:
        return error("Każdy serwer MCP musi mieć niepustą nazwę.", 400, "mcp_config_error")
    try:
        created = name not in read_servers_raw(handle.config_path)
        entry = handle.upsert_server(name, body.as_entry())
    except Exception as exc:
        return error(str(exc), 400, "mcp_config_error")
    return {
        "ok": True,
        "created": created,
        "server": {"name": name, **entry},
        "servers": handle.config_status(),
    }


@router.put("/api/mcp/servers/{server_name}")
def update_mcp_server(
    server_name: str, body: MCPServerRequest, request: Request = None
):
    """Nadpisuje konfigurację jednego serwera MCP i reconnect po zapisie."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    name = (body.name or "").strip() or server_name
    try:
        entry = handle.upsert_server(name, body.as_entry())
    except Exception as exc:
        return error(str(exc), 400, "mcp_config_error")
    return {
        "ok": True,
        "server": {"name": name, **entry},
        "servers": handle.config_status(),
    }


@router.delete("/api/mcp/servers/{server_name}")
def delete_mcp_server(server_name: str, request: Request = None):
    """Usuwa wpis z pliku, rozłącza transport i usuwa jego narzędzia z rejestru."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    try:
        removed = handle.remove_server(server_name)
    except Exception as exc:
        return error(str(exc), 400, "mcp_config_error")
    if not removed:
        return error(f"Nie znaleziono serwer MCP '{server_name}'.", 404)
    return {"ok": True, "servers": handle.config_status()}


@router.post("/api/mcp/servers/{server_name}/enabled")
def set_mcp_server_enabled(
    server_name: str, body: MCPToggleRequest, request: Request = None
):
    """Włącza/wyłącza serwer (zapis w pliku) i natychmiast (od)łącza transport."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    try:
        handle.set_enabled(server_name, bool(body.enabled))
    except Exception as exc:
        return error(str(exc), 400, "mcp_config_error")
    return {
        "ok": True,
        "enabled": bool(body.enabled),
        "servers": handle.config_status(),
    }


@router.post("/api/mcp/servers/{server_name}/action")
def mcp_server_action(
    server_name: str, body: MCPActionRequest, request: Request = None
):
    """Ręczny connect/disconnect/reload jednego lub wszystkich serwerów MCP."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    try:
        if body.action == "reload":
            result = handle.reload()
            return {"ok": True, **result, "servers": handle.config_status()}
        entry = handle._entry_for(server_name)
        wanted = True if body.action == "connect" else False
        handle._apply_server(server_name, dict(entry, enabled=wanted))
        return {"ok": True, "action": body.action, "servers": handle.config_status()}
    except Exception as exc:
        return error(str(exc), 400, "mcp_config_error")


@router.post("/api/mcp/servers/{server_name}/tools/policy")
def set_mcp_tool_policy(
    server_name: str, body: MCPToolPolicyRequest, request: Request = None
):
    """Zmienia bucket allow/deny/ask dla jednego zdalnego narzędzia MCP."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    try:
        handle.set_tool_policy(
            server_name,
            body.tool,
            allow=body.bucket == "allow",
            deny=body.bucket == "deny",
            ask=body.bucket == "ask",
        )
    except Exception as exc:
        return error(str(exc), 400, "mcp_config_error")
    return {"ok": True, "servers": handle.config_status()}


@router.post("/api/mcp/reload")
def reload_mcp_servers(request: Request = None):
    """Ponownie wczytuje plik `mcp_servers.json` i rekonfiguruje wszystkie serwery."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    try:
        result = handle.reload()
    except Exception as exc:
        return error(str(exc), 500, "mcp_config_error")
    return {"ok": True, **result, "servers": handle.config_status()}


@router.get("/api/mcp/servers/{server_name}/tools")
def list_mcp_server_tools(server_name: str, request: Request = None):
    """Zdalne nazwy narzędzi z ostatniego listowania (dla UI allow/deny/ask)."""

    handle = _runtime_mcp_handle(request)
    if handle is None:
        return _mcp_unavailable()
    lock = getattr(handle, "_lock", None)
    if lock is not None:
        with lock:
            remote = list(handle._remote_tools.get(server_name, []))
            registered = list(handle._tools_by_server.get(server_name, []))
    else:
        remote = list(getattr(handle, "_remote_tools", {}).get(server_name, []))
        registered = list(getattr(handle, "_tools_by_server", {}).get(server_name, []))
    if not remote and not registered:
        if server_name not in read_servers_raw(getattr(handle, "config_path", None)):
            return error(f"Nie znaleziono serwer MCP '{server_name}'.", 404)
    return {"server": server_name, "tools": remote or registered}


@router.put("/api/tools/policies")
def put_tool_policies(request: ToolPoliciesRequest, http_request: Request = None):
    state = _state(http_request)
    handle = _runtime_tool_handle(http_request)
    if handle is None:
        return error("Rejestr narzędzi jest niedostępny.", 503)

    known = {item["name"] for item in handle.public_tools()}
    normalized: dict[str, str] = {}
    for name, value in (request.policies or {}).items():
        if name not in known:
            return error(f"Nieznane narzędzie: {name}.", 400, "unknown_tool")
        try:
            policy = normalize_policy(value)
        except ValueError as exc:
            return error(str(exc), 400, "invalid_policy")
        if policy is not None:
            normalized[name] = policy

    risk_policies: dict[str, str] = {}
    for label, value in (request.risk_policies or {}).items():
        if label not in RISK_LABELS:
            return error(f"Nieznana etykieta ryzyka: {label}.", 400, "invalid_risk")
        try:
            policy = normalize_policy(value)
        except ValueError as exc:
            return error(str(exc), 400, "invalid_policy")
        if policy is not None:
            risk_policies[label] = policy

    settings = state.settings_store.update(
        {"tool_policies": normalized, "tool_risk_policies": risk_policies}
    )
    handle.set_policy_config(
        policy_overrides=normalized, risk_policies=risk_policies
    )
    return {
        "ok": True,
        "tools": handle.public_tools(),
        "tool_policies": settings.get("tool_policies", {}),
        "tool_risk_policies": settings.get("tool_risk_policies", {}),
    }


@router.post("/api/approvals/{approval_id}")
def resolve_approval(
    approval_id: str,
    body: ApprovalDecisionRequest,
    request: Request = None,
):
    state = _state(request)
    broker = state.interaction_broker
    if broker is None:
        return error("Zatwierdzenia nie są dostępne.", 503)
    result = broker.resolve_approval(approval_id, body.decision)
    if not result.ok:
        status, message = _resolve_status(result.code)
        return error(message, status, result.code)
    return {"ok": True, "decision": body.decision}


@router.post("/api/questions/{question_id}")
def resolve_question(
    question_id: str,
    body: QuestionAnswerRequest,
    request: Request = None,
):
    state = _state(request)
    broker = state.interaction_broker
    if broker is None:
        return error("Pytania do użytkownika nie są dostępne.", 503)

    pending = broker.pending(question_id)
    if pending is None or pending.kind != "question":
        return error("Nie znaleziono oczekującego pytania.", 404, "not_found")

    if body.cancelled:
        answer = {"cancelled": True}
    else:
        options = list(pending.payload.get("options") or [])
        option = None
        if body.option_index is not None:
            if not isinstance(body.option_index, int) or not 0 <= body.option_index < len(options):
                return error("Nieprawidłowy numer opcji.", 400, "invalid_option")
            option = options[body.option_index]
        if option is None and pending.payload.get("allow_custom") is False:
            return error("Ta odpowiedź nie pozwala na własny tekst.", 400, "custom_not_allowed")
        answer_text = (body.answer or "").strip() or (option or "")
        if not answer_text:
            return error("Odpowiedź nie może być pusta.", 400, "empty_answer")
        answer = {"answer": answer_text}
        if option is not None:
            answer["option"] = option

    result = broker.resolve_question(question_id, answer)
    if not result.ok:
        status, message = _resolve_status(result.code)
        return error(message, status, result.code)
    return {"ok": True}


@router.post("/api/chats/{chat_id}/mermaid/repair")
def repair_mermaid(
    chat_id: str, request: MermaidRepairRequest, http_request: Request = None
):
    state = _state(http_request)
    try:
        state.store.get(chat_id)
    except KeyError:
        return error("Nie znaleziono czatu.", 404)

    agent = get_agent(chat_id, http_request)
    repair = getattr(agent, "repair_mermaid", None)
    if not callable(repair):
        return error("Automatyczna naprawa Mermaid nie jest dostępna.", 503)
    try:
        response = repair(request.source, request.error)
    except Exception:
        Logger.printError("Automatyczna naprawa diagramu Mermaid nieudana.")
        return error("Model nie mógł naprawić składni diagramu.", 502)

    match = re.search(r"```mermaid[ \t]*\r?\n([\s\S]*?)```", response, re.IGNORECASE)
    if not match:
        return error("Model nie zwrócił poprawionego bloku Mermaid.", 502)
    corrected_source = match.group(1).strip("\r\n")
    if not corrected_source or len(corrected_source) > 6000:
        return error("Model zwrócił nieprawidłowy diagram Mermaid.", 502)
    return {"source": corrected_source}


@router.put("/api/chats/{chat_id}/mermaid")
def save_mermaid_repair(
    chat_id: str, request: MermaidSourceUpdateRequest, http_request: Request = None
):
    state = _state(http_request)
    try:
        if not state.store.replace_last_mermaid_source(
            chat_id, request.original_source, request.corrected_source
        ):
            return error("Nie znaleziono bloku Mermaid do zapisania.", 409)
        agent = state.sessions.get(chat_id)
        if agent is not None:
            agent.load_history(state.store.get(chat_id)["messages"])
    except KeyError:
        return error("Nie znaleziono czatu.", 404)
    return {"ok": True}


def _broadcast_voice_event(state, payload: dict[str, Any]) -> None:
    lock = getattr(state, "voice_subscribers_lock", None)
    subs = getattr(state, "voice_subscribers", None)
    if subs is None:
        return
    if lock is not None:
        with lock:
            targets = list(subs)
    else:
        targets = list(subs)
    for loop, sub_queue in targets:
        try:
            loop.call_soon_threadsafe(sub_queue.put_nowait, payload)
        except Exception:
            pass


def _attach_wake_word(state) -> None:
    wake_word = getattr(state, "wake_word", None)
    if wake_word is None or getattr(wake_word, "_webgui_attached", False):
        return

    def on_event(event) -> None:
        _broadcast_voice_event(state, event.to_dict())

    def on_server_command(cmd: VoiceCommandResult) -> VoiceCommandResult:
        res = _execute_server_voice_command(state, cmd)
        if res.matched and res.authorized and res.action == "stop_listening":
            settings_store = getattr(state, "settings_store", None)
            if settings_store is not None:
                try:
                    settings_store.update({"wake_word_enabled": False})
                except Exception:
                    pass
        return res

    wake_word.add_listener(on_event)
    wake_word._on_server_command = on_server_command
    wake_word._webgui_attached = True


def _apply_wake_word_settings(state) -> None:
    wake_word = getattr(state, "wake_word", None)
    settings_store = getattr(state, "settings_store", None)
    if wake_word is None or settings_store is None:
        return
    cfg = settings_store.get()
    wake_word.configure(
        model=str(cfg.get("wake_word_model") or "hey_jarvis"),
        threshold=float(cfg.get("wake_word_threshold") or 0.25),
        silence_timeout=float(cfg.get("stt_silence_timeout") or 1.5),
        max_record_seconds=float(cfg.get("stt_max_seconds") or 60),
        input_device=cfg.get("stt_input_device"),
    )


def _wake_word_status_payload(state) -> dict[str, Any]:
    wake_word = getattr(state, "wake_word", None)
    if wake_word is None:
        return {
            "available": False,
            "running": False,
            "state": "idle",
            "model": "hey_jarvis",
            "threshold": 0.25,
            "audio_enabled": state.audio_enabled,
            "error": None if state.audio_enabled else "Obsługa audio jest wyłączona.",
        }
    status = dict(wake_word.status())
    status["audio_enabled"] = state.audio_enabled
    return status


# Endpointy głosu (STT / TTS / WakeWord)
@router.post("/api/stt/start")
def stt_start(request: Request = None):
    state = _state(request)
    stt = state.stt
    if not state.audio_enabled:
        return error('Obsługa audio jest wyłączona.', 503)
    wake_word = getattr(state, "wake_word", None)
    if wake_word is not None and getattr(wake_word, "is_running", False):
        wake_word.stop()
        state.resume_wake_word_after_stt = True
    try:
        stt.start()
        return {"ok": True}
    except Exception as exc:
        if getattr(state, "resume_wake_word_after_stt", False) and wake_word is not None:
            state.resume_wake_word_after_stt = False
            try:
                wake_word.start()
            except Exception:
                pass
        return error(str(exc), 500)


def _voice_control(state) -> VoiceControl:
    vc = getattr(state, "voice_control", None)
    return vc if vc is not None else VoiceControl()


def _voice_control_enabled(state) -> bool:
    settings_store = getattr(state, "settings_store", None)
    if settings_store is None:
        return True
    try:
        return bool(settings_store.get().get("voice_control_enabled", True))
    except Exception:
        return True


def _execute_server_voice_command(state, result: VoiceCommandResult) -> VoiceCommandResult:
    if not result.matched or not result.authorized:
        return result
    if result.action == "stop_tts":
        if state.audio_enabled and getattr(state, "tts", None) is not None:
            state.tts.stop()
        return replace(
            result,
            executed_on_server=True,
            message="Zatrzymano odtwarzanie głosu.",
        )
    if result.action == "tts_on":
        if getattr(state, "settings_store", None) is not None:
            state.settings_store.update({"tts_enabled": True})
        return replace(
            result,
            executed_on_server=True,
            message="Włączono czytanie odpowiedzi na głos.",
        )
    if result.action == "tts_off":
        if getattr(state, "settings_store", None) is not None:
            state.settings_store.update({"tts_enabled": False})
        if state.audio_enabled and getattr(state, "tts", None) is not None:
            state.tts.stop()
        return replace(
            result,
            executed_on_server=True,
            message="Wyłączono czytanie odpowiedzi na głos.",
        )
    return result


@router.post("/api/stt/stop")
def stt_stop(request: Request = None):
    state = _state(request)
    stt = state.stt
    if not state.audio_enabled:
        return error('Obsługa audio jest wyłączona.', 503)
    wake_word = getattr(state, "wake_word", None)
    should_resume = bool(getattr(state, "resume_wake_word_after_stt", False))
    state.resume_wake_word_after_stt = False
    try:
        text = stt.stop()
    except Exception as exc:
        if should_resume and wake_word is not None:
            try:
                wake_word.start()
            except Exception:
                pass
        return error(str(exc), 500)

    audio, sample_rate = (
        stt.get_last_audio()
        if callable(getattr(stt, "get_last_audio", None))
        else (None, 16_000)
    )
    cmd = _voice_control(state).handle(
        text,
        audio=audio,
        sample_rate=sample_rate,
        enabled=_voice_control_enabled(state),
    )
    try:
        cmd = _execute_server_voice_command(state, cmd)
    except Exception as exc:
        return error(str(exc), 500)
    finally:
        if should_resume and wake_word is not None and not (cmd.matched and cmd.action == "stop_listening"):
            try:
                wake_word.start()
            except Exception:
                pass

    if cmd.matched:
        Logger.printInfo(f"[STT] Rozpoznano: {text!r} -> komenda '{cmd.action}' (authorized={cmd.authorized})")
    else:
        Logger.printInfo(f"[STT] Rozpoznano: {text!r}")

    return {
        "text": text,
        "command": cmd.to_dict() if cmd.matched else None,
    }


@router.post("/api/voice/command")
def voice_command(req: VoiceCommandRequest, request: Request = None):
    state = _state(request)
    if not state.audio_enabled:
        return error("Obsługa audio jest wyłączona.", 503)
    cmd = _voice_control(state).handle(
        req.text,
        enabled=_voice_control_enabled(state),
    )
    try:
        cmd = _execute_server_voice_command(state, cmd)
    except Exception as exc:
        return error(str(exc), 500)
    return {
        "text": req.text,
        "command": cmd.to_dict() if cmd.matched else None,
    }


@router.get("/api/voice/commands")
def list_voice_commands(request: Request = None):
    state = _state(request)
    return {
        "enabled": _voice_control_enabled(state),
        "audio_enabled": state.audio_enabled,
        "commands": _voice_control(state).list_commands(),
        "voice_auth": (
            _voice_control(state).authorizer.status()
            if callable(getattr(_voice_control(state).authorizer, "status", None))
            else {"enabled": _voice_control(state).authorizer is not None}
        ),
    }


@router.get("/api/voice/wakeword/status")
def wakeword_status(request: Request = None):
    state = _state(request)
    return _wake_word_status_payload(state)


@router.post("/api/voice/wakeword/start")
def wakeword_start(request: Request = None):
    state = _state(request)
    wake_word = getattr(state, "wake_word", None)
    if not state.audio_enabled or wake_word is None:
        return error("Obsługa audio/wake word jest wyłączona.", 503)
    _attach_wake_word(state)
    _apply_wake_word_settings(state)
    try:
        wake_word.start()
    except WakeWordDependencyError as exc:
        return error(str(exc), 503, "wake_word_dependency_missing")
    except WakeWordError as exc:
        return error(str(exc), 500, "wake_word_error")
    return _wake_word_status_payload(state)


@router.post("/api/voice/wakeword/stop")
def wakeword_stop(request: Request = None):
    state = _state(request)
    wake_word = getattr(state, "wake_word", None)
    if wake_word is not None:
        wake_word.stop()
    return _wake_word_status_payload(state)


@router.post("/api/voice/wakeword/trigger")
def wakeword_trigger(request: Request = None):
    state = _state(request)
    if not state.audio_enabled:
        return error("Obsługa audio jest wyłączona.", 503)
    wake_word = getattr(state, "wake_word", None)
    triggered = False
    if wake_word is not None and callable(getattr(wake_word, "trigger_recording", None)):
        triggered = bool(wake_word.trigger_recording(no_speech_timeout=10.0))
    return {"triggered": triggered, **_wake_word_status_payload(state)}


@router.get("/api/voice/events")
async def voice_events(request: Request):
    state = _state(request)
    if not state.audio_enabled:
        return error("Obsługa audio jest wyłączona.", 503)

    loop = asyncio.get_running_loop()
    sub_queue: asyncio.Queue = asyncio.Queue()
    entry = (loop, sub_queue)
    lock = getattr(state, "voice_subscribers_lock", None)
    subs = getattr(state, "voice_subscribers", None)
    if subs is not None:
        if lock is not None:
            with lock:
                subs.add(entry)
        else:
            subs.add(entry)

    async def stream():
        try:
            initial = {"type": "status", **_wake_word_status_payload(state)}
            yield f"data: {json.dumps(initial, ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(sub_queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        finally:
            if subs is not None:
                if lock is not None:
                    with lock:
                        subs.discard(entry)
                else:
                    subs.discard(entry)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/tts/speak")
def tts_speak(request: SpeakRequest, http_request: Request = None):
    state = _state(http_request)
    tts = state.tts
    if not state.audio_enabled:
        return error('Obsługa audio jest wyłączona.', 503)
    try:
        tts.speak(request.text)
        return {"ok": True}
    except Exception as exc:
        return error(str(exc), 500)


@router.post("/api/tts/stop")
def tts_stop(request: Request = None):
    state = _state(request)
    tts = state.tts
    if not state.audio_enabled:
        return {"ok": True, "audio_enabled": False}
    try:
        tts.stop()
        return {"ok": True}
    except Exception as exc:
        return error(str(exc), 500)



@router.get('/health/live')
def liveness():
    return {'status': 'alive'}


@router.get('/health/ready')
def readiness(request: Request):
    state = getattr(request.app.state, 'api', None)
    components = {'runtime': state is not None, 'provider': False, 'agent': False}
    if state is not None:
        components['agent'] = callable(state.agent_factory)
        try:
            provider = state.runtime.provider
            names = get_model_names(provider.GetModels())
            cfg = getattr(state.runtime, 'config', None)
            settings_model = state.settings_store.get().get('ollama_model', '') or ''
            if os.environ.get('NLP_MODEL') and cfg is not None and cfg.model:
                model = cfg.model
            else:
                model = settings_model or (cfg.model if cfg is not None else '') or ''
            components['provider'] = bool(names) and (not model or _compatible_model_names(model, names))
        except Exception:
            pass  # Never expose endpoint, credentials, paths or raw exception text.
    ready = all(components.values())
    return JSONResponse({'status': 'ready' if ready else 'not_ready',
                         'components': components}, status_code=200 if ready else 503)


def create_app(*, runtime=None, runtime_factory=None):
    """ASGI factory: dependencies are created in lifespan, never on module import."""
    @asynccontextmanager
    async def lifespan(application):
        owned = runtime is None
        if runtime is not None:
            current = runtime
        elif runtime_factory is not None:
            current = runtime_factory()
        else:
            from core.main import build_api_runtime
            current = build_api_runtime()
        try:
            state = ApiState(
                store=current.chat_store, settings_store=current.settings_store,
                stt=current.stt, tts=current.tts,
                # #51: preferuj store z runtime (NLP_WORKSPACE/CHAT_DATA_DIR); fallback
                # dla starych AppRuntime bez tego pola.
                attachment_store=(getattr(current, 'attachment_store', None)
                                  or AttachmentStore(current.settings_store.path.parent / 'attachments')),
                agent_factory=current.agent_factory, audio_enabled=current.audio_enabled,
                runtime=current,
                interaction_broker=(getattr(current, 'interaction_broker', None)
                                    or InteractionBroker()),
                audit_log=(getattr(current, 'audit_log', None) or AuditLog(None)),
                voice_control=(getattr(current, 'voice_control', None) or VoiceControl()),
                wake_word=getattr(current, 'wake_word', None),
                mcp_handle=(getattr(current, 'mcp_handle', None)
                            or (current.mcp_clients[0] if getattr(current, 'mcp_clients', None) else None)),
            )
            application.state.api = state
            _attach_wake_word(state)
            shutting_down = threading.Event()
            if state.audio_enabled and state.wake_word is not None:
                should_auto_start = bool(
                    current.settings_store.get().get("wake_word_enabled", False)
                    or getattr(current, "auto_start_wake_word", False)
                )
                if should_auto_start:
                    _apply_wake_word_settings(state)

                    def _bg_start_wake_word() -> None:
                        if shutting_down.is_set():
                            return
                        try:
                            state.wake_word.start()
                            if shutting_down.is_set():
                                state.wake_word.stop()
                        except WakeWordError as exc:
                            Logger.printWarning(f"[WakeWord] Autostart nieudany: {exc}")

                    threading.Thread(
                        target=_bg_start_wake_word,
                        name="wake-word-autostart",
                        daemon=True,
                    ).start()
            # Cleanup uses this app's state, not the compatibility globals.
            run_cleanup(SimpleNamespace(app=application))
            yield
        finally:
            shutting_down.set()
            if hasattr(application.state, 'api'):
                api_state = application.state.api
                if getattr(api_state, 'wake_word', None) is not None:
                    try:
                        api_state.wake_word.stop()
                    except Exception:
                        pass
                lock = getattr(api_state, 'voice_subscribers_lock', None)
                subs = getattr(api_state, 'voice_subscribers', None)
                if subs is not None:
                    if lock is not None:
                        with lock:
                            targets = list(subs)
                    else:
                        targets = list(subs)
                    for loop, sub_queue in targets:
                        try:
                            loop.call_soon_threadsafe(sub_queue.put_nowait, None)
                        except Exception:
                            pass
                api_state.sessions.clear()
                if getattr(api_state, 'setup_service', None) is not None and getattr(current, 'setup_service', None) is None:
                    try:
                        api_state.setup_service.close()
                    except Exception:
                        pass
                del application.state.api
            if owned:
                current.close()

    application = FastAPI(lifespan=lifespan)
    application.mount("/vendor", StaticFiles(directory=FRONTEND_VENDOR), name="vendor")
    application.include_router(router)
    return application

class _DesktopGuiApi:
    def __init__(self) -> None:
        self._window: Any = None

    def save_export_file(self, filename: str, content: str, fmt: str = "md") -> dict:
        if self._window is None:
            return {"saved": False, "error": "Okno aplikacji nie jest gotowe."}
        import webview

        dialog_type = (
            webview.FileDialog.SAVE
            if hasattr(webview, "FileDialog")
            else webview.SAVE_DIALOG
        )
        norm_fmt = (fmt or "").strip().lower()
        if norm_fmt == "txt":
            file_types = ("Pliki tekstowe (*.txt)", "Wszystkie pliki (*.*)")
        else:
            file_types = ("Pliki Markdown (*.md)", "Wszystkie pliki (*.*)")
        selected = self._window.create_file_dialog(
            dialog_type,
            save_filename=filename,
            file_types=file_types,
        )
        if not selected:
            return {"saved": False, "cancelled": True}
        target_raw = selected[0] if isinstance(selected, (list, tuple)) else selected
        if not target_raw:
            return {"saved": False, "cancelled": True}
        target = Path(str(target_raw))
        try:
            target.write_text(str(content), encoding="utf-8")
        except OSError as exc:
            return {"saved": False, "error": str(exc)}
        return {"saved": True, "path": str(target)}

    def open_external_url(self, url: str) -> dict:
        raw = str(url or "").strip()
        parsed = urlsplit(raw)
        if parsed.scheme.lower() not in ("http", "https", "mailto"):
            return {"opened": False, "error": "Dozwolone są wyłącznie linki http(s) oraz mailto."}
        try:
            import webbrowser
            return {"opened": bool(webbrowser.open(raw, new=2))}
        except Exception as exc:
            return {"opened": False, "error": str(exc)}


def start_gui(
    *,
    runtime=None,
    chat_store: ChatStore | None = None,
    config_store: SettingsStore | None = None,
    stt_handle: STTBase | None = None,
    tts_handle: TTSBase | None = None,
    attachments: AttachmentStore | None = None,
    custom_agent_factory: Callable[[dict], AgentBase] | None = None,
    audio_enabled: bool = True,
    host: str = HOST,
    port: int = PORT,
) -> None:
    """Desktop launcher; WebView is optional and imported only here."""
    import webview
    if runtime is None:
        from core.main import build_runtime, parse_args
        args, _ = parse_args(['--no-audio'] if not audio_enabled else [])
        runtime = build_runtime(args)
        owned = True
        if chat_store is not None:
            runtime.chat_store = chat_store
        if config_store is not None:
            runtime.settings_store = config_store
        if stt_handle is not None:
            runtime.stt = stt_handle
        if tts_handle is not None:
            runtime.tts = tts_handle
        if custom_agent_factory is not None:
            runtime.agent_factory = custom_agent_factory
    else:
        owned = False
    application = create_app(runtime=runtime)
    server = uvicorn.Server(uvicorn.Config(application, host=host, port=port))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if getattr(server, "started", False) or _is_endpoint_reachable(f"http://{host}:{port}"):
            break
        if not thread.is_alive():
            break
        time.sleep(0.05)
    try:
        desktop_api = _DesktopGuiApi()
        window = webview.create_window(
            'Jarvis',
            f'http://{host}:{port}',
            width=1000,
            height=720,
            min_size=(650, 500),
            text_select=True,
            js_api=desktop_api,
        )
        desktop_api._window = window
        from importlib.util import find_spec

        if (
            sys.platform.startswith("linux")
            and not os.environ.get("PYWEBVIEW_GUI")
            and find_spec("qtpy") is not None
        ):
            webview.start(gui="qt")
        else:
            webview.start()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        if owned:
            runtime.close()


app = create_app()

if __name__ == '__main__':
    start_gui()
