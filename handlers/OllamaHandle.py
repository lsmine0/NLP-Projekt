from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Optional
from openai import Omit, OpenAI
from handlers.ToolHandle import ToolHandle, short_tool_description
import handlers.ContextHandle as Contx
import requests
from core import Logger
from core.ModelProvider import get_model_names

DEFAULT_NUM_CTX = 16384


class OllamaHandler:
    def __init__(
        self,
        base_url="http://127.0.0.1:11434/v1",
        key=None,
        reserve_tokens: int = 1024,
        auto_budget: bool = True,
        *,
        tool_handle: ToolHandle | None = None,
        request_timeout: float = 300.0,
    ):
        if "://" not in base_url:
            base_url = f"http://{base_url}"
        # localhost -> 127.0.0.1: na Windowsie "localhost" najpierw próbuje IPv6 (::1),
        # na którym Ollama nie słucha, co dokłada ~2 s do każdego requestu.
        base_url = re.sub(r"^(\w+://)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", base_url)
        self.base_url = base_url.rstrip("/").removesuffix("/v1") + "/v1"
        # "ollam" jest sentinelem "bez klucza" - kod z core używa go jako domyślnego
        # placeholdera, nigdy jako realnego poświadczenia. Pusty/"ollam" -> kluczless:
        # SDK nie pozwala zbudować klienta bez api_key ("Missing credentials"), choć
        # endpoint nie wymaga poświadczeń. Budujemy go bez wymagań poświadczeń.
        raw_key = key.strip() if isinstance(key, str) else ""
        if raw_key and raw_key != "ollam":
            self.client = OpenAI(
                base_url=self.base_url,
                api_key=raw_key, timeout=request_timeout, max_retries=0
            )
            # Kluczless: SDK zwraca TypeError ("Could not resolve authentication
            # method"), dopóki Authorization nie jest jawnie pominięte, więc
            # per-request wysyłamy Omit().
            self._extra_headers = None
        else:
            self.client = OpenAI(
                base_url=self.base_url,
                api_key="", timeout=request_timeout, max_retries=0,
                _enforce_credentials=False
            )
            self._extra_headers = {"Authorization": Omit()}
        self.request_timeout = request_timeout
        self.model = None
        self.thinking = None
        # #51: jedna probe /api/show per model (capabilities + num_ctx), kasowana w SetModel.
        self._model_info_cache: dict[str, Any] = {}
        self._empty_probe_at: dict[str, float] = {}
        self._thinking_map_cache: dict[str, Any] = {}
        self._tools_map_cache: dict[str, Any] = {}
        # Trwały cache mapy vision per model (per provider, not cleared on SetModel):
        # GUI nie re-probuje /api/show dla każdej pozycji w liście przy każdym /api/models.
        self._vision_map_cache: dict[str, Any] = {}
        self.ToolsHandle = tool_handle
        self.reserve_tokens = max(256, int(reserve_tokens))
        self.auto_budget = bool(auto_budget)

    def close(self) -> None:
        self.client.close()

    def GetModels(self):
        Logger.printInfo("Getting model list.")
        return self.client.models.list(extra_headers=self._extra_headers)

    def SetModel(self, ModelName):
        """Ustawia nazwę modelu na providerze.

        Nazwa może nie być obecna na liście serwera (np. serwer podaje wariant
        `unsloth/Inkling-2-Mini-GGUF:UD-IQ2_XXS`, a użytkownik chce zapisać nazwę
        bazową `unsloth/Inkling-2-Mini-GGUF`) - wtedy ustawiamy ją mimo wszystko,
        zamiast odrzucać żądanie. NIEPOTWIERDZONA nazwa (serwer nieosiągalny)
        również jest akceptowana; błąd wystąpi dopiero w czasie zapytania.
        """
        name = str(ModelName or '').strip()
        if not name:
            return False
        try:
            names = get_model_names(self.GetModels())
        except Exception as exc:
            Logger.printWarning(
                f"Nie można potwierdzić modelu {name!r} podczas SetModel "
                f"({type(exc).__name__}) - ustawiam go mimo wszystko."
            )
            names = None
        if names is not None and name not in names:
            base_matches = [n for n in names if str(n).split(':', 1)[0] == name]
            hint = f" (serwer podaje wariant {base_matches[0]!r})" if base_matches else ''
            Logger.printWarning(
                f"Model {name} nie jest obecny na liście serwera{hint} - ustawiam go mimo wszystko."
            )
        # #51: stary cache metadanych (capabilities/vision, num_ctx) jest nieaktualny.
        self._model_info_cache.clear()
        self._empty_probe_at.clear()
        self.model = name
        Logger.printInfo(f"Model {name} set on endpoint.")
        return True

    @staticmethod
    def model_names_compatible(name: str, names: list) -> bool:
        """True gdy nazwa z ustawień pasuje do listy modeli serwera:
        dokładnie albo jako nazwa bazowa przed ':' wariantu (np. `model` == `model:UD-IQ2_XXS`).
        """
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
        
    def GetModelInfo(self):
        """Metadane modelu z cache'em (#51): odpytujemy /api/show raz per model.

        Cache'ujemy również wynik pusty – powtórne odpytywanie przy każdej iteracji
        flow dokładałoby round-trip (patrz reports/DIAGNOZA_CZASU.md). SetModel()
        kasuje cache, więc probe powtarza się po zmianie modelu.
        """
        if not self.model:
            Logger.printError("Get info on Invalid model.")
            return {}
        cached = self._model_info_cache.get(self.model)
        if cached is not None:
            return cached
        # Nieudaną próbę cache'ujemy tylko na krótko (TTL 20 s): poprzednio
        # pusty wynik zostawał w cache'ie do momentu SetModel(), więc przejściowa
        # awaria modelu na starcie serwera wyłączała poziomy rozumowania na stałe
        # (frontend dostawał pustą listę i pokazywał mylnie pełną drabinę).
        failed_at = self._empty_probe_at.get(self.model)
        if failed_at is not None and time.monotonic() - failed_at < 20.0:
            return {}
        info = self._FetchModelInfo(self.model)
        if not isinstance(info, dict):
            info = {}
        if info:
            self._model_info_cache[self.model] = info
            self._empty_probe_at.pop(self.model, None)
        else:
            self._empty_probe_at[self.model] = time.monotonic()
        return info

    @staticmethod
    def _base_name(name):
        return str(name or '').strip().split(':', 1)[0]

    _REASONING_LEVEL_DISABLED = ("none", "off", "disabled", "false", "null")

    # Canonical low->high ladder used to sort extracted effort levels (the
    # frontend re-sorts with the same ladder, so this only gives the backend a
    # deterministic order).
    _REASONING_EFFORT_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max")

    @staticmethod
    def _parse_reasoning_levels(template: Any) -> list:
        """Extract the ENABLED reasoning effort level names from a chat template.

        Two declaration formats are supported:
          1. effort_map = {"low": 1, "high": 2, ...}                    (numeric dict)
          2. reasoning_effort not in ('xhigh', 'high', 'low', 'off')    (Jinja2 tuple)

        Disabled keywords ('off'/'none'/...) are removed and the rest is sorted
        low->high. Returns [] when the template declares no reasoning levels.

        Note: the disable keyword is NOT taken from the template - the OpenAI
        compatible API layer validates reasoning_effort against the standard
        set (none/minimal/low/medium/high/max/xhigh) and rejects template
        values like 'off', so _Prepare sends "none" for OFF.
        """
        if not isinstance(template, str) or not template.strip():
            return []
        raw: list = []
        # Format 1: effort_map dict {name: numeric}.
        m = re.search(r'effort_map\s*=\s*\{([^}]*)\}', template, re.DOTALL)
        if m:
            raw = [k.strip().lower() for k in
                   re.findall(r"['\"]?([A-Za-z][\w.-]*)['\"]?\s*:\s*[0-9.]+", m.group(1))]
        # Format 2: Jinja2 tuple `reasoning_effort [not] in ('a', 'b', ...)`.
        if not raw:
            m = re.search(r"reasoning_effort\s+(?:not\s+)?in\s*\(([^)]*)\)", template)
            if m:
                raw = [v.strip().lower() for v in
                       re.findall(r"['\"]([^'\"]+)['\"]", m.group(1))]
        if not raw:
            return []
        disabled = set(OllamaHandler._REASONING_LEVEL_DISABLED)
        levels: list = []
        for name in raw:
            if name and name not in disabled and name not in levels:
                levels.append(name)
        order = OllamaHandler._REASONING_EFFORT_ORDER
        levels.sort(key=lambda n: order.index(n) if n in order else len(order))
        return levels

    def _props_matches_target(self, props, target) -> bool:
        """Czy /props opisuje zaproszonego modelu (w.l.b.): props opisują TYLKO
        aktualnie załadowany model (llama-server bez /api/show)."""
        if not isinstance(props, dict):
            return False
        for key in ("model_alias", "model_path"):
            value = props.get(key)
            if isinstance(value, str) and value.strip():
                if value.strip() == target:
                    return True
                if self._base_name(value) == self._base_name(target):
                    return True
        return False

    def _FetchModelInfo(self, model_name=None):
        name = str(model_name or self.model or "").strip()
        if not name:
            return {}

        native_url = self.base_url.removesuffix("/v1")
        headers = {}
        if hasattr(self.client, "api_key") and self.client.api_key:
            headers["Authorization"] = f"Bearer {self.client.api_key}"

        # 1. Try hitting the native Ollama endpoint first (/api/show)
        try:
            response = requests.post(
                f"{native_url}/api/show",
                json={"model": name},
                headers=headers,
                timeout=min(3.0, self.request_timeout),
            )
            response.raise_for_status()
            return response.json()
        except Exception:
            pass
        try:
            response = requests.get(
                f"{native_url}/props",
                headers=headers,
                timeout=min(3.0, self.request_timeout),
            )
            response.raise_for_status()
            props = response.json()

            # /props opisują TYLKO załadowany model - dla innych modeli dane
            # nie są wiarygodne; nie podajemy ich jako informacji o target.
            if not self._props_matches_target(props, name):
                Logger.printInfo(
                    f"/props nie opisują modelu {name!r} (opisuje tylko załadowany model) - brak metadanych."
                )
                return {}

            # Extract context window from llama.cpp /props layout (e.g., n_ctx)
            n_ctx = props.get("default_generation_settings", {}).get("n_ctx") or props.get("n_ctx", DEFAULT_NUM_CTX)

            Logger.printInfo(f"Successfully retrieved model properties via GET /props (n_ctx={n_ctx}).")
            modalities = props.get("modalities") if isinstance(props, dict) else None
            caps = props.get("chat_template_caps") if isinstance(props, dict) else None
            info = {
                "parameters": {
                    "num_ctx": n_ctx
                }
            }
            if isinstance(modalities, dict):
                info["modalities"] = modalities
            if isinstance(caps, dict):
                info["chat_template_caps"] = caps
            # The chat template declares the supported reasoning efforts either
            # as an `effort_map = {...}` dict or inline in a Jinja2 guard such as
            # `reasoning_effort not in ('xhigh', 'high', 'low', 'off')`. Parse both
            # so the rendered ladder (and the disable keyword) is correct.
            levels = self._parse_reasoning_levels(props.get("chat_template"))
            if levels:
                info["thinking"] = {"supported": True, "values": levels}
            return info
        except Exception as exc:
            Logger.printWarning(f"GET /props fallback failed, using default context: {exc}")
            return {}

    def GetCapabilities(self) -> list:
        """Lista capabilities z /api/show (z cache'em); [] gdy server jej nie podał."""
        info = self.GetModelInfo()
        capabilities = info.get("capabilities") if isinstance(info, dict) else None
        return list(capabilities) if isinstance(capabilities, (list, tuple)) else []      

    def GetThinking(self):
        if not self.model:
            # No model selected yet - avoid the noisy "Get info on Invalid model"
            # error from GetModelInfo(); there is simply no thinking info to give.
            return None
        return self.GetModelInfo().get("thinking")

    def SetThinking(self, level):
        thinking_info = self.GetThinking()

        if thinking_info is None:
            # Model nie raportuje wsparcia rozumowania - nie ma czego ustawiać.
            self.thinking = None
            return

        # Jawne wyłączenie (None / pusty string / "none" / "off" / False) zapisujemy
        # jako False, dzięki czemu _Prepare wyśle reasoning_effort="none" (i
        # think=false) zamiast pominąć parametr i zostawić modelowi domyślne -
        # często włączone - rozumowanie. Wcześniej "off" mapowało się na None i
        # parametr w ogóle nie trafiał do modelu, więc "Wyłączone" nie działało.
        if level is False or level is None or (
            isinstance(level, str)
            and level.strip().lower() in ("", "none", "off", "disabled", "false", "null")
        ):
            self.thinking = False
            return

        supported = [
            str(value).strip().lower()
            for value in (thinking_info.get("values") or [])
            if str(value).strip()
        ]
        normalized = str(level).strip().lower()
        if supported and normalized not in supported:
            # Ladder bieżącego modelu nie zawiera tego poziomu (np. po przełączeniu
            # modelu). Pasek rozumowania w GUI pokazuje wtedy "Wyłączone" (index 0),
            # więc traktujemy to jak jawne wyłączenie - inaczej pasek i zachowanie
            # modelu rozjedzą się ("Wyłączone" nie wyłącza naprawdę).
            Logger.printWarning(
                f"Poziom rozumowania {level!r} nieobsługiwany przez bieżący model - wyłączam."
            )
            self.thinking = False
            return

        self.thinking = level

    @staticmethod
    def _vision_from_info(info) -> Optional[bool]:
        """True/False/None z payloadu /api/show (lub linii /props)."""
        if not isinstance(info, dict):
            return None
        capabilities = info.get("capabilities")
        if isinstance(capabilities, (list, tuple)) and capabilities:
            for capability in capabilities:
                text = str(capability).lower()
                if "vision" in text or "image" in text:
                    return True
            return False
        # Brak capabilities: sprawdzamy modalities z /props (llama-server).
        modalities = info.get("modalities")
        if isinstance(modalities, dict) and "vision" in modalities:
            return bool(modalities.get("vision"))
        # Brak capabilities: szukamy hintów w model_info (projector/encoder wizualny).
        model_info = info.get("model_info")
        if isinstance(model_info, dict):
            for key in model_info:
                lowered = str(key).lower()
                if "vision" in lowered or "image_encoder" in lowered or "mmproj" in lowered:
                    return True
        return None

    def supports_vision(self) -> Optional[bool]:
        """Czy model przyjmuje obrazki (vision): True/False albo None (nieustalable).

        Tri-state (#51): jawne False = wysyłka obrazu blokowana z czytelny błędem;
        None = provider nie podał capabilities (/props fallback, server bez
        metadanych) – adapter traktuje to jako allow, żeby nie penalizować
        false-negativów.
        """
        if not self.model:
            return None
        return self._vision_from_info(self.GetModelInfo())

    def ProbeVision(self, model_name) -> Optional[bool]:
        """Czy konkretny model przyjmuje obrazki: True/False albo None.

        Non-mutating probe (nie ustawia self.model) - dla GUI bez trzymania
        żadnego modelu jako aktywnego. Cache zgodny z cache'em GetModelInfo
        (czyszczony w SetModel); probe bez SetModel nie wymaga aktywnego modelu.
        """
        target = str(model_name or "").strip()
        if not target:
            return None
        return self._vision_from_info(self.get_info_cache(target))

    def GetVisionMap(self, model_names, preferred=None) -> dict:
        """Vision per model name: {name: True/False/None}. Never raises.

        Only the preferred (current/loaded) model is probed; the rest is None
        without hitting the server for every unloaded model.
        """
        out: dict[str, Any] = {}
        target = str(preferred or self.model or '').strip()
        for name in list(model_names or []):
            target_name = str(name or '').strip()
            if not target_name:
                continue
            if target_name != target:
                out[target_name] = None
                continue
            if target_name in self._vision_map_cache:
                out[target_name] = self._vision_map_cache[target_name]
                continue
            try:
                value = self.ProbeVision(target_name)
            except Exception:
                value = None
            self._vision_map_cache[target_name] = value
            out[target_name] = value
        return out

    def InvalidateVisionMap(self):
        self._vision_map_cache.clear()

    def InvalidateCapabilityCaches(self):
        """Czyscimy wszystkie cache'y capability (vision/thinking/tools)
        oraz cache'y metadanych modelu - dane staja przestarzałe."""
        self._vision_map_cache.clear()
        self._thinking_map_cache.clear()
        self._tools_map_cache.clear()
        self._model_info_cache.clear()
        self._empty_probe_at.clear()

    @staticmethod
    def _tools_from_info(info) -> Optional[bool]:
        if not isinstance(info, dict):
            return None
        capabilities = info.get("capabilities")
        if isinstance(capabilities, (list, tuple)) and capabilities:
            capabilities_lower = [str(capability).lower() for capability in capabilities]
            return any("tool" in cap for cap in capabilities_lower)
        caps = info.get("chat_template_caps")
        if isinstance(caps, dict):
            if "supports_tool_calls" in caps:
                return bool(caps.get("supports_tool_calls"))
            return bool(caps.get("supports_tools"))
        if info.get("supports_tool_calls") is not None:
            return bool(info.get("supports_tool_calls"))
        return None

    def supports_tools(self) -> Optional[bool]:
        if not self.model:
            return None
        return self._tools_from_info(self.GetModelInfo())

    def GetToolsMap(self, model_names, preferred=None) -> dict:
        out: dict[str, Any] = {}
        target = str(preferred or self.model or '').strip()
        for name in list(model_names or []):
            target_name = str(name or '').strip()
            if not target_name:
                continue
            if target_name != target:
                out[target_name] = None
                continue
            if target_name in self._tools_map_cache:
                out[target_name] = self._tools_map_cache[target_name]
                continue
            try:
                value = self._tools_from_info(self.get_info_cache(target_name))
            except Exception:
                value = None
            self._tools_map_cache[target_name] = value
            out[target_name] = value
        return out

    @staticmethod
    def _thinking_from_info(info) -> Optional[bool]:
        """True/False/None z payloadu /api/show lub linii /props."""
        if not isinstance(info, dict):
            return None
        capabilities = info.get("capabilities")
        if isinstance(capabilities, (list, tuple)) and capabilities:
            supported = any("think" in str(capability).lower() for capability in capabilities)
            return supported
        thinking = info.get("thinking")
        if isinstance(thinking, dict):
            if "supported" in thinking:
                return bool(thinking.get("supported"))
            if isinstance(thinking.get("values"), (list, tuple)):
                return True
            if thinking.get("enabled") is not None:
                return bool(thinking.get("enabled"))
            return None
        if isinstance(thinking, bool):
            return bool(thinking)
        if isinstance(thinking, str) and thinking.strip().lower() not in ("", "none", "off", "disabled", "false"):
            return True
        caps = info.get("chat_template_caps")
        if isinstance(caps, dict):
            return bool(caps.get("supports_reasoning_effort"))
        reasoning_format = info.get("reasoning_format")
        if isinstance(reasoning_format, str) and reasoning_format.strip().lower() not in ("", "none"):
            return True
        return None

    def supports_thinking(self) -> Optional[bool]:
        if not self.model:
            return None
        return self._thinking_from_info(self.GetModelInfo())

    def get_info_cache(self, target: str):
        cached = self._model_info_cache.get(target)
        if cached is not None:
            return cached
        # Ten sam TTL co w GetModelInfo: pusty wynik (nieudana próba) nie może
        # zostać w cache'ie na stałe, inaczej przejściowa awaria serwera modelów
        # blokuje metadane (vision/thinking/tools/reasoning) do czasu SetModel.
        failed_at = self._empty_probe_at.get(target)
        if failed_at is not None and time.monotonic() - failed_at < 20.0:
            return {}
        info = self._FetchModelInfo(target)
        cached = info if isinstance(info, dict) else {}
        if cached:
            self._model_info_cache[target] = cached
            self._empty_probe_at.pop(target, None)
        else:
            self._empty_probe_at[target] = time.monotonic()
        return cached

    def GetThinkingMap(self, model_names, preferred=None) -> dict:
        """Thinking per model name: {name: True/False/None}. Never raises.

        Only the preferred (current/loaded) model is probed; the rest is None.
        """
        out: dict[str, Any] = {}
        target = str(preferred or self.model or '').strip()
        for name in list(model_names or []):
            target_name = str(name or '').strip()
            if not target_name:
                continue
            if target_name != target:
                out[target_name] = None
                continue
            if target_name in self._thinking_map_cache:
                out[target_name] = self._thinking_map_cache[target_name]
                continue
            try:
                value = self._thinking_from_info(self.get_info_cache(target_name))
            except Exception:
                value = None
            self._thinking_map_cache[target_name] = value
            out[target_name] = value
        return out

    def GetVision(self) -> bool:
        """Stary kontrakt bool: True tylko gdy vision byl potwierdzony."""
        return self.supports_vision() is True

    def GetNumCtx(self) -> int:
        if not self.model:
            Logger.printWarning("No model selected - default num_ctx used.")
            return DEFAULT_NUM_CTX
        # Ollama: /api/ps podaje kontekst, z jakim model jest FAKTYCZNIE załadowany
        # (np. OLLAMA_CONTEXT_LENGTH serwera). Działa tylko, gdy model jest w pamięci.
        loaded_ctx = self._GetLoadedNumCtx()
        if loaded_ctx:
            return loaded_ctx
        info = self.GetModelInfo()
        if not isinstance(info, dict):
            return DEFAULT_NUM_CTX
        params = info.get("parameters")
        if isinstance(params, dict):
            n_ctx = params.get("num_ctx")
            if isinstance(n_ctx, (int, float)):
                return int(n_ctx)
        elif isinstance(params, str):
            for line in params.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0].lower() == "num_ctx":
                    try:
                        return int(parts[1])
                    except ValueError:
                        pass
        for key, value in (info.get("options") or {}).items():
            if "num_ctx" in key.lower():
                try:
                    return int(str(value))
                except (TypeError, ValueError):
                    continue
        for key, value in (info.get("model_info") or {}).items():
            if key.endswith(".context_length"):
                try:
                    # To MAKSIMUM modelu (np. 262144 dla qwen3:4b), a nie kontekst,
                    # z którym serwer go uruchamia - nie zakładamy więcej niż domyślne.
                    return min(int(value), DEFAULT_NUM_CTX)
                except (TypeError, ValueError):
                    continue
        return DEFAULT_NUM_CTX

    def _GetLoadedNumCtx(self) -> Optional[int]:
        try:
            response = requests.get(f"{self.base_url.removesuffix('/v1')}/api/ps", timeout=2)
            response.raise_for_status()
            for loaded in response.json().get("models", []):
                if loaded.get("name") == self.model or loaded.get("model") == self.model:
                    ctx = loaded.get("context_length")
                    return int(ctx) if ctx else None
        except Exception:
            pass
        return None

    def Warmup(self) -> bool:
        """Ładuje model do pamięci, żeby pierwsze zapytanie nie płaciło za zimny start.

        Własny Ollama: puste POST /api/generate. Inne serwery (llama-server) bez /api/generate:
        puste żądanie chat completion (mini) - samo wysłanie do serwera powoduje wczytanie modela.
        """
        if not self.model:
            return False
        try:
            requests.post(
                f"{self.base_url.removesuffix('/v1')}/api/generate",
                json={"model": self.model},
                timeout=300,
            ).raise_for_status()
            Logger.printInfo(f"Model {self.model} warmed up.")
            return True
        except Exception as exc:
            try:
                self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": "."}],
                    max_tokens=1,
                    stream=False,
                    extra_headers=self._extra_headers,
                )
                Logger.printInfo(f"Model {self.model} warmed up via chat completion.")
                return True
            except Exception as exc2:
                Logger.printWarning(f"Warmup pominięty (serwer bez /api/generate?): {exc}; fallback nieudany: {type(exc2).__name__}")
                return False

    @staticmethod
    def _ShortDescription(value: Any, limit: int = 60) -> str:
        # Skracanie opisów narzędzi ma jedno źródło (handlers.ToolHandle):
        # schema wysyłana modelowi, widok UI i meta-narzędzie list_tools skracają
        # opisy identycznie, więc „krótki opis” znaczy wszędzie to samo.
        return short_tool_description(value, limit)

    @classmethod
    def _CompactSchema(cls, schema: Any, depth: int = 0) -> dict[str, Any]:
        """Keep structure/types but drop long descriptions from tool schemas."""
        if depth > 20 or not isinstance(schema, dict):
            return {}
        result: dict[str, Any] = {}
        for key in (
            "type", "enum", "default", "minimum", "maximum", "format",
            "pattern", "minItems", "maxItems", "uniqueItems",
        ):
            value = schema.get(key)
            if isinstance(value, (str, int, float, bool, list)) or value is None:
                if value is not None:
                    result[key] = value
        properties = schema.get("properties")
        if isinstance(properties, dict):
            result["properties"] = {
                str(name): cls._CompactSchema(item, depth + 1)
                for name, item in properties.items()
                if isinstance(item, dict)
            }
        required = schema.get("required")
        if isinstance(required, list):
            result["required"] = [str(item) for item in required if isinstance(item, str)]
        items = schema.get("items")
        if isinstance(items, dict):
            result["items"] = cls._CompactSchema(items, depth + 1)
        elif isinstance(items, list):
            result["items"] = [
                cls._CompactSchema(item, depth + 1)
                for item in items
                if isinstance(item, dict)
            ]
        for key in ("anyOf", "oneOf", "allOf"):
            value = schema.get(key)
            if isinstance(value, list):
                result[key] = [
                    cls._CompactSchema(item, depth + 1)
                    for item in value
                    if isinstance(item, dict)
                ]
        additional = schema.get("additionalProperties")
        if isinstance(additional, (bool, dict)):
            result["additionalProperties"] = (
                cls._CompactSchema(additional, depth + 1)
                if isinstance(additional, dict) else additional
            )
        return result

    @classmethod
    def _CompactTools(cls, tools: list) -> list[dict[str, Any]]:
        compact: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue
            parameters = function.get("parameters")
            if not isinstance(parameters, dict):
                parameters = {"type": "object", "properties": {}, "required": []}
            compact.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": cls._ShortDescription(function.get("description")),
                    "parameters": cls._CompactSchema(parameters),
                },
            })
        return compact

    def _EstimateToolTokens(self, tools: list | None = None) -> int:
        if tools is None:
            tools = self.ToolsHandle.get_tools_list() if self.ToolsHandle is not None else []
        if not tools:
            return 0
        try:
            serialized = json.dumps(self._CompactTools(tools), ensure_ascii=False)
        except (TypeError, ValueError):
            return 0
        return max(0, len(serialized) // 4)

    def EnsureContextBudget(
        self,
        messages: list,
        summarizer: Optional[Callable[[list], Optional[str]]] = None,
        ratio: float = 1.0,
        reserve_tokens: Optional[int] = None,
    ) -> None:
        if not messages or self.model is None:
            return
        num_ctx = self.GetNumCtx()
        reserve = max(256, int(reserve_tokens or self.reserve_tokens))
        reserve = min(reserve, max(256, num_ctx // 2))
        tool_tokens = self._EstimateToolTokens()
        effective_ratio = max(0.5, min(3.0, float(ratio or 1.0)))
        available = num_ctx - reserve - 128 - tool_tokens
        budget = max(256, int(available / effective_ratio))
        history_tokens = Contx.ContextHandle.HistoryTokens(messages)
        Logger.printInfo(
            f"Context budget: num_ctx={num_ctx}, reserve={reserve}, "
            f"tool_tokens={tool_tokens}, message_tokens={history_tokens}, "
            f"budget={budget}"
        )
        if available <= 0:
            Logger.printWarning(
                "Kontekst modelu jest mniejszy niż rezerwa i schematy narzędzi; "
                "prompt może zostać przycięty."
            )

        # Wewnątrz budżetu - nic do robienia.
        if history_tokens <= budget:
            return

        # Przebij budgeta - odzysk: najpierw podsumowanie, potem Trim.
        if summarizer is not None:
            # Podsumowanie jako domyślny odzysk (droższy, ale tańszy długoterminowo).
            summarized, fits = Contx.ContextHandle.Summarize(messages, budget, summarizer)
            messages[:] = summarized
            if fits:
                Logger.printInfo(
                    "Stara historia zastąpiona podsumowaniem - kontekst mieści się w budżecie."
                )
                return
            Logger.printWarning(
                "Podsumowanie nie wystarczyło (LLM zwróciło None / nie mieści się w budżecie) - "
                f"przechodzę do przycięcia (budżet: {budget} tokenów, num_ctx: {num_ctx})."
            )

        # Fallback: Trim (rzuci stare, zachowuje ogon).
        new_history, removed, over_budget = Contx.ContextHandle.Trim(messages, budget)
        messages[:] = new_history
        if removed:
            Logger.printWarning(
                f"Kontekst przycięty: -{removed} wiadomości "
                f"(budżet: {budget} tokenów, num_ctx: {num_ctx})."
            )

        if over_budget:
            new_history, removed2 = Contx.ContextHandle.TrimHard(messages, budget)
            messages[:] = new_history
            if removed2:
                Logger.printWarning(
                    f"Ostateczne przycięcie kontekstu: -{removed2} wiadomości "
                    f"(budżet: {budget} tokenów, num_ctx: {num_ctx})."
                )

    def _Prepare(self, kwargs: dict[str, Any]):
        if self.model is None:
            Logger.printError(f"No model selected")
            raise RuntimeError("No model selected")

        extra_body = dict(kwargs.pop("extra_body", {}) or {})

        thinking = kwargs.pop("thinking", self.thinking)
        if thinking is not None:
            extra_body["think"] = thinking
            # Endpoint /v1 Ollamy ignoruje "think" - steruje się nim przez reasoning_effort.
            if thinking is False:
                # "none" is the OpenAI-standard disable value that API layers
                # validate against (the chat template's own 'off' keyword is
                # rejected with HTTP 400 by e.g. unsloth-studio) and it verifiably
                # stops reasoning_content chunks on the model server.
                extra_body["reasoning_effort"] = "none"
            elif isinstance(thinking, str):
                extra_body["reasoning_effort"] = thinking

        tools = kwargs.get("tools")
        if tools is None:
            tools = self.ToolsHandle.get_tools_list() if self.ToolsHandle is not None else []
        if tools:
            # Full schemas with long parameter descriptions do not fit a 4096-token
            # model together with the system prompt. Types/structure are enough.
            kwargs["tools"] = self._CompactTools(tools)

        Logger.printInfo(f"Sending request to {self.model}")
        return self.model, (extra_body or None), kwargs

    def Chat(self, messages, auto_budget: Optional[bool] = None, **kwargs):
        model, extra_body, kwargs = self._Prepare(kwargs)
        if auto_budget is None:
            auto_budget = self.auto_budget
        if auto_budget:
            self.EnsureContextBudget(messages)
        return self.client.chat.completions.create(
            model=model,
            messages=messages,
            stream=False,
            extra_body=extra_body,
            extra_headers=self._extra_headers,
            **kwargs,
        )

    def ChatNoTools(self, messages, **kwargs):
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=False,
            extra_headers=self._extra_headers,
            **kwargs,
        )

    def ChatStream(self, messages, auto_budget: Optional[bool] = None, **kwargs):
        model, extra_body, kwargs = self._Prepare(kwargs)
        if auto_budget is None:
            auto_budget = self.auto_budget
        if auto_budget:
            self.EnsureContextBudget(messages)
        return self.client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            extra_body=extra_body,
            extra_headers=self._extra_headers,
            **kwargs,
        )