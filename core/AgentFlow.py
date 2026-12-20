from __future__ import annotations

import handlers.ContextHandle as Contx
from core.PromptBuilder import (
    CROP_RULE, DETECTOR_POSITIONS, DETECTOR_QUERY_PROMPT, LOCATE_PROMPT, LocateFormatError,
)
from core.ModelProvider import ModelProvider, create_provider
from core.RuntimeConfig import RuntimeConfig
from handlers.ToolHandle import ToolHandle, use_tool_session
from core import Logger
from core.Attachments import prepare_image
from handlers.DetectorHandle import missing_dependencies, shared_detector
from core.AuditLog import AuditLog
from core.Interactions import (
    POLL_CANCELLED,
    POLL_PENDING,
    POLL_TIMEOUT,
    InteractionBroker,
    public_approval_event,
    public_question_event,
)
from core.ToolPolicy import PreparedToolCall, safe_arguments
import json
import queue
import re
import threading
import time
import uuid
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Optional

DEFAULT_TOOL_CHARS = 2000
MAX_CREATED_ATTACHMENTS = 4  # #70: limit obrazów z jednego wywołania narzędzia w zdarzeniu GUI
DEFAULT_TOOL_TIMEOUT = 10
LOCATE_TIMEOUT = 60  # #98: crop_image(object=...) czeka na odpowiedź modelu, nie tylko na dysk
DEFAULT_RESERVE_TOKENS = 8000
DEFAULT_RESPONSE_TIMEOUT = 300.0
DEFAULT_STREAM_IDLE_TIMEOUT = 30.0

_SEARCH_QUERY_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "by", "co", "czy", "do", "dla",
    "from", "gdzie", "how", "i", "in", "is", "it", "jak", "jaka", "jaki",
    "jakie", "które", "który", "która", "na", "of", "or", "oraz", "the",
    "to", "w", "what", "which", "with", "z", "za", "że",
}
_SEARCH_QUERY_SUFFIXES = (
    "ami", "ach", "owej", "owego", "owych", "owie", "owa", "owe", "owy",
    "ów", "om", "em", "ie", "i", "y", "a", "u", "ę", "ą", "s",
)


def _is_file_content_search_request(user_input) -> bool:
    if not isinstance(user_input, str):
        return False

    text = user_input.casefold()
    if "search_in_files" in text:
        return True

    has_search_action = re.search(
        r"\b(?:znajdź|znajdz|szuk\w*|wyszuk\w*|przeszuk\w*|"
        r"search\w*|find|locate|grep)\b",
        text,
    )
    has_file_scope = re.search(
        r"\b(?:plik\w*|projek\w*|repo\w*|readme|file\w*|project\w*|repository|"
        r"katalog\w*|folder\w*|directory|dysk\w*|drive)\b",
        text,
    )
    has_content_term = re.search(
        r"\b(?:tekst\w*|text\w*|treść|tresc|zawartość|zawartosc|fraz\w*|phrase\w*|"
        r"ciąg|ciag|string|literal\w*|exact\w*|dokładn\w*|dokladn\w*|"
        r"zawier\w*|contain\w*|występuj\w*|wystepuj\w*|occur\w*|"
        r"wartość|wartosc|value|linia|wiersz|line|dopasow\w*|wynik\w*)\b",
        text,
    )
    has_quoted_literal = re.search(
        r"`[^`\r\n]+`|\"[^\"\r\n]+\"|'[^'\r\n]+'", user_input
    )
    has_literal = (
        has_quoted_literal
        or re.search(
            r"(?<![A-Za-z0-9])_?[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b",
            user_input,
        )
    )

    has_filename = re.search(r"\b[\w.-]+\.[A-Za-z0-9]{1,6}\b", text)
    if has_search_action and has_filename and not has_content_term:
        return False
    if has_search_action and (has_content_term or (has_literal and has_file_scope)):
        return True

    is_factual_question = re.search(
        r"^\s*(?:(?:w\s+(?:którym|której|jakim|jakiej))|"
        r"jak|jaki|jaka|jakie|który|która|które|gdzie|co|"
        r"which|what|where|how)\b",
        text,
    )
    is_project_fact = re.search(
        r"\b(?:zmienn\w*|ustaw\w*|konfigur\w*|parametr\w*|limit\w*|"
        r"timeout\w*|token\w*|narzęd\w*|narzedz\w*|dozwol\w*|"
        r"katalog\w*|folder\w*|zapis\w*|wyszuk\w*|szuk\w*|"
        r"dopasow\w*|plik\w*|readme|projek\w*|repo\w*|kod\w*|"
        r"funkcj\w*|klas\w*)\b",
        text,
    )
    return bool(is_factual_question and is_project_fact) or bool(
        has_file_scope and has_literal
    )


def _extract_literal_search_query(user_input) -> Optional[str]:
    if not isinstance(user_input, str):
        return None
    for pattern in (r"`([^`\r\n]+)`", r'"([^"\r\n]+)"', r"'([^'\r\n]+)'"):
        for match in re.finditer(pattern, user_input):
            value = match.group(1).strip()
            if value and not (Path(value).is_absolute() or PureWindowsPath(value).is_absolute()):
                return value

    filenames = {
        stem
        for stem in re.findall(r"\b([\w.-]+)\.[A-Za-z0-9]{1,6}\b", user_input)
    }
    identifiers = [
        value
        for value in re.findall(
            r"(?<![A-Za-z0-9])_?[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b",
            user_input,
        )
        if value not in filenames
    ]
    return identifiers[0] if len(identifiers) == 1 else None


def _extract_literal_search_path(user_input: str, query: str) -> Optional[str]:
    quoted = re.findall(r'["`\']([^"`\'\r\n]+)["`\']', user_input)
    paths = [
        value.strip() for value in quoted
        if value.strip() != query and (
            Path(value.strip()).is_absolute()
            or PureWindowsPath(value.strip()).is_absolute()
        )
    ]
    without_quotes = re.sub(r'["`\'][^"`\'\r\n]+["`\']', '""', user_input)
    for match in re.finditer(r'(?<![\w:/\\])(?:[A-Za-z]:[\\/]|/)[^\s"\'`<>|]*', without_quotes):
        remainder = without_quotes[match.end():]
        next_word = re.match(r"\s+([^\s,;.!?\"'`]+)", remainder)
        if next_word and not re.fullmatch(
            r"(?:w|z|i|na|do|dla|oraz|który\w*|ktory\w*|gdzie|"
            r"tekst\w*|fraz\w*|zawier\w*|szuk\w*|znajdź|znajdz|"
            r"wyszuk\w*|przeszuk\w*|dokładn\w*|dokladn\w*|"
            r"in|with|for|and|containing|text|find|search)",
            next_word.group(1), re.I,
        ):
            raise ValueError("Ścieżki ze spacjami ujmij w cudzysłów.")
        paths.append(match.group())
    if not paths:
        drive = re.search(r"\b([A-Za-z]):(?=\s|$|[.,;])", user_input, re.I)
        if drive:
            return drive.group(1).upper() + ":\\"
        relative = re.search(
            r'\b(?:w|in)\s+(?:pliku|katalogu|folderze|file|directory|folder)\s+'
            r'["`\']?([^\s"`\',;]+)',
            user_input, re.I,
        )
        if relative and relative.group(1) != query:
            return relative.group(1)
        return None
    if len(paths) != 1:
        raise ValueError("Podaj jedną ścieżkę przeszukiwania.")
    return paths[0].rstrip(".,;")


def _markdown_code_span(text: str) -> str:
    backticks = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (backticks + 1)
    return f"{fence} {text} {fence}"


def _literal_search_fallback_terms(*texts: str) -> list[str]:
    candidates: dict[str, None] = {}
    for text in texts:
        if not isinstance(text, str):
            continue
        for word in re.findall(r"[^\W_]+", text.casefold()):
            if len(word) < 4 or word in _SEARCH_QUERY_STOP_WORDS:
                continue
            term = word
            for suffix in _SEARCH_QUERY_SUFFIXES:
                if term.endswith(suffix) and len(term) - len(suffix) >= 4:
                    term = term[:-len(suffix)]
                    break
            if len(term) >= 4 and term not in _SEARCH_QUERY_STOP_WORDS:
                candidates.setdefault(term, None)
    return sorted(candidates, key=len)[:5]


class StreamTimeoutError(RuntimeError):
    """Przerwanie strumienia modelu przez limit ciszy albo czasu odpowiedzi."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>.*\Z", re.IGNORECASE | re.DOTALL)
_TOOL_RETRY_NUDGE = (
    "Odpowiedz teraz użytkownikowi na podstawie powyższych wyników narzędzi. "
    "Nie kończ tury samym procesem myślenia ani pustą odpowiedzią. "
    "Jeśli narzędzie zwróciło błąd, wyjaśnij go i zaproponuj kolejny krok."
)
_TOOL_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL)
_TOOL_JSON_CORRECTION_NUDGE = (
    "Poprzednia odpowiedź opisała wywołanie narzędzia jako JSON w treści. "
    "Nie rób tego. Wywołaj narzędzie wyłącznie przez mechanizm tool_calls "
    "(function calling). Jeśli nie możesz, odpowiedz bez bloków JSON."
)

# #98: „wytnij/przytnij/wykadruj...” w poleceniu i brak odmowy albo pytania w krótkiej odpowiedzi.
_CROP_REQUEST_RE = re.compile(
    r"\b(?:(?:wy|przy)(?:tnij|tnie|ci[ąa][ćc])|(?:wy|s)?kadr(?:uj|owa[ćc])|crop(?:nij|uj))", re.IGNORECASE)
_CROP_REFUSAL_RE = re.compile(r"\b(?:nie|brak|niestety)\b|\?", re.IGNORECASE)
_CROP_ANNOUNCEMENT_MAX_CHARS = 300  # dłuższy tekst to odpowiedź, nie zapowiedź
# Jako wiadomość użytkownika: po systemowej qwen3.5 w 4 z 30 prób odsyłał pustą odpowiedź.
_CROP_RETRY_NUDGE = (
    "Wycięcie zostało tylko zapowiedziane, nic nie powstało. Wywołaj teraz narzędzie "
    "`crop_image` z parametrem object. Jeśli obiektu nie ma na zdjęciu, napisz to wprost."
)

CROP_LOCATORS = ("auto", "model", "detector")  # #108: wartości ustawienia crop_locator
# #108: najkrótszy bok ramki (ułamek obrazu). Mniejsza to prawie zawsze zły format, nie obiekt.
_MIN_BOX_SIDE = 0.005
_BOX_RE = re.compile(r"\[" + r"\s*,\s*".join([r"\s*(\d+(?:\.\d+)?)"] * 4) + r"\s*\]")


_JSON_OBJECT_RE = re.compile(r"\{.*?\}", re.DOTALL)


def _ParseDetectorQuery(text) -> Optional[tuple]:
    """(angielska nazwa, położenie albo None) z odpowiedzi na DETECTOR_QUERY_PROMPT (#108)."""
    for match in _JSON_OBJECT_RE.finditer(text if isinstance(text, str) else ""):
        try:
            data = json.loads(match.group(0))
        except ValueError:
            continue
        name = data.get("object") if isinstance(data, dict) else None
        if isinstance(name, str) and name.strip():
            position = str(data.get("position") or "").strip().lower()
            return " ".join(name.split()), position if position in DETECTOR_POSITIONS else None
    return None


def _ParseBox(text) -> Optional[tuple]:
    """Pierwsza poprawna ramka [x1, y1, x2, y2] w skali 0-1000 jako ułamki 0-1 (#98).

    None, gdy w odpowiedzi nie ma żadnej ramki (obiektu nie ma). LocateFormatError, gdy
    ramki są, ale żadna nie pasuje do skali 0-1000 (#108): piksele, ułamki 0-1, odwrócone
    albo zerowe krawędzie.
    """
    found_any = False
    for match in _BOX_RE.finditer(text if isinstance(text, str) else ""):
        found_any = True
        values = [float(value) for value in match.groups()]
        if max(values) <= 1:  # ułamki 0-1: po podzieleniu przez 1000 byłby wycinek na kilka pikseli
            continue
        x0, y0, x1, y1 = (value / 1000 for value in values)
        if x0 < x1 <= 1 and y0 < y1 <= 1 and min(x1 - x0, y1 - y0) >= _MIN_BOX_SIDE:
            return x0, y0, x1, y1
    if found_any:
        raise LocateFormatError(text)
    return None


def _ParseToolArguments(raw) -> dict:
    """Zgoda na argumenty toola: poprawny JSON, dict albo ucięty fragment (#51).

    Strumienie OpenAI-compatible (np. llama.cpp) wysyłają `arguments` kawałkami.
    Po scaleniu powinien być poprawnym JSONem; gdy model urwał generowanie w
    połowie obiektu, zamykanie całego turnu błędem jest gorsze niż pusty zestaw
    argumentów - tool z opcjonalnymi parametrami (inspect_image) dalej działa.
    """
    if isinstance(raw, dict):
        return dict(raw)
    if not isinstance(raw, str):
        return {}
    text = raw.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        Logger.printWarning(
            f"Argumenty toola nie są poprawnym JSONem ({text[:40]!r}) - traktuję jako {{}}."
        )
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _MergeToolCallFragment(slots: dict, order: list, fragment) -> None:
    """Scal jeden fragment strumienia `tool_calls` w cały call (#51).

    Kawałki tego samego wywołania przychodzą z tym samym `index`, a id/nazwa są
    tylko w pierwszym z nich. Traktowanie każdego fragmentu jako osobnego toola
    (stare `tool_calls.extend(tc)`) dawało ucięty JSON i `json.JSONDecodeError`
    - cały turn ginął jako "Błąd modelu.".
    """
    function = getattr(fragment, "function", None)
    name_piece = (getattr(function, "name", "") or "") if function is not None else ""
    args_piece = (getattr(function, "arguments", "") or "") if function is not None else ""
    if isinstance(args_piece, dict):  # server zwraca obiekt zamiast stringu
        args_piece = json.dumps(args_piece)
    call_id = getattr(fragment, "id", None) or ""

    index = getattr(fragment, "index", None)
    if isinstance(index, bool) or not isinstance(index, int):
        # Server bez `index`: nowy call rozpoznajemy po id albo nazwie.
        index = len(order) if (call_id or name_piece) else (order[-1] if order else 0)

    slot = slots.get(index)
    if slot is None:
        slots[index] = {
            "id": call_id or f"call_{index}",
            "type": "function",
            "function": {"name": name_piece, "arguments": args_piece},
        }
        order.append(index)
        return

    if call_id and not slot["id"]:
        slot["id"] = call_id
    if name_piece:
        slot["function"]["name"] += name_piece  # nazwa też może być strugana
    if args_piece:
        slot["function"]["arguments"] += args_piece


class AgentFlow:
    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        key: str = "ollam",
        max_iterations: int = 10,
        system_prompt: Optional[str] = None,
        reserve_tokens: int = 1024,
        max_tool_calls: int = 15,
        tool_chars: int = DEFAULT_TOOL_CHARS,
        auto_budget: bool = True,
        *,
        tool_handle: ToolHandle | None = None,
        provider: ModelProvider | None = None,
        message_resolver: Optional[Callable[[list], list]] = None,
        interaction_broker: InteractionBroker | None = None,
        audit_log: AuditLog | None = None,
        max_response_tokens: int = 0,
        response_timeout: float = DEFAULT_RESPONSE_TIMEOUT,
        stream_idle_timeout: float = DEFAULT_STREAM_IDLE_TIMEOUT,
        tool_timeout: float | None = None,
        crop_locator: str = "model",
    ):
        # #108: kto szuka ramki przy crop_image(object=...): 'model', 'detector' albo 'auto'.
        # Domyślnie 'model', jak przed #108; aplikacja podaje wartość z ustawień (domyślnie 'auto').
        if crop_locator not in CROP_LOCATORS:
            raise ValueError(f"crop_locator musi być jednym z: {', '.join(CROP_LOCATORS)}")
        self.crop_locator = crop_locator
        self.detector = None  # ObjectDetector; leniwie shared_detector(), testy podstawiają atrapę
        if provider is not None and tool_handle is None:
            tool_handle = provider.ToolsHandle
        self.tools = tool_handle if tool_handle is not None else ToolHandle()
        if provider is not None and provider.ToolsHandle is not self.tools:
            raise ValueError('Provider i agent muszą używać tego samego rejestru narzędzi.')
        self.ollama = provider if provider is not None else create_provider(
            RuntimeConfig(endpoint=base_url, api_key=key), self.tools
        )


        if provider is None:
            self.ollama.reserve_tokens = max(256, int(reserve_tokens))
            self.ollama.auto_budget = bool(auto_budget)

        self.num_ctx = 0
        self.last_prompt_tokens: Optional[int] = None
        self.reserve_tokens = max(256, int(reserve_tokens))
        self.max_context_tokens = 2048
        self.max_tool_calls = max(1, int(max_tool_calls))
        self.tool_chars = max(1, int(tool_chars))
        # 0 = auto: dotychczasowe reserve_tokens. Wartość dodatnia to twardy
        # limit tokenów odpowiedzi niezależny od rozmiaru kontekstu.
        self.max_response_tokens = max(0, int(max_response_tokens))
        self.response_timeout = max(0.1, float(response_timeout))
        self.stream_idle_timeout = max(0.1, float(stream_idle_timeout))
        self.tool_timeout = None if tool_timeout is None else max(0.1, float(tool_timeout))

        self.context: list = []
        if system_prompt:
            Contx.ContextHandle.Append(
                self.context, Contx.ContextHandle.Create(system_prompt, role="system")
            )

        self.max_iterations = max(1, int(max_iterations))

        self._token_ratio = 1.0
        self._last_answer: Optional[str] = None
        self._last_search_result: Optional[str] = None
        self._last_search_query = ""
        self._last_search_path: Optional[str] = None
        self._total_tool_calls_count = 0

        # #51 (obrazy/załączniki):
        # - message_resolver: zamienia referencje {'type':'attachment','id':...} na parts
        #   image_url z data URL. Wywoływany TYLKO przy budowaniu payloadu, więc w
        #   self.context nigdy nie lądują base64 ani ścieżki z dysku.
        # - session_scope: {'chat_id', 'attachment_store'} przekazywane narzędziom
        #   (tools/ImageTools.py) przez handlers.ToolHandle.current_tool_session().
        self.message_resolver = message_resolver
        self.session_scope: Optional[dict] = None
        # #risk/approvals: broker współdzielony przez GUI, CLI i API; audit jest
        # opcjonalny, żeby bezpośrednie użycie biblioteki nie tworzyło plików.
        self.interaction_broker = interaction_broker
        self.audit_log = audit_log
        self.run_id: str = uuid.uuid4().hex
        self._run_id_preassigned = False
        self._tool_limit_reached = False

        Logger.printInfo(
            f"AgentFlow init: num_ctx={self.num_ctx}, reserve={self.reserve_tokens}, "
            f"max_context={self.max_context_tokens} tokens, iter <= {self.max_iterations}"
        )
    def RefreshModelContext(self) -> None:
        """Refresh context limits from the currently loaded Ollama model."""

        num_ctx = int(self.ollama.GetNumCtx())

        if num_ctx <= 0:
            raise RuntimeError("Invalid context size reported by Ollama.")

        changed = num_ctx != self.num_ctx

        self.num_ctx = num_ctx
        # Reserve must leave room for the prompt and tool schemas. A fixed 8000
        # on a 4096-token model makes the context budget negative and trims the
        # user message/tool instructions.
        reserve = max(256, min(DEFAULT_RESERVE_TOKENS, int(num_ctx * 0.25)))
        reserve = min(reserve, max(256, num_ctx // 2))
        self.reserve_tokens = reserve
        self.max_context_tokens = max(512, self.num_ctx - self.reserve_tokens)
        if hasattr(self.ollama, "reserve_tokens"):
            self.ollama.reserve_tokens = self.reserve_tokens

        if changed:
            Logger.printInfo(
                f"Model context initialized: num_ctx={self.num_ctx}, "
                f"reserve={self.reserve_tokens}, "
                f"max_context={self.max_context_tokens}"
            )

    def _MaxTokens(self) -> int:
        return self.max_response_tokens or self.reserve_tokens

    def _SearchToolConfig(
        self, user_input
    ) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
        if not _is_file_content_search_request(user_input):
            return None
        for tool in self.tools.get_tools_list():
            function = tool.get("function")
            if isinstance(function, dict) and function.get("name") == "search_in_files":
                return [tool], {
                    "type": "function",
                    "function": {"name": "search_in_files"},
                }
        return None

    def _CreateLiteralSearchCall(self, query: str, path: str | None = None) -> dict:
        call_id = f"call_{uuid.uuid4().hex}"
        arguments = {"text": query}
        if path is not None:
            arguments["path"] = path
        Contx.ContextHandle.Append(
            self.context,
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "search_in_files",
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }],
            },
        )
        return {"id": call_id, "name": "search_in_files", "args": arguments}

    @staticmethod
    def _SearchResultHasNoMatches(raw_result: str | None) -> bool:
        try:
            response = json.loads(raw_result)
        except (TypeError, ValueError):
            return False
        if not isinstance(response, dict) or not response.get("success"):
            return False
        result = response.get("result")
        matches = result.get("matches") if isinstance(result, dict) else None
        return isinstance(matches, list) and not matches and not result.get("truncated")

    def _RetrySearchWithLiteralTerms(
        self,
        user_input,
        search_tool_config,
        *,
        interactive: bool,
    ):
        if not search_tool_config or not self._SearchResultHasNoMatches(
            self._last_search_result
        ):
            return

        initial_query = self._last_search_query
        for term in _literal_search_fallback_terms(user_input, initial_query):
            if term.casefold() == initial_query.casefold():
                continue
            call = self._CreateLiteralSearchCall(term, self._last_search_path)
            for event in self._ExecuteToolCalls([call], interactive=interactive):
                yield event
            if not self._SearchResultHasNoMatches(self._last_search_result):
                return

    def _PreservePartialAnswer(self, answer: str) -> bool:
        """Zapisz widoczną część odpowiedzi po timeoucie/urwanym strumieniu.

        Dzięki temu kolejna tura ma spójny kontekst (user -> assistant), zamiast
        dwóch wiadomości użytkownika pod rząd.
        """
        if not self._VisibleText(answer):
            return False
        Contx.ContextHandle.Add(self.context, answer, role="assistant")
        self._last_answer = answer
        return True

    def _SummarizeOldHistory(self, old_messages: list) -> Optional[str]:
        summary_budget = max(1024, int(self.num_ctx * 7 // 8))
        prefix, _ = Contx.ContextHandle.TrimHard(old_messages, summary_budget)
        try:
            response = self.ollama.Chat(
                messages=[
                    Contx.ContextHandle.Create(
                        "Stary fragment rozmowy przed ostatnim pytaniem użytkownika. "
                        "Zachowaj najważniejsze fakty, nazwy narzędzi i ich wyniki, otwarte wątki. "
                        "Odpowiedz wyłącznie podsumowaniem, bez nowych informacji.",
                        role="system",
                    ),
                ] + prefix,
                max_tokens=max(128, min(self.reserve_tokens, self.num_ctx // 8)),
                temperature=0.2,
                auto_budget=False,
            )
        except Exception as exc:
            Logger.printError(f"Błąd podsumowania: {exc}")
            return None
        return (response.choices[0].message.content or "").strip() or None

    def _CalibrateTokens(self, messages: list, response) -> None:
        try:
            usage = getattr(response, "usage", None)
            if not usage:
                return
            actual_prompt = getattr(usage, "prompt_tokens", None)
            actual_completion = getattr(usage, "completion_tokens", None)
        except Exception:
            return

        if not actual_prompt:
            return

        self.last_prompt_tokens = int(actual_prompt)
        est = Contx.ContextHandle.HistoryTokens(messages)
        if not est:
            return

        raw_ratio = actual_prompt / est
        ratio = max(0.5, min(3.0, raw_ratio))
        self._token_ratio = (self._token_ratio + ratio) / 2
        
        comp_info = f", completion_tokens={actual_completion}" if actual_completion is not None else ""
        Logger.printInfo(
            f"Korekta estymacji tokenów: ratio={self._token_ratio:.2f} "
            f"(prompt_tokens={actual_prompt}{comp_info}, estymacja={est})"
        )

    def _ApiMessages(self, messages: list) -> list:
        """Kopia `messages` gotowa dla API (#51); oryginał NIE jest mutowany.

        Zwraca oryginalną listę, gdy resolver nie jest ustawiony (message text-only).
        Błąd resolvera (np. AttachmentError – załącznik z innego czatu) propaguje do
        AgentAdapter, który zamienia go na czytelny event 'error'.
        """
        resolver = self.message_resolver
        if resolver is None:
            return messages
        resolved = resolver(messages)
        return resolved if isinstance(resolved, list) else messages

    def _RunToolWithScope(self, name: str, args: dict) -> str:
        """Woła tool z zakresem sesji ustawionym w tym samym wątku (#51).

        Wątki ThreadPoolExecutor nie widzą ContextVarów ustawionych w wątku
        requestowym, dlatego scope musi być ustawiony inside this callable.
        """
        with use_tool_session(self.session_scope):
            return self.tools.execute_tool(name, args)


    def _CanCropImages(self) -> bool:
        """Czy w rozmowie są obrazy, a agent ma narzędzie `crop_image` (#98)."""
        get_spec = getattr(self.tools, "get_tool_spec", None)
        has_images = any(
            isinstance(part, dict) and part.get("type") == "attachment"
            for message in self.context if isinstance(message.get("content"), list)
            for part in message["content"]
        )
        return bool(has_images and callable(get_spec) and get_spec("crop_image"))


    def _OnlyAnnouncedCrop(self, user_input, answer: str) -> bool:
        """Użytkownik prosił o wycięcie, a model skończył na zapowiedzi (#98)."""
        if isinstance(user_input, list):
            user_input = " ".join(
                str(part.get("text", "")) for part in user_input if isinstance(part, dict)
            )
        text = self._VisibleText(answer)
        return (
            0 < len(text) <= _CROP_ANNOUNCEMENT_MAX_CHARS
            and bool(_CROP_REQUEST_RE.search(user_input or ""))
            and not _CROP_REFUSAL_RE.search(text)
            and self._CanCropImages()
        )


    def _PayloadMessages(self) -> list:
        """Kontekst gotowy dla API; przy obrazach z zasadą wycinania w prompcie (#98)."""
        messages = list(self.context)
        if self._CanCropImages():
            if self._UsesDetector():
                self._Detector().preload()  # #108: w tle, zanim model poprosi o wycięcie
            if messages[0].get("role") == "system":
                messages[0] = {
                    **messages[0],
                    "content": f"{messages[0]['content']}\n\n{CROP_RULE}"
                }
            else:
                messages.insert(0, Contx.ContextHandle.Create(CROP_RULE))
        return list(self._ApiMessages(messages))

    def _UsesDetector(self) -> bool:
        """Czy ramki szuka osobny detektor (#108): 'detector' zawsze, 'auto' gdy jest zainstalowany."""
        if self.crop_locator == "detector":
            return True
        return self.crop_locator == "auto" and not missing_dependencies()

    def _Detector(self):
        if self.detector is None:
            self.detector = shared_detector()
        return self.detector

    def LocateObject(self, attachment_id: str, description: str) -> Optional[tuple]:
        """Ramka opisanego obiektu jako ułamki 0-1 (x0, y0, x1, y1) albo None (#98, #108).

        Szuka jej detektor albo model czatu, zależnie od ustawienia crop_locator. W trybie
        'auto' błąd detektora (np. brak internetu przy pierwszym pobraniu) kończy się
        pytaniem do modelu; w trybie 'detector' wraca do narzędzia jako błąd.
        """
        if self._UsesDetector():
            try:
                return self._LocateWithDetector(attachment_id, description)
            except Exception as error:
                if self.crop_locator == "detector":
                    raise
                Logger.printWarning(f"Detektor obiektów zawiódł ({type(error).__name__}) - pytam model.")
        return self._LocateWithModel(attachment_id, description)

    def _LocateWithDetector(self, attachment_id: str, description: str) -> Optional[tuple]:
        scope = self.session_scope or {}
        data = scope["attachment_store"].read_bytes(scope.get("chat_id"), attachment_id)
        payload, _, _, _ = prepare_image(data)  # ten sam obraz co dla modelu: najdłuższy bok <= 2048
        query, position = self._DetectorQuery(description)
        return self._Detector().locate(payload, query, position)

    def _DetectorQuery(self, description: str) -> tuple:
        """Angielska nazwa obiektu i położenie z polskiego opisu (#108), osobnym zapytaniem bez obrazu.

        Gdy model nie odda poprawnego JSON-a, detektor dostaje opis bez zmian.
        """
        prompt = DETECTOR_QUERY_PROMPT.format(description=description)
        answer = self._AskNoTools([{"role": "user", "content": prompt}], max_tokens=100)
        parsed = _ParseDetectorQuery(answer)
        if parsed is None:
            Logger.printWarning("Model nie podał angielskiej nazwy obiektu - detektor dostaje opis bez zmian.")
            return description, None
        return parsed

    def _AskNoTools(self, messages: list, max_tokens: int) -> str:
        """Krótkie zapytanie bez narzędzi i thinkingu, temperatura 0 (#98)."""
        base = {"messages": messages, "max_tokens": max_tokens, "temperature": 0}
        try:
            response = self.ollama.ChatNoTools(
                **base, extra_body={"think": False, "reasoning_effort": "none"})
        except Exception:
            response = self.ollama.ChatNoTools(**base)
        return response.choices[0].message.content

    def _LocateWithModel(self, attachment_id: str, description: str) -> Optional[tuple]:
        """Pytamy ten sam model, ale bez historii, prompta agenta i narzędzi (#98): w środku
        rozmowy zgadywał współrzędne, a na samo pytanie o ramkę odpowiada dokładnie."""
        messages = self._ApiMessages([{"role": "user", "content": [
            {"type": "attachment", "id": attachment_id},
            {"type": "text", "text": LOCATE_PROMPT.format(description=description)},
        ]}])
        return _ParseBox(self._AskNoTools(messages, max_tokens=300))


    def _RunPreparedWithScope(self, prepared: PreparedToolCall, cancel: threading.Event) -> str:
        scope = self.session_scope

        # Obsługa lokalizowania obiektów na potrzeby crop_image (#98).
        if scope and self.message_resolver is not None and prepared.spec.source == "builtin":
            scope = {**scope, "locate_object": self.LocateObject}

        # Obsługa anulowania i timeoutu wyszukiwania plików.
        if prepared.name == "search_in_files":
            scope = dict(scope or {})
            scope["_search_cancel"] = cancel
            timeout = float(self.tool_timeout or DEFAULT_TOOL_TIMEOUT)
            scope["_search_deadline"] = (
                time.monotonic() + timeout - min(0.1, timeout * 0.1)
            )


        with use_tool_session(scope):
            return self.tools.execute_prepared(prepared)

    def _ChatId(self) -> Optional[str]:
        return (self.session_scope or {}).get("chat_id")

    def _PrepareCall(self, name: str, args: dict) -> Optional[PreparedToolCall]:
        prepare = getattr(self.tools, "prepare_tool_call", None)
        if not callable(prepare):
            return None
        return prepare(name, args)

    def _ToolFields(self, prepared: Optional[PreparedToolCall], name: str = "") -> dict:
        if prepared is None:
            return {"tool": name, "source": "builtin", "server": None, "risk": []}
        return {
            "tool": prepared.name,
            "source": prepared.spec.source,
            "server": prepared.spec.server,
            "risk": list(prepared.risk),
        }

    TOOL_RESULT_PREVIEW_LIMIT = 8000

    def _ToolResultPreview(self, raw_result) -> dict:
        """Fragment wyjścia narzędzia do zdarzenia tool_result.

        GUI pokazuje go w podglądzie po kliknięciu pigułki narzędzia. Bardzo
        długie wyjścia obcinamy - pełny wynik i tak trafia do kontekstu modelu
        przez _AddToolResult.
        """
        if raw_result is None:
            return {}
        text = raw_result if isinstance(raw_result, str) else json.dumps(
            raw_result, ensure_ascii=False
        )
        limit = self.TOOL_RESULT_PREVIEW_LIMIT
        if len(text) > limit:
            text = text[:limit] + f"\n… [obcięto {len(text) - limit} znaków]"
        return {"result": text}

    def _CreatedAttachments(self, prepared: PreparedToolCall, raw_result: str) -> list[dict]:
        """Metadane załączników utworzonych przez narzędzie - do zdarzenia tool_result (#70).

        Narzędzie zgłasza je w ``result.created_attachment_ids``. Ufamy tylko
        wbudowanym narzędziom i tylko ID, które istnieją w magazynie bieżącego
        czatu; na zewnątrz idą wyłącznie metadane, nigdy ścieżki.
        """
        if prepared.spec.source != "builtin":
            return []
        scope = self.session_scope or {}
        store, chat_id = scope.get("attachment_store"), scope.get("chat_id")
        if store is None or chat_id is None:
            return []
        try:
            payload = json.loads(raw_result)
        except (TypeError, ValueError):
            return []
        result = payload.get("result") if isinstance(payload, dict) else None
        ids = result.get("created_attachment_ids") if isinstance(result, dict) else None
        if not isinstance(ids, list):
            return []
        created: list[dict] = []
        for attachment_id in ids[:MAX_CREATED_ATTACHMENTS]:
            try:
                attachment = store.get(chat_id, attachment_id)
            except (ValueError, OSError):
                continue
            created.append({
                "id": attachment.id,
                "name": attachment.name,
                "mime_type": attachment.mime,
                "width": attachment.width,
                "height": attachment.height,
            })
        return created

    def _AddToolResult(self, call: dict, raw_result: str) -> None:
        if call.get("name") == "search_in_files":
            self._last_search_result = raw_result
            args = call.get("args")
            query = args.get("text") if isinstance(args, dict) else None
            self._last_search_query = query if isinstance(query, str) else ""
            path = args.get("path") if isinstance(args, dict) else None
            self._last_search_path = path if isinstance(path, str) else None

        budget = max(1, int(getattr(self, "tool_chars", DEFAULT_TOOL_CHARS)))
        result, truncated = Contx.ContextHandle.TruncateJson(
            raw_result, budget // 4
        )
        if truncated:
            Logger.printWarning(
                f"Wynik toola '{call['name']}' ograniczony do {budget} "
                f"znaków (oznaczenie 'truncated')."
            )
        Contx.ContextHandle.Add(
            self.context, result, role="tool", tool_call_id=call["id"]
        )

    @staticmethod
    def _FormatLiteralSearchResult(raw_result: str, query: str) -> Optional[str]:
        try:
            response = json.loads(raw_result)
        except (TypeError, ValueError):
            return None
        if not isinstance(response, dict):
            return None
        if not response.get("success"):
            error = response.get("error") or "Nieznany błąd narzędzia."
            return f"Wyszukiwanie nie powiodło się: {_markdown_code_span(str(error))}"

        result = response.get("result")
        if not isinstance(result, dict):
            return None

        matches = result.get("matches")
        if not isinstance(matches, list):
            return None

        searched_files = result.get("searched_files_count", 0)
        if not matches:
            answer = (
                f"Brak dokładnych dopasowań dla {query!r} "
                f"(liczba przeszukanych plików: {searched_files})."
            )
            skipped = result.get("skipped_files_count", 0)
            if skipped:
                answer += f" Pominięto plików: {skipped}."
            if result.get("truncated"):
                answer += " Wyszukiwanie nie zostało ukończone; wyniki są niepełne."
            return answer

        lines = [f"Dokładne trafienia dla {query!r}:"]
        for match in matches[:20]:
            if not isinstance(match, dict):
                return None
            path = match.get("path")
            line_number = match.get("line_number")
            line = match.get("line")
            if (
                not isinstance(path, str)
                or isinstance(line_number, bool)
                or not isinstance(line_number, int)
                or not isinstance(line, str)
            ):
                return None
            lines.extend((f"- {_markdown_code_span(f'{path}:{line_number}')}", f"  {line}"))

        remaining = len(matches) - 20
        if remaining > 0:
            lines.append(f"... oraz {remaining} dalszych trafień.")
        if result.get("truncated"):
            lines.append("Wyniki są ograniczone; mogą istnieć dalsze trafienia.")
        if result.get("skipped_files_count", 0):
            lines.append(f"Pominięto plików lub katalogów: {result['skipped_files_count']}.")
        return "\n".join(lines)

    @staticmethod
    def _ToolSucceeded(raw_result: str) -> bool:
        try:
            payload = json.loads(raw_result)
        except (TypeError, ValueError):
            return True
        return bool(payload.get("success")) if isinstance(payload, dict) else True

    @staticmethod
    def _VisibleText(text: str | None) -> str:
        """Text left after removing encapsulated reasoning blocks."""
        if not isinstance(text, str):
            return ""
        text = _THINK_BLOCK_RE.sub("", text)
        text = _THINK_OPEN_RE.sub("", text)
        return text.strip()

    def _ExtractToolJson(self, text: str | None) -> tuple[str, dict] | None:
        """Detect a textual tool-call JSON written into the answer content."""
        if not isinstance(text, str) or "{" not in text:
            return None

        candidates: list = []
        fenced = _TOOL_JSON_FENCE_RE.search(text)
        if fenced:
            candidates.append(fenced.group(1))
        stripped = text.strip()
        if stripped.startswith("{"):
            candidates.append(stripped)

        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char != "{":
                continue
            try:
                candidate, _end = decoder.raw_decode(text[index:])
            except ValueError:
                continue
            candidates.append(candidate)

        for candidate in candidates:
            if isinstance(candidate, str):
                try:
                    obj = json.loads(candidate)
                except ValueError:
                    continue
            else:
                obj = candidate
            if not isinstance(obj, dict):
                continue
            function = obj.get("function") if isinstance(obj.get("function"), dict) else {}
            name = obj.get("tool") or obj.get("name") or function.get("name")
            if "arguments" in obj:
                arguments = obj.get("arguments")
            elif "parameters" in obj:
                arguments = obj.get("parameters")
            else:
                arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = None
            if not isinstance(name, str) or not name or not isinstance(arguments, dict):
                continue
            get_spec = getattr(self.tools, "get_tool_spec", None)
            if callable(get_spec) and get_spec(name) is None:
                continue
            return name, arguments
        return None

    def _RetryToolJsonMessage(self, answer: str):
        """One corrective completion with tools enabled (non-streaming Run)."""
        chat = getattr(self.ollama, "Chat", None)
        if not callable(chat):
            return None
        messages = self._PayloadMessages()
        # Nie wstawiamy pełnej błędnej odpowiedzi: zajmowałaby cenne tokeny
        # i często prowokowała model do dalszego rozpisywania JSON-a.
        messages.append(Contx.ContextHandle.Create(_TOOL_JSON_CORRECTION_NUDGE, role="system"))
        try:
            response = chat(messages=messages, max_tokens=self._MaxTokens())
            return response.choices[0].message
        except Exception:
            Logger.printWarning("Ponowienie po tekstowym tool callu nie powiodło się.")
            return None

    def _RetryAfterTools(self) -> str:
        """One non-tool completion after a tool result produced no visible answer."""
        chat_no_tools = getattr(self.ollama, "ChatNoTools", None)
        if not callable(chat_no_tools):
            Logger.printWarning(
                "Provider nie obsługuje ChatNoTools; nie można ponowić odpowiedzi po narzędziu."
            )
            return ""
        messages = self._PayloadMessages()
        messages.append(Contx.ContextHandle.Create(_TOOL_RETRY_NUDGE, role="system"))
        base = {"messages": messages, "max_tokens": self._MaxTokens()}
        try:
            # Wyłączamy thinking, jeśli provider to obsługuje. Gdy endpoint odrzuci
            # extra_body, ponawiamy zwykłym wywołaniem bez narzędzi.
            try:
                response = chat_no_tools(
                    **base,
                    extra_body={"think": False, "reasoning_effort": "none"},
                )
            except Exception:
                response = chat_no_tools(**base)
            content = response.choices[0].message.content
        except Exception:
            Logger.printWarning("Ponowienie odpowiedzi po użyciu narzędzia nie powiodło się.")
            return ""
        if not isinstance(content, str):
            return ""
        return content if self._VisibleText(content) else ""

    def _ChatStreamWithWatchdog(self, messages: list, **kwargs):
        """Iteruj strumień providera z limitem ciszy i łącznym limitem czasu.

        Provider może zawiesić się przed pierwszym chunkiem albo przestać
        wysyłać dane bez zamykania połączenia. Wątek roboczy jest daemonem, więc
        porzucony odczyt nie blokuje zamknięcia CLI/GUI ani procesu.
        """
        chunks: queue.Queue = queue.Queue()
        stop = threading.Event()
        stream_holder: list = []

        def worker() -> None:
            try:
                stream = self.ollama.ChatStream(messages=messages, **kwargs)
                stream_holder.append(stream)
                for chunk in stream:
                    if stop.is_set():
                        break
                    chunks.put(("chunk", chunk))
                chunks.put(("end", None))
            except BaseException:
                chunks.put(("error", None))

        thread = threading.Thread(
            target=worker, name="agent-chat-stream", daemon=True
        )
        thread.start()
        deadline = time.monotonic() + self.response_timeout
        last_chunk_at = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                total_left = deadline - now
                if total_left <= 0:
                    raise StreamTimeoutError(
                        "timeout",
                        "Przekroczono limit czasu odpowiedzi "
                        f"({self.response_timeout:.0f} s).",
                    )
                idle_left = self.stream_idle_timeout - (now - last_chunk_at)
                if idle_left <= 0:
                    raise StreamTimeoutError(
                        "idle_timeout",
                        "Model nie wysyłał odpowiedzi przez "
                        f"{self.stream_idle_timeout:.0f} s.",
                    )
                try:
                    kind, payload = chunks.get(
                        timeout=min(idle_left, total_left)
                    )
                except queue.Empty:
                    continue
                if kind == "chunk":
                    last_chunk_at = time.monotonic()
                    yield payload
                elif kind == "error":
                    raise RuntimeError("Strumień modelu został przerwany.")
                else:
                    return
        finally:
            stop.set()
            for stream in stream_holder:
                close = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass


    def _RunWithTimeout(
        self, function, *args, cancellation=None, minimum: float = 0
    ) -> tuple[bool, str | None]:

        """Uruchom narzędzie bez blokowania agenta na zawieszonym workerze.

        Wątek jest daemonem, a wynik po timeoucie jest celowo ignorowany.
        Dzięki temu późny worker nie modyfikuje kontekstu i nie opóźnia
        zamknięcia procesu.
        """
        results: queue.Queue = queue.Queue(maxsize=1)

        def worker() -> None:
            try:
                results.put((True, function(*args)))
            except BaseException:
                results.put((False, None))

        thread = threading.Thread(
            target=worker, name="agent-tool-worker", daemon=True
        )
        thread.start()
        timeout = (
            float(self.tool_timeout)
            if self.tool_timeout is not None
            else float(DEFAULT_TOOL_TIMEOUT)
        )
        try:
            return results.get(timeout=max(timeout, minimum))
        except queue.Empty:
            if cancellation is not None:
                cancellation.set()
            return False, None

    def _AuditDecision(
        self,
        prepared: PreparedToolCall,
        *,
        decision: str,
        reason: str,
        approval_id: str | None = None,
        code: str | None = None,
    ) -> None:
        if self.audit_log is None:
            return
        self.audit_log.decision(
            tool=prepared.name,
            risk=prepared.risk,
            decision=decision,
            reason=reason,
            chat_id=self._ChatId(),
            run_id=self.run_id,
            approval_id=approval_id,
            source=prepared.spec.source,
            policy=prepared.policy,
            code=code,
        )

    def _AuditDestructive(
        self,
        prepared: PreparedToolCall,
        *,
        phase: str,
        approval_id: str | None = None,
        decision: str | None = None,
        success: bool | None = None,
        duration_ms: int | None = None,
    ) -> None:
        if self.audit_log is None or not prepared.spec.destructive:
            return
        self.audit_log.destructive(
            tool=prepared.name,
            risk=prepared.risk,
            phase=phase,
            chat_id=self._ChatId(),
            run_id=self.run_id,
            approval_id=approval_id,
            decision=decision,
            success=success,
            duration_ms=duration_ms,
        )

    def _WaitForInteraction(self, pending, event_type: str):
        """Yield heartbeats while waiting; return the terminal decision/answer."""
        while True:
            state = self.interaction_broker.poll(pending)
            if state == POLL_PENDING:
                yield {
                    "type": event_type,
                    "id": pending.id,
                    "expires_in": pending.expires_in,
                }
                time.sleep(0.5)
                continue
            return state

    def _DeniedTool(
        self,
        prepared: PreparedToolCall,
        code: str,
        message: str,
        *,
        approval_id: str | None = None,
        reason: str = "policy",
    ) -> str:
        self._AuditDecision(
            prepared,
            decision="deny",
            reason=reason,
            approval_id=approval_id,
            code=code,
        )
        return self.tools.denial_json(
            prepared, code, message, approval_id=approval_id
        )

    def _HandleQuestion(self, prepared: PreparedToolCall, interactive: bool):
        """Yield interaction events and return a JSON tool result."""

        arguments = prepared.arguments
        question = arguments.get("question")
        raw_options = arguments.get("options")
        header = arguments.get("header") or ""
        allow_custom = arguments.get("allow_custom", True)

        if not isinstance(question, str) or not question.strip():
            raw = json.dumps(
                {"success": False, "error": "Pytanie nie może być puste.", "result": None},
                ensure_ascii=False,
            )
            yield {
                "type": "tool_result",
                "status": "error",
                **self._ToolFields(prepared),
            }
            return raw

        options = []
        if isinstance(raw_options, (list, tuple)):
            for item in raw_options:
                if isinstance(item, str) and item.strip():
                    options.append(item.strip())
        if len(options) < 2:
            raw = json.dumps(
                {
                    "success": False,
                    "error": "Narzędzie ask_user wymaga od 2 do 6 niepustych opcji.",
                    "result": None,
                },
                ensure_ascii=False,
            )
            yield {
                "type": "tool_result",
                "status": "error",
                **self._ToolFields(prepared),
            }
            return raw
        options = options[:6]

        if not interactive or self.interaction_broker is None:
            raw = self.tools.denial_json(
                prepared,
                "question_unavailable",
                "Pytanie do użytkownika nie jest dostępne w trybie niestrumieniowym.",
            )
            yield {
                "type": "tool_result",
                "status": "denied",
                "code": "question_unavailable",
                **self._ToolFields(prepared),
            }
            return raw

        safe = safe_arguments(prepared.spec, prepared.arguments)
        safe_question = str(safe.get("question") or question).strip()
        safe_options = [
            str(item) for item in (safe.get("options") or options) if str(item).strip()
        ] or options
        safe_header = str(safe.get("header") or header).strip()

        yield {"type": "tool_start", **self._ToolFields(prepared)}
        pending = self.interaction_broker.register_question(
            question=safe_question,
            options=safe_options,
            header=safe_header,
            allow_custom=bool(allow_custom),
            chat_id=self._ChatId(),
            run_id=self.run_id,
        )
        yield public_question_event(pending)
        state = yield from self._WaitForInteraction(pending, "question_pending")

        if isinstance(state, dict) and not state.get("cancelled"):
            answer = str(state.get("answer") or "").strip()
            option = state.get("option")
            result: dict = {"answer": answer}
            if option is not None:
                result["option"] = option
            raw = json.dumps(
                {"success": True, "error": None, "result": result},
                ensure_ascii=False,
            )
            yield {
                "type": "tool_result",
                "status": "ok",
                **self._ToolFields(prepared),
            }
            return raw

        code = "question_timeout" if state == POLL_TIMEOUT else "question_cancelled"
        raw = json.dumps(
            {
                "success": False,
                "error": "Użytkownik nie odpowiedział.",
                "result": {"cancelled": True, "code": code},
            },
            ensure_ascii=False,
        )
        yield {
            "type": "tool_result",
            "status": "denied",
            "code": code,
            **self._ToolFields(prepared),
        }
        return raw

    def _ExecuteToolCalls(self, calls: list, *, interactive: bool = False):
        """Execute calls, yielding approval/question/tool events as they happen.

        ``interactive=False`` (non-streaming runs) denies ``ask`` calls instead of
        waiting for a user that cannot answer.
        """

        self._tool_limit_reached = False
        for call in calls:
            self._total_tool_calls_count += 1
            if self._total_tool_calls_count > self.max_tool_calls:
                Logger.printWarning(
                    f"Przekroczono maksymalny limit wywołań narzędzi ({self.max_tool_calls}). Zatrzymuję agenta."
                )
                self._tool_limit_reached = True
                return

            Logger.printInfo(
                f"Executing tool: {call['name']} (Wywołanie {self._total_tool_calls_count}/{self.max_tool_calls})"
            )

            prepared = self._PrepareCall(call["name"], call["args"])
            if prepared is not None:
                denial_code = (prepared.denial or {}).get("code") if prepared.denial else None
                Logger.printInfo(
                    f"Tool prepare: {prepared.name} policy={prepared.policy} "
                    f"requires_approval={prepared.requires_approval} "
                    f"denial={denial_code or '-'}"
                )
            if prepared is None:
                # Backwards-compatible path for lightweight fake registries used
                # by tests/library callers that expose only execute_tool().
                yield {
                    "type": "tool_start",
                    "tool": call["name"],
                    "source": "builtin",
                    "server": None,
                    "risk": [],
                }
                completed, raw_result = self._RunWithTimeout(
                    self._RunToolWithScope, call["name"], call["args"]
                )
                if not completed or raw_result is None:
                    Logger.printWarning(
                        f"Tool '{call['name']}' timed out after {DEFAULT_TOOL_TIMEOUT}s"
                    )
                    raw_result = json.dumps({
                        "success": False,
                        "error": f"Tool '{call['name']}' timed out after {DEFAULT_TOOL_TIMEOUT}s",
                        "result": None,
                    }, ensure_ascii=False)
                yield {
                    "type": "tool_result",
                    "tool": call["name"],
                    "source": "builtin",
                    "server": None,
                    "risk": [],
                    "status": "ok" if self._ToolSucceeded(raw_result) else "error",
                    **self._ToolResultPreview(raw_result),
                }
                self._AddToolResult(call, raw_result)
                continue

            if prepared.denial is not None:
                code = str(prepared.denial.get("code", "denied"))
                message = str(prepared.denial.get("message", "Narzędzie nie zostało wykonane."))
                reason = (
                    "validation"
                    if code in ("unknown_tool", "invalid_arguments", "path_outside_allowed", "protected_path")
                    else "policy"
                )
                raw_result = self._DeniedTool(
                    prepared, code, message, reason=reason
                )
                yield {
                    "type": "tool_result",
                    "status": "denied",
                    "code": code,
                    **self._ToolFields(prepared),
                    **self._ToolResultPreview(raw_result),
                }
                self._AddToolResult(call, raw_result)
                continue

            if prepared.spec.kind == "user_question":
                raw_result = yield from self._HandleQuestion(prepared, interactive)
                self._AddToolResult(call, raw_result)
                continue

            approval_id: str | None = None
            decision = "allow"
            decision_reason = "policy"
            cancellation = threading.Event()
            cancellation_broker = (
                self.interaction_broker if prepared.approval_once_only and interactive else None
            )
            if cancellation_broker is not None:
                cancellation_broker.register_tool_cancellation(self.run_id, cancellation)

            if prepared.requires_approval:
                if not interactive or self.interaction_broker is None:
                    raw_result = self._DeniedTool(
                        prepared,
                        "approval_unavailable",
                        "Zgoda użytkownika nie jest dostępna w trybie niestrumieniowym.",
                        reason="approval_unavailable",
                    )
                    yield {
                        "type": "tool_result",
                        "status": "denied",
                        "code": "approval_unavailable",
                        **self._ToolFields(prepared),
                    }
                    self._AddToolResult(call, raw_result)
                    continue

                chat_id = self._ChatId()
                if (not prepared.approval_once_only
                        and prepared.spec.kind != "application_action"
                        and self.interaction_broker.session_allowed(chat_id, prepared.name)):
                    decision = "allow_session"
                    decision_reason = "session"
                else:
                    pending = self.interaction_broker.register_approval(
                        tool=prepared.name,
                        risk=prepared.risk,
                        arguments=safe_arguments(prepared.spec, prepared.arguments),
                        chat_id=chat_id,
                        run_id=self.run_id,
                        source=prepared.spec.source,
                        server=prepared.spec.server,
                        allow_session=(
                            not prepared.approval_once_only
                            and prepared.spec.kind != "application_action"
                        ),
                        description=prepared.spec.description
                        if prepared.spec.source == "application"
                        else "",
                    )
                    approval_id = pending.id
                    Logger.printInfo(
                        f"Approval required: {prepared.name} risk={list(prepared.risk)}"
                    )
                    yield public_approval_event(pending)
                    terminal = yield from self._WaitForInteraction(
                        pending, "approval_pending"
                    )
                    if terminal not in ("allow_once", "allow_session"):
                        if terminal == POLL_TIMEOUT:
                            code, reason = "approval_timeout", "timeout"
                        elif terminal == POLL_CANCELLED:
                            code, reason = "client_disconnected", "client_disconnected"
                        else:
                            code, reason = "user_denied", "user"
                        raw_result = self._DeniedTool(
                            prepared,
                            code,
                            "Narzędzie nie zostało wykonane: użytkownik nie wyraził zgody.",
                            approval_id=approval_id,
                            reason=reason,
                        )
                        yield {
                            "type": "tool_result",
                            "status": "denied",
                            "code": code,
                            "approval_id": approval_id,
                            **self._ToolFields(prepared),
                            **self._ToolResultPreview(raw_result),
                        }
                        self._AddToolResult(call, raw_result)
                        if cancellation_broker is not None:
                            cancellation_broker.unregister_tool_cancellation(self.run_id, cancellation)
                        continue
                    decision = terminal
                    decision_reason = "user" if terminal == "allow_once" else "user_session"
                    Logger.printInfo(
                        f"Approval decision: {prepared.name} -> {decision}"
                    )
                    self._AuditDecision(
                        prepared,
                        decision=decision,
                        reason=decision_reason,
                        approval_id=approval_id,
                    )

            yield {
                "type": "tool_start",
                "approval_id": approval_id,
                **self._ToolFields(prepared),
            }
            started = time.monotonic()
            self._AuditDestructive(
                prepared,
                phase="start",
                approval_id=approval_id,
                decision=decision,
            )

            asks_model = prepared.name == "crop_image" and prepared.arguments.get("object")

            try:
                completed, raw_result = self._RunWithTimeout(
                    self._RunPreparedWithScope,
                    prepared,
                    cancellation,
                    cancellation=cancellation,
                    minimum=LOCATE_TIMEOUT if asks_model else 0,
                )
            finally:
                if cancellation_broker is not None:
                    cancellation_broker.unregister_tool_cancellation(
                        self.run_id, cancellation
                    )

            if not completed or raw_result is None:
                Logger.printWarning(
                    f"Tool '{call['name']}' timed out after {self.tool_timeout}s"
                )
                raw_result = json.dumps({
                    "success": False,
                    "error": f"Tool '{call['name']}' timed out after {self.tool_timeout}s",
                    "result": None,
                }, ensure_ascii=False)
            duration_ms = int((time.monotonic() - started) * 1000)
            success = self._ToolSucceeded(raw_result)
            self._AuditDestructive(
                prepared,
                phase="end",
                approval_id=approval_id,
                decision=decision,
                success=success,
                duration_ms=duration_ms,
            )
            Logger.printInfo(
                f"Tool result: {prepared.name} status={'ok' if success else 'error'} "
                f"duration_ms={duration_ms}"
            )
            event = {
                "type": "tool_result",
                "status": "ok" if success else "error",
                "approval_id": approval_id,
                "duration_ms": duration_ms,
                **self._ToolFields(prepared),
                **self._ToolResultPreview(raw_result),
            }
            created = self._CreatedAttachments(prepared, raw_result) if success else []
            if created:
                event["attachments"] = created
            yield event
            self._AddToolResult(call, raw_result)

    def Run(self, user_input) -> str:
        """Non-streaming run. `user_input` may be str or list multimodal parts (#51)."""
        if not self._run_id_preassigned:
            self.run_id = uuid.uuid4().hex
        self._run_id_preassigned = False
        self.RefreshModelContext()
        
        self._total_tool_calls_count = 0
        saw_tool_result = False
        empty_retry_done = False
        tool_json_retry_done = False

        self._last_search_result = None
        self._last_search_query = ""
        self._last_search_path = None
        search_tool_config = self._SearchToolConfig(user_input)

        crop_retry_allowed = True  # #98: jedno ponowienie i tylko, gdy crop_image nie było wywołane
        crop_retry_pending = False

        Contx.ContextHandle.Add(
            self.context,
            user_input,
            role="user"
        )

        literal_query = (
            _extract_literal_search_query(user_input)
            if search_tool_config
            else None
        )
        if literal_query is not None:
            try:
                path = _extract_literal_search_path(user_input, literal_query)
            except ValueError as error:
                answer = str(error)
                self._last_answer = answer
                Contx.ContextHandle.Add(self.context, answer, role="assistant")
                return answer
            call = self._CreateLiteralSearchCall(literal_query, path)
            for _event in self._ExecuteToolCalls([call], interactive=False):
                pass
            if self._last_search_result is not None:
                answer = self._FormatLiteralSearchResult(
                    self._last_search_result, self._last_search_query
                )
                if answer is not None:
                    self._last_answer = answer
                    Contx.ContextHandle.Add(self.context, answer, role="assistant")
                    return answer

        for iteration in range(self.max_iterations):
            Logger.printInfo(f"Agent iteration: {iteration + 1}")

            self.ollama.EnsureContextBudget(
                self.context,
                summarizer=self._SummarizeOldHistory,
                ratio=self._token_ratio,
                reserve_tokens=self.reserve_tokens,
            )
            # Budżet liczymy na referencjach (taniej), w payload trafia kopia z data URL.
            api_messages = self._PayloadMessages()
            if crop_retry_pending:
                api_messages.append(Contx.ContextHandle.Create(_CROP_RETRY_NUDGE, role="user"))
                crop_retry_pending = False

            chat_kwargs = {
                "messages": api_messages,
                "max_tokens": self._MaxTokens(),
            }
            if iteration == 0 and search_tool_config:
                chat_kwargs["tools"], chat_kwargs["tool_choice"] = search_tool_config
                chat_kwargs["thinking"] = False
            response = self.ollama.Chat(**chat_kwargs)
            # Kalibracja ratio po referencjach, nie po megabajtach base64 (#51).
            self._CalibrateTokens(self.context, response)

            message = response.choices[0].message

            reasoning = getattr(message, "reasoning_content", None)
            if reasoning:
                Logger.printThinking(reasoning)

            if not message.tool_calls:
                answer = message.content or ""
                detected = self._ExtractToolJson(answer)
                if detected and not tool_json_retry_done:
                    tool_json_retry_done = True
                    Logger.printWarning(
                        f"Model opisał wywołanie narzędzia jako JSON (tool={detected[0]}); ponawiam."
                    )
                    corrected = self._RetryToolJsonMessage(answer)
                    if corrected is not None:
                        message = corrected
                elif detected:
                    Logger.printWarning(
                        f"Model nadal opisuje wywołanie narzędzia jako JSON (tool={detected[0]})."
                    )

            if not message.tool_calls:
                answer = message.content or ""
                if not self._VisibleText(answer) and saw_tool_result and not empty_retry_done:
                    empty_retry_done = True
                    Logger.printWarning(
                        "Model nie zwrócił odpowiedzi po użyciu narzędzia; ponawiam."
                    )
                    retry_answer = self._RetryAfterTools()
                    if retry_answer:
                        self._last_answer = retry_answer
                        Contx.ContextHandle.Add(self.context, retry_answer, role="assistant")
                        return retry_answer
                    Logger.printWarning("Ponowienie po narzędziu nie zwróciło odpowiedzi.")
                    self._last_answer = ""
                    return ""
                self._last_answer = answer
                if answer.strip():
                    Contx.ContextHandle.Add(
                        self.context,
                        answer,
                        role="assistant"
                    )
                if (
                    crop_retry_allowed
                    and iteration + 1 < self.max_iterations
                    and self._OnlyAnnouncedCrop(user_input, answer)
                ):
                    crop_retry_allowed, crop_retry_pending = False, True
                    Logger.printWarning("Model tylko zapowiedział wycięcie; ponawiam.")
                    continue
                return answer

            calls = []
            for tc in message.tool_calls:
                fn = getattr(tc, "function", None)
                if fn is not None:
                    calls.append({
                        "id": tc.id,
                        "name": fn.name,
                        "args": _ParseToolArguments(fn.arguments),
                    })

            Contx.ContextHandle.Append(
                self.context,
                message.model_dump(exclude_none=True)
            )

            crop_retry_allowed = crop_retry_allowed and all(c["name"] != "crop_image" for c in calls)
            for _event in self._ExecuteToolCalls(calls, interactive=False):
                if _event.get("type") == "tool_result":
                    saw_tool_result = True
            if search_tool_config and literal_query is None:
                for _event in self._RetrySearchWithLiteralTerms(
                    user_input,
                    search_tool_config,
                    interactive=False,
                ):
                    pass
            if search_tool_config and self._last_search_result is not None:
                answer = self._FormatLiteralSearchResult(
                    self._last_search_result, self._last_search_query
                )
                if answer is not None:
                    self._last_answer = answer
                    Contx.ContextHandle.Add(self.context, answer, role="assistant")
                    return answer
            if self._tool_limit_reached:
                return self._last_answer or ""

        return self._last_answer or ""

    def RunStream(self, user_input, as_events: bool = False):
        """Streaming run. `user_input` may be str or list multimodal parts (#51)."""
        if not self._run_id_preassigned:
            self.run_id = uuid.uuid4().hex
        self._run_id_preassigned = False
        self.RefreshModelContext()
        self._total_tool_calls_count = 0
        saw_tool_result = False
        empty_retry_done = False
        tool_json_retry_done = False
        tool_json_retry_pending = False

        self._last_search_result = None
        self._last_search_query = ""
        self._last_search_path = None
        search_tool_config = self._SearchToolConfig(user_input)

        crop_retry_allowed = True  # #98: jak w Run
        crop_retry_pending = False

        Contx.ContextHandle.Add(self.context, user_input, role="user")
        literal_query = (
            _extract_literal_search_query(user_input)
            if search_tool_config
            else None
        )
        if literal_query is not None:
            try:
                path = _extract_literal_search_path(user_input, literal_query)
            except ValueError as error:
                answer = str(error)
                self._last_answer = answer
                Contx.ContextHandle.Add(self.context, answer, role="assistant")
                yield {"type": "token", "text": answer} if as_events else answer
                return
            call = self._CreateLiteralSearchCall(literal_query, path)
            for event in self._ExecuteToolCalls([call], interactive=as_events):
                if as_events:
                    yield event
            if self._last_search_result is not None:
                direct_answer = self._FormatLiteralSearchResult(
                    self._last_search_result, self._last_search_query
                )
                if direct_answer is not None:
                    self._last_answer = direct_answer
                    Contx.ContextHandle.Add(
                        self.context, direct_answer, role="assistant"
                    )
                    if as_events:
                        yield {"type": "token", "text": direct_answer}
                    else:
                        yield direct_answer
                    return

        for iteration in range(self.max_iterations):
            Logger.printInfo(f"Agent iteration (stream): {iteration + 1}")
            self.ollama.EnsureContextBudget(
                self.context,
                summarizer=self._SummarizeOldHistory,
                ratio=self._token_ratio,
                reserve_tokens=self.reserve_tokens,
            )
            answer_parts = []
            # #51: kawałki tool_calls scalane po `index` (slots/order), nie w płaską
            # listę - inaczej arguments przychodzą ucięte i parse crashuje turn.
            tool_slots: dict[int, dict] = {}
            tool_order: list[int] = []
            last_chunk = None
            finish_reason = None
            # #51: payload = kopia z data URL; self.context zostaje referencjami (ID).
            api_messages = self._PayloadMessages()
            if tool_json_retry_pending:
                api_messages.append(
                    Contx.ContextHandle.Create(_TOOL_JSON_CORRECTION_NUDGE, role="system")
                )
                tool_json_retry_pending = False
            if crop_retry_pending:
                api_messages.append(Contx.ContextHandle.Create(_CROP_RETRY_NUDGE, role="user"))
                crop_retry_pending = False
            try:
                stream_kwargs = {
                    "max_tokens": self._MaxTokens(),
                    "auto_budget": False,
                }
                if iteration == 0 and search_tool_config:
                    stream_kwargs["tools"], stream_kwargs["tool_choice"] = search_tool_config
                    stream_kwargs["thinking"] = False
                for chunk in self._ChatStreamWithWatchdog(api_messages, **stream_kwargs):
                    last_chunk = chunk
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    finish_reason = (
                        getattr(choice, "finish_reason", None) or finish_reason
                    )
                    delta = choice.delta
                    reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                    if reasoning:
                        yield {"type": "thinking", "text": reasoning} if as_events else reasoning
                    text = delta.content
                    if text:
                        yield {"type": "token", "text": text} if as_events else text
                        answer_parts.append(text)
                    fragments = getattr(delta, "tool_calls", None)
                    if fragments:
                        for fragment in fragments:
                            _MergeToolCallFragment(tool_slots, tool_order, fragment)
            except StreamTimeoutError as error:
                answer = "".join(answer_parts)
                self._PreservePartialAnswer(answer)
                Logger.printWarning(str(error))
                if as_events:
                    yield {"type": "error", "message": str(error)}
                    yield {"type": "stream_end", "reason": error.reason}
                else:
                    raise
                return
            except Exception:
                answer = "".join(answer_parts)
                self._PreservePartialAnswer(answer)
                Logger.printError("Strumień modelu został przerwany.")
                if as_events:
                    yield {"type": "error", "message": "Strumień modelu został przerwany."}
                    yield {"type": "stream_end", "reason": "broken"}
                else:
                    raise
                return
            self._CalibrateTokens(self.context, last_chunk)
            answer = "".join(answer_parts)
            tool_call_dicts = [tool_slots[key] for key in tool_order]

            if (
                finish_reason == "length"
                and not tool_call_dicts
                and self._VisibleText(answer)
                and as_events
            ):
                yield {
                    "type": "warning",
                    "message": (
                        "Odpowiedź została obcięta do skonfigurowanego limitu "
                        "tokenów."
                    ),
                }
                yield {"type": "stream_end", "reason": "length"}
            elif finish_reason in ("content_filter", "error") and as_events:
                yield {
                    "type": "error",
                    "message": "Model zatrzymał generowanie odpowiedzi.",
                }
                yield {"type": "stream_end", "reason": "blocked"}
                return

            if not tool_call_dicts:
                detected = self._ExtractToolJson(answer)
                if detected and as_events:
                    if not tool_json_retry_done:
                        tool_json_retry_done = True
                        tool_json_retry_pending = True
                        Logger.printWarning(
                            f"Model opisał wywołanie narzędzia jako JSON "
                            f"(tool={detected[0]}); ponawiam z tool_calls."
                        )
                        yield {"type": "answer_reset", "reason": "tool_json"}
                        yield {
                            "type": "warning",
                            "message": (
                                "Model opisał wywołanie narzędzia w treści. "
                                "Ponawiam z użyciem tool_calls."
                            ),
                        }
                        continue
                    Logger.printWarning(
                        f"Model nadal opisuje wywołanie narzędzia jako JSON "
                        f"(tool={detected[0]})."
                    )
                    yield {"type": "answer_reset", "reason": "tool_json_failed"}
                    yield {
                        "type": "error",
                        "message": (
                            "Model nadal opisuje wywołanie narzędzia zamiast "
                            "używać tool_calls."
                        ),
                    }
                    return
                if detected:
                    Logger.printWarning(
                        f"Model opisał wywołanie narzędzia jako JSON "
                        f"(tool={detected[0]})."
                    )
            if tool_call_dicts:
                Contx.ContextHandle.Append(
                    self.context,
                    {"role": "assistant", "content": answer, "tool_calls": tool_call_dicts},
                )
                calls = [
                    {
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "args": _ParseToolArguments(tc["function"]["arguments"]),
                    }
                    for tc in tool_call_dicts
                ]
                crop_retry_allowed = crop_retry_allowed and all(c["name"] != "crop_image" for c in calls)
                for event in self._ExecuteToolCalls(calls, interactive=as_events):
                    if event.get("type") == "tool_result":
                        saw_tool_result = True
                    if as_events:
                        yield event
                if search_tool_config and literal_query is None:
                    for event in self._RetrySearchWithLiteralTerms(
                        user_input,
                        search_tool_config,
                        interactive=as_events,
                    ):
                        if as_events:
                            yield event
                if search_tool_config and self._last_search_result is not None:
                    direct_answer = self._FormatLiteralSearchResult(
                        self._last_search_result, self._last_search_query
                    )
                    if direct_answer is not None:
                        self._last_answer = direct_answer
                        Contx.ContextHandle.Add(
                            self.context, direct_answer, role="assistant"
                        )
                        if as_events:
                            yield {"type": "token", "text": direct_answer}
                        else:
                            yield direct_answer
                        return
                if self._tool_limit_reached:
                    return
            else:
                Logger.printInfo(
                    f"Model response: answer_chars={len(answer)}, "
                    f"tool_calls={len(tool_call_dicts)}"
                )
                if not self._VisibleText(answer) and saw_tool_result and not empty_retry_done:
                    empty_retry_done = True
                    Logger.printWarning(
                        "Model nie zwrócił odpowiedzi po użyciu narzędzia; ponawiam."
                    )
                    retry_answer = self._RetryAfterTools()
                    if retry_answer:
                        self._last_answer = retry_answer
                        Contx.ContextHandle.Add(self.context, retry_answer, role="assistant")
                        if as_events:
                            yield {"type": "token", "text": retry_answer}
                        else:
                            yield retry_answer
                        return
                    Logger.printWarning("Ponowienie po narzędziu nie zwróciło odpowiedzi.")
                    self._last_answer = ""
                    if as_events:
                        yield {
                            "type": "error",
                            "message": (
                                "Model nie zwrócił odpowiedzi po użyciu narzędzia. "
                                "Spróbuj ponownie."
                            ),
                        }
                        yield {"type": "stream_end", "reason": "empty"}
                    return
                if not self._VisibleText(answer) and not tool_call_dicts:
                    Logger.printWarning("Model zakończył strumień bez odpowiedzi.")
                    self._last_answer = ""
                    if as_events:
                        yield {
                            "type": "error",
                            "message": (
                                "Model nie zwrócił żadnej odpowiedzi. "
                                "Spróbuj ponownie."
                            ),
                        }
                        yield {"type": "stream_end", "reason": "empty"}
                    return
                self._last_answer = answer
                if answer.strip():
                    Contx.ContextHandle.Add(self.context, answer, role="assistant")
                if (
                    crop_retry_allowed
                    and iteration + 1 < self.max_iterations
                    and finish_reason != "length"
                    and self._OnlyAnnouncedCrop(user_input, answer)
                ):
                    crop_retry_allowed, crop_retry_pending = False, True
                    Logger.printWarning("Model tylko zapowiedział wycięcie; ponawiam.")
                    # Zapowiedź zostaje na ekranie, a dalszy ciąg trafia pod nią.
                    yield {"type": "token", "text": "\n\n"} if as_events else "\n\n"
                    continue
                return
