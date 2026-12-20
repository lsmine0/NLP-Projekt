"""Moduł rozpoznawania lokalnych komend głosowych oraz kontrakt autoryzacji mówcy."""
from __future__ import annotations

from dataclasses import dataclass, replace
from difflib import SequenceMatcher
import re
import unicodedata
from typing import Any, Protocol, Sequence


_NON_ALNUM_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_WAKE_PREFIXES: tuple[str, ...] = (
    "hej jarvis",
    "hey jarvis",
    "hay jarvis",
    "hi jarvis",
    "ej jarvis",
    "hej dzarwis",
    "hey dzarwis",
    "hej jarwiz",
    "hej jarwis",
    "jarwiz",
    "jarwis",
    "hej darwis",
    "darwis",
    "jarvis",
    "dzarwis",
)


@dataclass(frozen=True)
class VoiceAuthResult:
    """Wynik biometrycznej weryfikacji mówcy (kontrakt dla VoiceAuth.py)."""

    authorized: bool
    score: float | None = None
    speaker_id: str | None = None
    reason: str = ""


class VoiceAuthorizer(Protocol):
    """Interfejs weryfikacji mówcy podpinany do VoiceControl."""

    def verify(self, audio: Any, sample_rate: int = 16_000) -> VoiceAuthResult: ...


@dataclass(frozen=True)
class SpeechCapture:
    """Przechwycona wypowiedź wraz z buforem audio dla weryfikacji mówcy."""

    text: str
    audio: Any | None = None
    sample_rate: int = 16_000
    auth_audio: Any | None = None


@dataclass(frozen=True)
class VoiceCommandSpec:
    """Definicja pojedynczej komendy głosowej i obsługiwanych trybów."""

    action: str
    phrases: tuple[str, ...]
    description: str
    server_side: bool = False
    gui_supported: bool = True
    cli_supported: bool = True


@dataclass(frozen=True)
class VoiceCommandResult:
    """Rezultat dopasowania oraz autoryzacji komendy głosowej."""

    matched: bool
    action: str | None = None
    raw_text: str = ""
    normalized_text: str = ""
    matched_phrase: str | None = None
    confidence: float = 0.0
    authorized: bool = True
    auth_score: float | None = None
    speaker_id: str | None = None
    executed_on_server: bool = False
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serializuje wynik do formatu JSON zwracanego przez API."""
        return {
            "matched": self.matched,
            "action": self.action,
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "matched_phrase": self.matched_phrase,
            "confidence": self.confidence,
            "authorized": self.authorized,
            "auth_score": self.auth_score,
            "speaker_id": self.speaker_id,
            "executed_on_server": self.executed_on_server,
            "message": self.message,
        }


def normalize_voice_text(text: str) -> str:
    """Normalizuje transkrypcję STT (małe litery, brak diakrytyków i interpunkcji)."""
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("ł", "l").replace("Ł", "l").lower()
    decomposed = unicodedata.normalize("NFKD", cleaned)
    ascii_ish = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    no_punct = _NON_ALNUM_RE.sub(" ", ascii_ish).replace("_", " ")
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def _strip_wake_prefix(normalized: str) -> str | None:
    for prefix in _WAKE_PREFIXES:
        if normalized.startswith(prefix + " "):
            remainder = normalized[len(prefix) + 1 :].strip()
            if remainder:
                return remainder
    return None


DEFAULT_VOICE_COMMANDS: tuple[VoiceCommandSpec, ...] = (
    VoiceCommandSpec(
        action="stop_tts",
        phrases=(
            "stop",
            "zatrzymaj",
            "cisza",
            "zamilcz",
            "zatrzymaj glos",
            "zatrzymaj mowe",
            "przestan mowic",
            "wylacz mowe",
            "cicho",
            "stop voice",
            "stop speaking",
            "stop talking",
            "silence",
            "quiet",
            "be quiet",
            "mute",
        ),
        description="Zatrzymuje odtwarzanie głosu (TTS).",
        server_side=True,
    ),
    VoiceCommandSpec(
        action="stop_generation",
        phrases=(
            "przerwij",
            "anuluj odpowiedz",
            "zatrzymaj generowanie",
            "przerwij odpowiedz",
            "przestan generowac",
            "anuluj generowanie",
            "abort",
            "cancel",
            "cancel response",
            "stop generating",
            "stop generation",
            "interrupt",
        ),
        description="Przerywa generowanie bieżącej odpowiedzi modelu.",
        server_side=False,
    ),
    VoiceCommandSpec(
        action="new_chat",
        phrases=(
            "nowy czat",
            "nowa rozmowa",
            "otworz nowy czat",
            "wyczysc rozmowe",
            "wyczysc czat",
            "reset",
            "resetuj czat",
            "zacznij od nowa",
            "new chat",
            "new conversation",
            "clear chat",
            "clear conversation",
            "reset chat",
            "start over",
        ),
        description="Rozpoczyna nową rozmowę (reset czatu).",
        server_side=False,
    ),
    VoiceCommandSpec(
        action="tts_on",
        phrases=(
            "wlacz glos",
            "wlacz czytanie",
            "wlacz tts",
            "czytaj odpowiedzi",
            "enable voice",
            "turn on voice",
            "voice on",
            "enable tts",
            "tts on",
            "read responses",
            "unmute",
        ),
        description="Włącza automatyczne czytanie odpowiedzi (TTS).",
        server_side=True,
    ),
    VoiceCommandSpec(
        action="tts_off",
        phrases=(
            "wylacz glos",
            "wylacz czytanie",
            "wylacz tts",
            "nie czytaj odpowiedzi",
            "disable voice",
            "turn off voice",
            "voice off",
            "disable tts",
            "tts off",
            "mute voice",
        ),
        description="Wyłącza automatyczne czytanie odpowiedzi (TTS).",
        server_side=True,
    ),
    VoiceCommandSpec(
        action="theme_dark",
        phrases=(
            "tryb ciemny",
            "ciemny motyw",
            "motyw ciemny",
            "wlacz tryb ciemny",
            "dark mode",
            "dark theme",
            "enable dark mode",
            "switch to dark mode",
        ),
        description="Przełącza interfejs GUI na motyw ciemny.",
        gui_supported=True,
        cli_supported=False,
    ),
    VoiceCommandSpec(
        action="theme_light",
        phrases=(
            "tryb jasny",
            "jasny motyw",
            "motyw jasny",
            "wlacz tryb jasny",
            "light mode",
            "light theme",
            "enable light mode",
            "switch to light mode",
        ),
        description="Przełącza interfejs GUI na motyw jasny.",
        gui_supported=True,
        cli_supported=False,
    ),
    VoiceCommandSpec(
        action="theme_toggle",
        phrases=(
            "zmien motyw",
            "przelacz motyw",
            "zmien tryb",
            "toggle theme",
            "switch theme",
            "change theme",
            "toggle dark mode",
        ),
        description="Przełącza motyw kolorystyczny GUI (jasny/ciemny).",
        gui_supported=True,
        cli_supported=False,
    ),
    VoiceCommandSpec(
        action="open_settings",
        phrases=(
            "ustawienia",
            "otworz ustawienia",
            "pokaz ustawienia",
            "przejdz do ustawien",
            "settings",
            "open settings",
            "show settings",
            "go to settings",
        ),
        description="Otwiera widok ustawień w GUI.",
        gui_supported=True,
        cli_supported=False,
    ),
    VoiceCommandSpec(
        action="open_chat",
        phrases=(
            "wroc do czatu",
            "wroc do rozmowy",
            "otworz czat",
            "pokaz czat",
            "rozmowa",
            "zamknij ustawienia",
            "back to chat",
            "open chat",
            "show chat",
            "close settings",
            "chat",
        ),
        description="Wraca do widoku rozmowy w GUI.",
        gui_supported=True,
        cli_supported=False,
    ),
    VoiceCommandSpec(
        action="retry_response",
        phrases=(
            "ponow odpowiedz",
            "sprobuj ponownie",
            "powtorz odpowiedz",
            "ponow",
            "retry",
            "retry response",
            "try again",
            "regenerate",
            "repeat response",
        ),
        description="Ponawia ostatnią przerwaną lub poprzednią odpowiedź.",
        gui_supported=True,
        cli_supported=True,
    ),
    VoiceCommandSpec(
        action="start_listening",
        phrases=(
            "sluchaj",
            "wlacz nasluchiwanie",
            "wlacz nasluch",
            "wlacz wybudzanie",
            "wlacz wake word",
            "wlacz wakeword",
            "zacznij nasluchiwanie",
            "wlacz mikrofon",
            "listen",
            "start listening",
            "start wake word",
            "enable wake word",
            "wake word on",
            "enable microphone",
            "turn on microphone",
            "mic on",
        ),
        description="Rozpoczyna nasłuchiwanie głosowe.",
        gui_supported=True,
        cli_supported=True,
    ),
    VoiceCommandSpec(
        action="stop_listening",
        phrases=(
            "zakoncz nasluchiwanie",
            "wylacz nasluchiwanie",
            "przestan sluchac",
            "wylacz mikrofon",
            "zatrzymaj nasluchiwanie",
            "zatrzymaj rozpoznawanie",
            "zatrzymaj nasluch",
            "zakoncz nasluch",
            "wylacz nasluch",
            "zatrzymaj sluch",
            "przestan nasluchiwac",
            "nie sluchaj",
            "koniec nasluchiwania",
            "koniec nasluchu",
            "wylacz wybudzanie",
            "zatrzymaj wybudzanie",
            "wylacz wake word",
            "zatrzymaj wake word",
            "stop listening",
            "stop recognition",
            "stop wake word",
            "stop wakeword",
            "disable wake word",
            "wake word off",
            "stop wake",
            "disable microphone",
            "turn off microphone",
            "mic off",
        ),
        description="Zatrzymuje nasłuchiwanie głosowe.",
        gui_supported=True,
        cli_supported=True,
    ),
    VoiceCommandSpec(
        action="approval_allow",
        phrases=(
            "zezwol",
            "zezwol raz",
            "zezwalam",
            "akceptuje",
            "zatwierdz",
            "zatwierdzam",
            "pozwol",
            "pozwalam",
            "tak zezwol",
            "zgadzam sie",
            "zgoda",
            "potwierdzam",
            "allow",
            "allow once",
            "approve",
            "confirm",
            "accept",
            "yes allow",
        ),
        description="Zatwierdza oczekującą zgodę na narzędzie w GUI i CLI (/listen).",
        gui_supported=True,
        cli_supported=True,
    ),
    VoiceCommandSpec(
        action="approval_allow_session",
        phrases=(
            "zezwol w sesji",
            "zezwalaj w sesji",
            "zezwalam w sesji",
            "pozwol w sesji",
            "akceptuj w sesji",
            "allow session",
            "allow in session",
            "allow for session",
            "approve session",
            "always allow",
        ),
        description="Zatwierdza oczekującą zgodę na narzędzie w całej sesji w GUI i CLI (/listen).",
        gui_supported=True,
        cli_supported=True,
    ),
    VoiceCommandSpec(
        action="approval_deny",
        phrases=(
            "odmow",
            "odmawiam",
            "nie pozwalam",
            "anuluj zgode",
            "nie zezwalaj",
            "nie zgadzam sie",
            "odrzuc",
            "deny",
            "reject",
            "decline",
            "disapprove",
            "refuse",
            "no deny",
        ),
        description="Odrzuca oczekującą zgodę na narzędzie w GUI i CLI (/listen).",
        gui_supported=True,
        cli_supported=True,
    ),
    VoiceCommandSpec(
        action="exit_app",
        phrases=(
            "zakoncz program",
            "wyjdz z aplikacji",
            "zamknij aplikacje",
            "koniec sesji",
            "exit app",
            "exit application",
            "quit app",
            "quit application",
            "close app",
            "end session",
        ),
        description="Kończy sesję aplikacji w trybie CLI.",
        gui_supported=False,
        cli_supported=True,
    ),
)


class VoiceControl:
    """Dopasowuje lokalne komendy głosowe przed wysłaniem zapytania do LLM."""

    def __init__(
        self,
        commands: Sequence[VoiceCommandSpec] | None = None,
        *,
        authorizer: VoiceAuthorizer | None = None,
        fuzzy_threshold: float = 0.84,
    ) -> None:
        self.commands: tuple[VoiceCommandSpec, ...] = tuple(
            commands if commands is not None else DEFAULT_VOICE_COMMANDS
        )
        self.authorizer = authorizer
        self.fuzzy_threshold = float(fuzzy_threshold)
        self._phrase_map: dict[str, tuple[VoiceCommandSpec, str]] = {}
        for spec in self.commands:
            for phrase in spec.phrases:
                norm_phrase = normalize_voice_text(phrase)
                if norm_phrase and norm_phrase not in self._phrase_map:
                    self._phrase_map[norm_phrase] = (spec, phrase)

    def list_commands(self) -> list[dict[str, Any]]:
        """Zwraca listę obsługiwanych komend głosowych (dla API i pomocy CLI)."""
        return [
            {
                "action": spec.action,
                "phrases": list(spec.phrases),
                "description": spec.description,
                "gui_supported": spec.gui_supported,
                "cli_supported": spec.cli_supported,
            }
            for spec in self.commands
        ]

    def match(self, text: str) -> VoiceCommandResult:
        """Dopasowuje całą wypowiedź do zdefiniowanej komendy (bez dopasowań podciągów)."""
        norm = normalize_voice_text(text)
        if not norm:
            return VoiceCommandResult(matched=False, raw_text=text, normalized_text=norm)

        candidates = [norm]
        stripped = _strip_wake_prefix(norm)
        if stripped and stripped not in candidates:
            candidates.append(stripped)

        # 1. Dokładne dopasowanie całej wypowiedzi.
        for candidate in candidates:
            found = self._phrase_map.get(candidate)
            if found is not None:
                spec, orig_phrase = found
                return VoiceCommandResult(
                    matched=True,
                    action=spec.action,
                    raw_text=text,
                    normalized_text=norm,
                    matched_phrase=orig_phrase,
                    confidence=1.0,
                )

        # 2. Ostrożne dopasowanie przybliżone dla drobnych literówek Whispera
        #    (w tym rozbitych złożeń typu „na słuchiwanie” zamiast „nasłuchiwanie”).
        best_ratio = 0.0
        best_entry: tuple[VoiceCommandSpec, str] | None = None
        split_threshold = max(self.fuzzy_threshold, 0.88)
        for candidate in candidates:
            if len(candidate) < 5:
                continue
            cand_words = len(candidate.split())
            cand_compact = candidate.replace(" ", "")
            for norm_phrase, entry in self._phrase_map.items():
                if len(norm_phrase) < 5:
                    continue
                phrase_words = len(norm_phrase.split())
                if cand_words == phrase_words:
                    ratio = SequenceMatcher(None, candidate, norm_phrase).ratio()
                    threshold = self.fuzzy_threshold
                elif (
                    abs(cand_words - phrase_words) == 1
                    and len(cand_compact) >= 8
                    and len(norm_phrase.replace(" ", "")) >= 8
                ):
                    ratio = SequenceMatcher(
                        None, cand_compact, norm_phrase.replace(" ", "")
                    ).ratio()
                    threshold = split_threshold
                else:
                    continue
                if ratio >= threshold and ratio > best_ratio:
                    best_ratio = ratio
                    best_entry = entry

        if best_entry is not None:
            spec, orig_phrase = best_entry
            return VoiceCommandResult(
                matched=True,
                action=spec.action,
                raw_text=text,
                normalized_text=norm,
                matched_phrase=orig_phrase,
                confidence=round(best_ratio, 4),
            )

        return VoiceCommandResult(matched=False, raw_text=text, normalized_text=norm)

    def handle(
        self,
        text: str,
        *,
        audio: Any | None = None,
        sample_rate: int = 16_000,
        auth_audio: Any | None = None,
        enabled: bool = True,
        require_auth_for_all: bool = False,
    ) -> VoiceCommandResult:
        """Rozpoznaje komendę i opcjonalnie weryfikuje tożsamość mówcy."""
        auth_for_all = require_auth_for_all or bool(
            getattr(self.authorizer, "require_auth_for_all", False)
        )
        if not enabled and not auth_for_all:
            return VoiceCommandResult(
                matched=False,
                raw_text=text,
                normalized_text=normalize_voice_text(text),
            )

        result = self.match(text) if enabled else VoiceCommandResult(
            matched=False, raw_text=text, normalized_text=normalize_voice_text(text),
        )
        if self.authorizer is not None and (result.matched or auth_for_all):
            verify_audio = auth_audio if auth_audio is not None else audio
            if verify_audio is None:
                return VoiceCommandResult(
                    matched=True,
                    action="unauthorized",
                    raw_text=text,
                    normalized_text=result.normalized_text,
                    matched_phrase=result.matched_phrase,
                    confidence=result.confidence,
                    authorized=False,
                    message="Odrzucono komendę: brak próbki audio do weryfikacji mówcy.",
                )

            try:
                auth = self.authorizer.verify(verify_audio, sample_rate)
            except Exception:
                auth = VoiceAuthResult(False, reason="Błąd weryfikacji głosu; komenda zablokowana.")
            if auth.authorized is not True:
                return VoiceCommandResult(
                    matched=True,
                    action="unauthorized",
                    raw_text=text,
                    normalized_text=result.normalized_text,
                    matched_phrase=result.matched_phrase,
                    confidence=result.confidence,
                    authorized=False,
                    auth_score=auth.score,
                    speaker_id=auth.speaker_id,
                    message=auth.reason or "Odrzucono komendę: nieautoryzowany mówca.",
                )

            return replace(
                result,
                authorized=True,
                auth_score=auth.score,
                speaker_id=auth.speaker_id,
            )

        return result
