from __future__ import annotations

from collections import deque
import contextlib
import json
import os
import queue
import re
import shutil
import socket
import sys
import textwrap
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import urlsplit

from core import Logger
from core.ModelProvider import get_model_names
from core.AgentAdapter import AgentBase
from core.VoiceControl import VoiceCommandResult, VoiceControl, normalize_voice_text

if TYPE_CHECKING:
    from core.ModelSetup import ModelSetupService
    from core.main import AppRuntime


def _render_thinking_block(thinking_text: str) -> None:
    """Czytelnie formatuje i zawija tekst myślenia modelu."""
    import shutil
    import textwrap

    term_width = min(shutil.get_terminal_size(fallback=(80, 24)).columns, 80)
    wrap_width = max(term_width - 6, 40)
    bar_width = max(wrap_width + 2, 45)

    print(f"\n\033[38;5;135m╭── Proces myślenia {'─' * max(0, bar_width - 19)}╮\033[0m")
    for raw_line in thinking_text.strip().splitlines():
        line = raw_line.strip()
        if not line:
            print("\033[38;5;135m│\033[0m")
            continue
        wrapped = textwrap.wrap(line, width=wrap_width)
        for part in wrapped:
            print(f"\033[38;5;135m│\033[0m  \033[2;37m{part}\033[0m")
    print(f"\033[38;5;135m╰{'─' * (bar_width + 1)}╯\033[0m\n")


def _render_cli_banner(
    model_name: str,
    audio_enabled: bool,
    endpoint: str,
    tts_enabled: bool = False,
    provider_warning: str | None = None,
) -> None:
    """Rysuje nowoczesny, responsywny banner startowy dla trybu CLI, pokazujący model, endpoint, katalog i status audio."""
    import shutil

    term_width = min(shutil.get_terminal_size(fallback=(80, 24)).columns, 80)
    inner_width = max(term_width - 4, 52)

    cwd_str = str(Path.cwd())
    if len(cwd_str) > inner_width - 12:
        cwd_str = "..." + cwd_str[-(inner_width - 15):]

    def pad_line(text_raw: str, text_visible_len: int) -> str:
        spaces = max(0, inner_width - text_visible_len)
        return f"\033[38;5;208m│\033[0m  {text_raw}{' ' * spaces}\033[38;5;208m│\033[0m"

    title = " Jarvis CLI v0.1 "
    top_bar = "─" * 2 + title + "─" * max(0, inner_width - len(title))
    div_bar = "─" * (inner_width + 2)
    bottom_bar = "─" * (inner_width + 2)

    if not audio_enabled:
        audio_status = "OFF (--no-audio)"
        audio_color = "\033[31mOFF (--no-audio)\033[0m"
    else:
        tts_part = "TTS: ON" if tts_enabled else "TTS: OFF"
        audio_status = f"ON ({tts_part})"
        tts_col = "\033[32mON\033[0m" if tts_enabled else "\033[33mOFF\033[0m"
        audio_color = f"\033[32mON\033[0m (TTS: {tts_col})"

    if provider_warning:
        model_vis = f"{model_name} (offline)"
        model_sty = f"\033[1m{model_name}\033[0m \033[33m(offline)\033[0m"
    else:
        model_vis = model_name
        model_sty = f"\033[1m{model_name}\033[0m"

    print(f"\033[38;5;208m╭{top_bar}╮\033[0m")
    print(pad_line(f"Model:    {model_sty}", 10 + len(model_vis)))
    print(pad_line(f"Endpoint: \033[2m{endpoint}\033[0m", 10 + len(endpoint)))
    print(pad_line(f"Katalog:  \033[2m{cwd_str}\033[0m", 10 + len(cwd_str)))
    print(pad_line(f"Głos:     {audio_color}", 10 + len(audio_status)))
    print(f"\033[38;5;208m├{div_bar}┤\033[0m")

    line1_vis = "Komendy:  /voice (mikrofon)    /listen (Hey Jarvis)"
    line1_sty = "Komendy:  \033[36m/voice\033[0m (mikrofon)    \033[36m/listen\033[0m (Hey Jarvis)"
    line2_vis = "          /tts (głos ON/OFF)   /chats (historia)"
    line2_sty = "          \033[36m/tts\033[0m (głos ON/OFF)   \033[36m/chats\033[0m (historia)"
    line3_vis = "          /reset (nowy czat)   exit (wyjście)"
    line3_sty = "          \033[36m/reset\033[0m (nowy czat)   \033[36mexit\033[0m (wyjście)"
    hint_vis = "Więcej komend znajdziesz w komendzie /help"
    hint_sty = "\033[2mWięcej komend znajdziesz w komendzie /help\033[0m"

    print(pad_line(line1_sty, len(line1_vis)))
    print(pad_line(line2_sty, len(line2_vis)))
    print(pad_line(line3_sty, len(line3_vis)))
    print(pad_line(hint_sty, len(hint_vis)))

    print(f"\033[38;5;208m╰{bottom_bar}╯\033[0m\n")
    if provider_warning:
        print(f"\033[33m[Uwaga] {provider_warning}\033[0m")
        print(
            "\033[2mTryb offline: wpisz /help, aby zobaczyć dostępne komendy "
            "(np. /setup, /models, /chats, /tts, exit). "
            "Po uruchomieniu serwera modeli CLI połączy się automatycznie.\033[0m\n"
        )


def _render_cli_voice_commands(runtime: AppRuntime) -> None:
    """Wypisuje dostępne lokalne komendy głosowe obsługiwane w trybie CLI."""
    vc = getattr(runtime, "voice_control", None) or VoiceControl()
    enabled = bool(runtime.settings.get("voice_control_enabled", True))
    status_label = "\033[32mWŁĄCZONE\033[0m" if enabled else "\033[33mWYŁĄCZONE\033[0m"
    print(f"\n\033[1mKomendy głosowe (/voice)\033[0m [sterowanie: {status_label}]:")
    for spec in vc.commands:
        if not spec.cli_supported:
            continue
        samples = (
            list(dict.fromkeys([*spec.phrases[:2], *spec.phrases[-2:]]))
            if len(spec.phrases) >= 4
            else list(spec.phrases[:3])
        )
        aliases = ", ".join(f"„{phrase}”" for phrase in samples)
        print(f"  \033[36m{spec.action:<16}\033[0m {aliases} — {spec.description}")
    print()


def _render_cli_help(runtime: AppRuntime, topic: str = "") -> None:
    """Wypisuje pełną listę komend CLI oraz opcjonalnie same komendy głosowe."""
    normalized_topic = (topic or "").strip().lower()
    if normalized_topic in ("voice", "glos", "głos", "audio"):
        _render_cli_voice_commands(runtime)
        return

    groups: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
        (
            "Głos i audio",
            (
                ("/voice", "nagrywanie komendy lub pytania z mikrofonu"),
                ("/listen", "ciągłe nasłuchiwanie słowa wybudzającego („Hey Jarvis”)"),
                ("/voice commands", "lista rozpoznawanych komend głosowych"),
                ("/tts [on|off|test|tekst]", "przełączenie czytania odpowiedzi lub test mowy"),
                ("/devices [id]", "lista mikrofonów / wybór urządzenia wejściowego"),
            ),
        ),
        (
            "Rozmowa i historia",
            (
                ("/chats", "lista zapisanych rozmów"),
                ("/load <nr|id>", "wznowienie zapisanej rozmowy"),
                ("/reset", "wyczyszczenie kontekstu (nowy czat)"),
                ("/export [md|txt]", "eksport aktywnej rozmowy do pliku"),
            ),
        ),
        (
            "Model i konfiguracja",
            (
                ("/models", "wybór pobranego modelu"),
                ("/setup", "kreator wyboru silnika i instalacji modelu"),
                ("/hardware", "inspekcja sprzętu (CPU, GPU, RAM, dysk)"),
                ("/apikey", "ustawienie klucza API w pamięci sesji"),
            ),
        ),
        (
            "Podgląd i diagnostyka",
            (
                ("/think", "wyświetlenie procesu myślenia z ostatniej odpowiedzi"),
                ("/think live", "włączenie/wyłączenie myślenia na żywo"),
                ("/logs [on|off|show|audit|path]", "logi diagnostyczne i audyt narzędzi"),
            ),
        ),
        (
            "Pomoc i sesja",
            (
                ("/help [voice]", "wyświetlenie tej listy komend (aliasy: /pomoc, /?)"),
                ("exit / quit", "zakończenie sesji Jarvis CLI"),
            ),
        ),
    )

    print("\n\033[1m=== Dostępne komendy Jarvis CLI ===\033[0m")
    for group_name, items in groups:
        print(f"\n\033[1;33m{group_name}:\033[0m")
        for command, desc in items:
            print(f"  \033[36m{command:<30}\033[0m {desc}")
    _render_cli_voice_commands(runtime)


def _cli_tool_summary(event: dict) -> str:
    risk = ", ".join(event.get("risk") or []) or "brak ryzyka"
    source = event.get("source") or "builtin"
    server = event.get("server")
    source_label = f"MCP/{server}" if source == "mcp" and server else source
    return f"{event.get('tool')} [{source_label}] ryzyko: {risk}"


_BARE_WAKE_RE = re.compile(
    r"^(?:hej|hey|hay|hi|ej)?\s*(?:jarvis|dzarwis|jarwis|garvis)$"
)
_CLI_APPROVAL_NEG_RE = re.compile(
    r"\b(?:nie|odm\w*|odrzuc\w*|anuluj\w*|deny|reject|decline|refuse|no)\b"
)
_CLI_APPROVAL_ALLOW_RE = re.compile(
    r"\b(?:[zcs]ezw\w*|pozw\w*|akcept\w*|zatwierdz\w*|zgadzam\w*|zgoda|potwierdz\w*|tak|allow|approve|accept|confirm|yes)\b"
)


def _parse_cli_approval_text(text: str, *, allow_session: bool) -> tuple[str | None, bool]:
    """Rozpoznaje decyzję zgody z transkrypcji albo wykrywa samo wywołanie 'Hey Jarvis'."""
    norm = normalize_voice_text(text)
    if not norm:
        return None, False
    if _BARE_WAKE_RE.match(norm):
        return None, True
    if "w sesji" in norm or "session" in norm:
        return ("allow_session" if allow_session else "allow_once"), False
    has_neg = bool(_CLI_APPROVAL_NEG_RE.search(norm))
    has_allow = bool(_CLI_APPROVAL_ALLOW_RE.search(norm))
    if has_allow and not has_neg:
        return "allow_once", False
    if has_neg:
        return "deny", False
    return None, False


def _drain_voice_queue(voice_events: queue.Queue[Any]) -> None:
    while True:
        try:
            voice_events.get_nowait()
        except queue.Empty:
            return


def _poll_windows_approval_key(allow_session: bool) -> str | None:
    if os.name != "nt" or not sys.stdin.isatty():
        return None
    try:
        import msvcrt
    except ImportError:
        return None
    while msvcrt.kbhit():
        ch = msvcrt.getwch().lower()
        if ch in ("1", "a"):
            return "allow_once"
        if ch in ("2", "s"):
            if allow_session:
                return "allow_session"
            print("\n\033[33mTa zgoda może być udzielona tylko jednorazowo.\033[0m")
        elif ch in ("3", "d"):
            return "deny"
    return None


def _cli_voice_approval_decision(
    runtime: AppRuntime,
    event: dict,
    voice_events: queue.Queue[Any],
) -> str:
    """Czeka na głosową (lub opcjonalnie klawiszową) decyzję zgody w trybie /listen."""
    allow_session = event.get("allow_session") is not False
    wake_word = getattr(runtime, "wake_word", None)
    broker = getattr(runtime, "interaction_broker", None)
    approval_id = event.get("id")

    _drain_voice_queue(voice_events)

    def _trigger() -> None:
        fn = getattr(wake_word, "trigger_recording", None)
        if callable(fn):
            try:
                fn(no_speech_timeout=10.0)
            except Exception:
                pass

    _trigger()
    if allow_session:
        print(
            "\033[36mZgoda głosowa: powiedz „zezwól raz”, „zezwól w sesji” lub „odmów” "
            "(albo „Hey Jarvis”; klawisze 1/2/3, Ctrl+C = odmów)\033[0m",
            flush=True,
        )
    else:
        print(
            "\033[36mZgoda głosowa: powiedz „zezwól raz” lub „odmów” "
            "(albo „Hey Jarvis”; klawisze 1/3, Ctrl+C = odmów)\033[0m",
            flush=True,
        )

    retries = 0
    try:
        while True:
            key_decision = _poll_windows_approval_key(allow_session)
            if key_decision is not None:
                return key_decision

            if broker is not None and approval_id and broker.pending(approval_id) is None:
                return "deny"

            try:
                ev = voice_events.get(timeout=0.15)
            except queue.Empty:
                continue

            ev_type = getattr(ev, "type", None) or (ev.get("type") if isinstance(ev, dict) else "")
            ev_data = getattr(ev, "data", None) if not isinstance(ev, dict) else ev
            ev_data = ev_data or {}

            if ev_type == "wake_word_detected":
                print("\033[36m[WakeWord] Wybudzono („Hey Jarvis”) — powiedz decyzję…\033[0m", flush=True)
            elif ev_type == "recording_started":
                print("\033[2m[WakeWord] Słucham decyzji…\033[0m", flush=True)
            elif ev_type == "transcribing":
                print("\033[2m[WakeWord] Rozpoznawanie decyzji…\033[0m", flush=True)
            elif ev_type == "no_speech":
                print("\033[2m[WakeWord] Nie usłyszano decyzji — powiedz „Hey Jarvis” lub użyj klawiszy 1/2/3.\033[0m", flush=True)
            elif ev_type == "auth_rejected":
                cmd_data = ev_data.get("command") or {}
                msg = cmd_data.get("message") or "Odrzucono decyzję: brak autoryzacji głosowej."
                print(f"\033[31m[VoiceControl] {msg}\033[0m", flush=True)
            elif ev_type == "error":
                print(f"\033[31m[WakeWord] {ev_data.get('message') or 'Błąd nasłuchiwania.'}\033[0m", flush=True)
            elif ev_type == "command_executed":
                cmd_raw = ev_data.get("command") or {}
                action = cmd_raw.get("action") if isinstance(cmd_raw, dict) else getattr(cmd_raw, "action", None)
                text = str(ev_data.get("text") or "").strip()
                if text:
                    print(f"\033[2mRozpoznano:\033[0m {text}", flush=True)
                if action == "approval_allow":
                    return "allow_once"
                if action == "approval_allow_session":
                    if not allow_session:
                        print("\033[33mTa zgoda może być udzielona tylko jednorazowo.\033[0m", flush=True)
                        return "allow_once"
                    return "allow_session"
                if action in ("approval_deny", "stop_generation"):
                    return "deny"
                retries += 1
                if retries <= 3:
                    print(
                        f"\033[33m[VoiceControl] Powiedz „zezwól raz”, „zezwól w sesji” lub „odmów” (zamiast '{action}').\033[0m",
                        flush=True,
                    )
                    _trigger()
            elif ev_type == "transcript_ready":
                text = str(ev_data.get("text") or "").strip()
                if not text:
                    continue
                print(f"\033[2mRozpoznano:\033[0m {text}", flush=True)
                decision, is_bare_wake = _parse_cli_approval_text(text, allow_session=allow_session)
                if is_bare_wake:
                    print("\033[36m[WakeWord] Wybudzono („Hey Jarvis”) — powiedz decyzję…\033[0m", flush=True)
                    _trigger()
                    continue
                if decision is not None:
                    return decision
                retries += 1
                if retries <= 3:
                    print(
                        f"\033[33m[VoiceControl] Nie rozpoznano decyzji („{text}”) — powiedz „zezwól raz”, „zezwól w sesji” lub „odmów”…\033[0m",
                        flush=True,
                    )
                    _trigger()
                else:
                    print(
                        f"\033[33m[VoiceControl] Nie rozpoznano decyzji („{text}”) — powiedz „Hey Jarvis” lub naciśnij 1/2/3.\033[0m",
                        flush=True,
                    )
    except KeyboardInterrupt:
        print("\n\033[33m[Przerwano — odmówiono użycia narzędzia]\033[0m")
        return "deny"


def _cli_approval(
    runtime: AppRuntime,
    event: dict,
    *,
    voice_events: queue.Queue[Any] | None = None,
) -> str:
    print("\n\033[33m╭─ Zgoda na narzędzie ─────────────────────────╮\033[0m")
    print(f"\033[33m│\033[0m {_cli_tool_summary(event)}")
    if event.get("description"):
        print(event["description"])
    args = event.get("arguments") or {}
    if args:
        import json

        for line in json.dumps(args, ensure_ascii=False, indent=2).splitlines():
            print(f"\033[2m│ {line}\033[0m")
    print("\033[33m╰──────────────────────────────────────────────╯\033[0m")
    wake_word = getattr(runtime, "wake_word", None)
    if voice_events is not None and wake_word is not None and getattr(wake_word, "is_running", False):
        decision = _cli_voice_approval_decision(runtime, event, voice_events)
        broker = runtime.interaction_broker
        if broker is None:
            return decision
        result = broker.resolve_approval(event["id"], decision)
        if result.ok:
            state = {"allow_once": "zezwolono raz", "allow_session": "zezwolono w sesji", "deny": "odmówiono"}[decision]
            print(f"\033[2m[{state}]\033[0m")
            return decision
        print(f"\033[31mNie można rozstrzygnąć zgody: {result.code}\033[0m")
        return decision
    while True:
        try:
            prompt = ("Zgoda: [1/a] raz  [3/d] odmów (domyślnie 3): "
                      if event.get("allow_session") is False else
                      "Zgoda: [1/a] raz  [2/s] w sesji  [3/d] odmów (domyślnie 3): ")
            choice = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            choice = "3"
        decision = {
            "1": "allow_once", "a": "allow_once",
            "2": "allow_session", "s": "allow_session",
            "3": "deny", "d": "deny",
        }.get(choice, "deny")
        if decision == "allow_session" and event.get("allow_session") is False:
            print("Ta zgoda może być udzielona tylko jednorazowo.")
            continue
        broker = runtime.interaction_broker
        if broker is None:
            return decision
        result = broker.resolve_approval(event["id"], decision)
        if result.ok:
            state = {"allow_once": "zezwolono raz", "allow_session": "zezwolono w sesji", "deny": "odmówiono"}[decision]
            print(f"\033[2m[{state}]\033[0m")
            return decision
        print(f"\033[31mNie można rozstrzygnąć zgody: {result.code}\033[0m")
        if result.code in ("expired", "cancelled", "not_found", "already_resolved"):
            return decision


def _cli_question(runtime: AppRuntime, event: dict) -> None:
    print("\n\033[36m╭─ Pytanie od agenta ──────────────────────────╮\033[0m")
    header = (event.get("header") or "").strip()
    if header:
        print(f"\033[36m│\033[0m \033[1m{header}\033[0m")
    print(f"\033[36m│\033[0m {event.get('question')}")
    options = list(event.get("options") or [])
    for index, option in enumerate(options, start=1):
        print(f"\033[36m│\033[0m   [{index}] {option}")
    print("\033[36m╰──────────────────────────────────────────────╯\033[0m")
    try:
        answer = input("Odpowiedź (numer opcji, własny tekst lub Enter = anuluj): ").strip()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    broker = runtime.interaction_broker
    if broker is None:
        return
    if not answer:
        payload = {"cancelled": True}
    elif answer.isdigit() and 1 <= int(answer) <= len(options):
        selected = options[int(answer) - 1]
        payload = {"answer": selected, "option": selected}
    elif event.get("allow_custom", True) is False:
        print("\033[31mTo pytanie pozwala tylko na wybór jednej z opcji.\033[0m")
        payload = {"cancelled": True}
    else:
        payload = {"answer": answer}
    result = broker.resolve_question(event["id"], payload)
    if not result.ok:
        print(f"\033[31mNie można przekazać odpowiedzi: {result.code}\033[0m")


_CLI_THINK_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL | re.IGNORECASE)


def _cli_speak(
    runtime: AppRuntime,
    text: str,
    status_message: str = "[TTS] Odtwarzanie odpowiedzi... (Ctrl+C aby przerwać)",
) -> bool:
    print(f"\033[2m{status_message}\033[0m", flush=True)
    try:
        runtime.tts.speak(text)
        return True
    except KeyboardInterrupt:
        try:
            runtime.tts.stop()
        except Exception:
            pass
        print("\n\033[33m[TTS] Odtwarzanie przerwane.\033[0m\n")
        return False
    except Exception as exc:
        Logger.printError(f"TTS: {exc}")
        return False


def _bind_cli_chat(agent: AgentBase, runtime: AppRuntime, chat_id: str | None) -> None:
    attachment_store = getattr(runtime, "attachment_store", None)
    binder = getattr(agent, "bind_attachments", None)
    if attachment_store is not None and callable(binder):
        try:
            binder(attachment_store, chat_id)
            return
        except Exception:
            pass
    flow = getattr(agent, "flow", None)
    if flow is not None:
        scope = dict(getattr(flow, "session_scope", None) or {})
        scope["chat_id"] = chat_id
        flow.session_scope = scope


def _cleanup_cli_chats(runtime: AppRuntime) -> None:
    cfg = runtime.settings
    runtime.chat_store.cleanup(
        int(cfg.get("max_chats", 0) or 0),
        int(cfg.get("max_age_days", 0) or 0),
    )


def _resolve_chat_id(chats: list[dict], selector: str) -> tuple[str | None, str | None]:
    token = (selector or "").strip()
    if not token:
        return None, "Podaj ID lub numer czatu (użyj /chats, aby zobaczyć listę)."
    for chat in chats:
        if chat.get("id") == token:
            return token, None
    if token.isdigit():
        idx = int(token) - 1
        if 0 <= idx < len(chats):
            return str(chats[idx]["id"]), None
    matches = [chat["id"] for chat in chats if str(chat.get("id", "")).startswith(token)]
    if len(matches) == 1:
        return matches[0], None
    if len(matches) > 1:
        return None, f"Niejednoznaczny prefiks ID '{token}' ({len(matches)} dopasowania)."
    return None, f"Nie znaleziono czatu '{token}'."


def _extract_last_thinking(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        matches = _CLI_THINK_RE.findall(msg.get("content", "") or "")
        if matches:
            return matches[-1].strip()
    return ""


def _cli_save_file_dialog(
    filename: str, fmt: str, initial_dir: Path
) -> tuple[bool, Path | None]:
    if not sys.stdin.isatty():
        return False, None
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return False, None

    default_ext = ".txt" if fmt == "txt" else ".md"
    if fmt == "txt":
        filetypes = [("Pliki tekstowe", "*.txt"), ("Wszystkie pliki", "*.*")]
    else:
        filetypes = [("Pliki Markdown", "*.md"), ("Wszystkie pliki", "*.*")]

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        root.update()
        selected = filedialog.asksaveasfilename(
            parent=root,
            title="Eksportuj rozmowę",
            initialdir=str(initial_dir),
            initialfile=filename,
            defaultextension=default_ext,
            filetypes=filetypes,
        )
    except Exception:
        return False, None
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass

    if not selected:
        return True, None
    return True, Path(str(selected))


def _handle_cli_export(
    runtime: AppRuntime, current_chat_id: str | None, args_text: str
) -> None:
    if not current_chat_id:
        print(
            "\033[33m[Jarvis] Brak aktywnej zapisanej rozmowy. "
            "Wyślij wiadomość lub wczytaj czat komendą /load <nr lub id>.\033[0m\n"
        )
        return

    trimmed = args_text.strip()
    if not trimmed:
        try:
            fmt_raw = input(
                "Format eksportu [1/md] Markdown  [2/txt] TXT (Enter = md, 'anuluj' = przerwij): "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n\033[33m[Jarvis] Anulowano eksport.\033[0m\n")
            return
        if fmt_raw in ("anuluj", "cancel", "q"):
            print("\033[33m[Jarvis] Anulowano eksport.\033[0m\n")
            return
        fmt = {"": "md", "1": "md", "md": "md", "2": "txt", "txt": "txt"}.get(fmt_raw, fmt_raw)
        output_arg = ""
    else:
        parts = trimmed.split(maxsplit=1)
        fmt = parts[0].strip().lower()
        output_arg = parts[1].strip() if len(parts) > 1 else ""

    try:
        exported = runtime.chat_store.export_chat(
            current_chat_id,
            fmt,
            attachment_store=getattr(runtime, "attachment_store", None),
        )
    except ValueError as exc:
        print(f"\033[31m[Jarvis] {exc}\033[0m\n")
        return
    except KeyError:
        print(f"\033[31m[Jarvis] Nie znaleziono czatu '{current_chat_id}'.\033[0m\n")
        return

    downloads = Path.home() / "Downloads"
    default_dir = downloads if downloads.is_dir() else Path.cwd()
    default_target = default_dir / exported.filename

    target: Path
    if not output_arg:
        dialog_used, dialog_target = _cli_save_file_dialog(
            exported.filename, exported.format, default_dir
        )
        if dialog_used:
            if dialog_target is None:
                print("\033[33m[Jarvis] Anulowano eksport.\033[0m\n")
                return
            target = dialog_target
        else:
            try:
                chosen = input(
                    f"Gdzie zapisać plik? [Enter = {default_target}, 'anuluj' = przerwij]: "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\033[33m[Jarvis] Anulowano eksport.\033[0m\n")
                return
            if chosen.lower() in ("anuluj", "cancel", "q"):
                print("\033[33m[Jarvis] Anulowano eksport.\033[0m\n")
                return
            output_arg = chosen
            if output_arg:
                cleaned_arg = output_arg.strip().strip('"').strip("'")
                raw_ends_with_sep = cleaned_arg.endswith(("/", "\\"))
                candidate = Path(cleaned_arg).expanduser()
                if (candidate.exists() and candidate.is_dir()) or raw_ends_with_sep:
                    target = candidate / exported.filename
                else:
                    target = candidate
            else:
                target = default_target
    else:
        cleaned_arg = output_arg.strip().strip('"').strip("'")
        raw_ends_with_sep = cleaned_arg.endswith(("/", "\\"))
        candidate = Path(cleaned_arg).expanduser()
        if (candidate.exists() and candidate.is_dir()) or raw_ends_with_sep:
            target = candidate / exported.filename
        else:
            target = candidate

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(exported.content, encoding="utf-8")
    except OSError as exc:
        print(f"\033[31m[Jarvis] Nie udało się zapisać pliku eksportu: {exc}\033[0m\n")
        return

    print(f"\033[32m[Jarvis] Wyeksportowano rozmowę do: {target}\033[0m\n")


def _tail_lines(path: Path, limit: int) -> list[str]:
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        return [line.rstrip("\r\n") for line in deque(fh, maxlen=limit)]


def _handle_cli_logs(runtime: AppRuntime, raw_arg: str) -> None:
    cfg = runtime.config
    data_dir = cfg.data_dir if cfg is not None else runtime.settings_store.path.parent
    log_path = Logger.log_file_path() or (data_dir / "logs" / "app.log")
    audit_obj = getattr(runtime, "audit_log", None)
    audit_path = getattr(audit_obj, "path", None) or (data_dir / "audit" / "tool_audit.jsonl")

    parts = (raw_arg or "").strip().split()
    if not parts:
        Logger.VERBOSE = 3 if Logger.VERBOSE < 3 else 1
        state = "WŁĄCZONE" if Logger.VERBOSE == 3 else "WYŁĄCZONE"
        print(f"\033[2m[Jarvis] Logi diagnostyczne na żywo: {state}.\033[0m")
        print("\033[2mPodgląd zapisanych: /logs show [N], /logs audit [N], /logs path\033[0m\n")
        return

    action = parts[0].lower()
    if action in ("on", "off"):
        Logger.VERBOSE = 3 if action == "on" else 1
        state = "WŁĄCZONE" if Logger.VERBOSE == 3 else "WYŁĄCZONE"
        print(f"\033[2m[Jarvis] Logi diagnostyczne na żywo: {state}.\033[0m\n")
        return

    if action == "path":
        log_note = f"{log_path.stat().st_size} B" if log_path.is_file() else "brak pliku"
        audit_note = f"{audit_path.stat().st_size} B" if audit_path.is_file() else "brak pliku"
        print("\n\033[1mŚcieżki logów:\033[0m")
        print(f"  app.log:          {log_path} ({log_note})")
        print(f"  tool_audit.jsonl: {audit_path} ({audit_note})\n")
        return

    limit_token = parts[1] if len(parts) > 1 else ""
    if action.isdigit():
        action, limit_token = "show", action

    if action in ("show", "tail", "view"):
        limit = 40
        if limit_token:
            if not limit_token.isdigit():
                print("\033[33m[Jarvis] Użycie: /logs show [liczba_linii]\033[0m\n")
                return
            limit = max(1, min(500, int(limit_token)))
        if not log_path.is_file():
            print(f"\033[33m[Jarvis] Brak pliku logów: {log_path}\033[0m\n")
            return
        try:
            lines = _tail_lines(log_path, limit)
        except OSError as exc:
            print(f"\033[31m[Jarvis] Nie można odczytać logów: {exc}\033[0m\n")
            return
        if not lines:
            print(f"\033[2m[Jarvis] Plik logów jest pusty ({log_path}).\033[0m\n")
            return
        print(f"\n\033[1mLogi ({log_path}, ostatnie {len(lines)} linii):\033[0m")
        for line in lines:
            if " ERROR " in line or line.startswith("ERROR "):
                print(f"\033[31m{line}\033[0m")
            elif " WARNING " in line or line.startswith("WARNING "):
                print(f"\033[33m{line}\033[0m")
            else:
                print(line)
        print()
        return

    if action == "audit":
        limit = 20
        if limit_token:
            if not limit_token.isdigit():
                print("\033[33m[Jarvis] Użycie: /logs audit [liczba_wpisów]\033[0m\n")
                return
            limit = max(1, min(200, int(limit_token)))
        if not audit_path.is_file():
            print(f"\033[33m[Jarvis] Brak pliku audytu: {audit_path}\033[0m\n")
            return
        try:
            lines = _tail_lines(audit_path, limit)
        except OSError as exc:
            print(f"\033[31m[Jarvis] Nie można odczytać audytu: {exc}\033[0m\n")
            return
        if not lines:
            print(f"\033[2m[Jarvis] Plik audytu jest pusty ({audit_path}).\033[0m\n")
            return
        print(f"\n\033[1mAudyt narzędzi ({audit_path}, ostatnie {len(lines)} wpisów):\033[0m")
        for line in lines:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                ts = str(item.get("ts") or "")[:19].replace("T", " ")
                kind = item.get("kind") or "?"
                tool = item.get("tool") or ""
                detail_parts = [
                    str(item[k])
                    for k in ("phase", "decision", "code", "reason")
                    if item.get(k) is not None
                ]
                if "success" in item:
                    detail_parts.append("ok" if item["success"] else "fail")
                summary = " ".join(p for p in (ts, f"[{kind}]", tool, *detail_parts) if p)
                print(f"  {summary}")
            except Exception:
                print(f"  {line}")
        print()
        return

    print("\033[33m[Jarvis] Użycie: /logs [on|off|show [N]|audit [N]|path]\033[0m\n")


def _cli_prompt_text(offline: bool) -> str:
    if offline:
        return "\033[33m(offline)\033[0m \033[1;38;5;208m❯\033[0m "
    return "\033[1;38;5;208m❯\033[0m "


def _is_endpoint_reachable(endpoint: str, timeout: float = 0.5) -> bool:
    parsed = urlsplit(endpoint)
    host = parsed.hostname
    if not host:
        return True
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _ensure_cli_provider_ready(
    runtime: AppRuntime,
    agent: AgentBase,
    *,
    provider_lock: threading.Lock | None = None,
    announce: bool = True,
) -> tuple[bool, str | None]:
    lock_ctx: Any = provider_lock if provider_lock is not None else contextlib.nullcontext()
    with lock_ctx:
        if not getattr(runtime, "provider_warning", None) and getattr(runtime.provider, "model", None):
            return True, None

        endpoint = getattr(runtime.provider, "base_url", None) or runtime.settings.get("ollama_endpoint", "")
        try:
            names = get_model_names(runtime.provider.GetModels())
        except Exception:
            msg = (
                f"Brak połączenia z serwerem modeli ({endpoint}). "
                "Uruchom Ollamę, aby wysyłać zapytania do modelu."
            )
            runtime.provider_warning = msg
            return False, msg

        if not names:
            msg = f"Brak dostępnych modeli na serwerze ({endpoint})."
            runtime.provider_warning = msg
            return False, msg

        cfg = runtime.config
        model_locked = bool(runtime.config_locked or os.environ.get("NLP_MODEL"))
        locked_model = cfg.model if (cfg is not None and model_locked) else ""
        target = (
            locked_model
            or runtime.settings.get("ollama_model")
            or (cfg.model if cfg is not None else "")
            or names[0]
        )
        try:
            selected = runtime.provider.SetModel(target)
        except Exception:
            selected = False
        if not selected:
            msg = f"Model '{target}' nie jest dostępny na serwerze ({endpoint})."
            runtime.provider_warning = msg
            return False, msg

        runtime.provider_warning = None
        if hasattr(agent, "model") and not getattr(agent, "model", ""):
            setattr(agent, "model", runtime.provider.model)
        if announce:
            print(f"\033[32m[System] Połączono z serwerem modeli ({runtime.provider.model}).\033[0m")
        return True, None


def _start_cli_provider_watcher(
    runtime: AppRuntime,
    agent: AgentBase,
    provider_lock: threading.Lock,
    stop_event: threading.Event,
    waiting_for_input: threading.Event,
    *,
    interval: float = 2.0,
    probe: Callable[[], bool] | None = None,
) -> threading.Thread:
    endpoint = getattr(runtime.provider, "base_url", None) or runtime.settings.get("ollama_endpoint", "")
    check_reachable = probe or (lambda: _is_endpoint_reachable(endpoint))

    def watch() -> None:
        wait_time = interval
        while not stop_event.wait(wait_time):
            if not getattr(runtime, "provider_warning", None) and getattr(runtime.provider, "model", None):
                return
            if not check_reachable():
                wait_time = interval
                continue
            ok, _ = _ensure_cli_provider_ready(
                runtime,
                agent,
                provider_lock=provider_lock,
                announce=False,
            )
            if ok:
                msg = f"\033[32m[System] Połączono z serwerem modeli ({runtime.provider.model}).\033[0m"
                if waiting_for_input.is_set():
                    print(f"\r\033[K{msg}\n{_cli_prompt_text(False)}", end="", flush=True)
                else:
                    print(f"\n{msg}", flush=True)
                return
            wait_time = min(wait_time * 1.5, 10.0)

    thread = threading.Thread(target=watch, name="cli-provider-watch", daemon=True)
    thread.start()
    return thread


def _get_setup_service(runtime: AppRuntime) -> ModelSetupService:
    service = runtime.setup_service
    if service is None:
        from core.ModelSetup import ModelSetupService

        cfg = runtime.config
        data_dir = cfg.data_dir if cfg is not None else runtime.settings_store.path.parent
        service = ModelSetupService(data_dir=data_dir)
        runtime.setup_service = service
    return service


def _render_cli_hardware(status: dict[str, Any]) -> None:
    hw = status.get("hardware") or {}
    ollama_st = (status.get("ollama") or {}).get("status") or "-"
    llama = status.get("llama") or {}
    vram = hw.get("vram_gb")
    gpu = hw.get("gpu_name") or "brak GPU"
    gpu_str = f"{gpu} ({vram:.1f} GB VRAM)" if isinstance(vram, (int, float)) else gpu
    llama_str = (
        f"działa ({llama.get('active_model_id')})"
        if llama.get("running")
        else ("binarka gotowa" if llama.get("binary_installed") else "do pobrania")
    )
    print("\n\033[1m=== Inspekcja systemu ===\033[0m")
    print(f"  Platforma: {status.get('platform_label')} | CPU: {hw.get('cpu_name')}")
    print(f"  GPU:       {gpu_str} | RAM: {hw.get('ram_gb')} GB | Dysk: {hw.get('free_disk_gb')} GB wolne")
    print(f"  Silniki:   llama-server: {llama_str} | Ollama: {ollama_st}")
    if status.get("reason"):
        print(f"  \033[36mRekomendacja:\033[0m {status['reason']}")
    print()


def _cli_progress_callback(progress: dict[str, Any]) -> None:
    pct = float(progress.get("percent") or 0.0)
    total = int(progress.get("total") or 0)
    done = int(progress.get("completed") or 0)
    width = 20
    filled = int(round((pct / 100.0) * width)) if total > 0 else 0
    bar = "█" * filled + "░" * (width - filled)
    size = f" ({done / (1024 ** 3):.2f}/{total / (1024 ** 3):.2f} GB)" if total > 0 else ""
    msg = str(progress.get("status") or "Przetwarzanie...")[:40]
    print(f"\r  [{bar}] {pct:5.1f}%{size} · {msg:<40}", end="", flush=True)


def _refresh_cli_after_setup(
    runtime: AppRuntime,
    agent: AgentBase,
    current_chat_id: str | None,
    *,
    provider_lock: threading.Lock | None = None,
) -> AgentBase:
    factory = runtime.provider_factory
    if not runtime.config_locked and factory is not None:
        runtime.provider = factory(runtime.settings)
    runtime.provider_warning = None
    new_agent = runtime.agent_factory(runtime.settings)
    if current_chat_id:
        try:
            chat = runtime.chat_store.get(current_chat_id)
            new_agent.load_history(chat.get("messages", []))
            _bind_cli_chat(new_agent, runtime, current_chat_id)
        except Exception:
            pass
    _ensure_cli_provider_ready(runtime, new_agent, provider_lock=provider_lock, announce=True)
    return new_agent


def _handle_cli_models(
    runtime: AppRuntime,
    agent: AgentBase,
    current_chat_id: str | None,
    *,
    provider_lock: threading.Lock | None = None,
) -> AgentBase:
    from core.ModelCatalog import MODELS

    service = _get_setup_service(runtime)
    status = service.get_status(runtime.settings, locked=runtime.config_locked)
    ollama_info = status.get("ollama") or {}
    llama_info = status.get("llama") or {}
    ollama_models = list(ollama_info.get("installed_models") or [])
    ollama_set = set(ollama_models)
    local_files = list(llama_info.get("installed_files") or [])

    entries: list[dict[str, str]] = []
    try:
        provider_models = get_model_names(runtime.provider.GetModels())
    except Exception:
        provider_models = []

    for mid in provider_models:
        if llama_info.get("running") and mid == llama_info.get("active_model_id"):
            continue
        if (not llama_info.get("running")) and mid in ollama_set:
            continue
        entries.append({"name": mid, "engine": "provider", "label": mid, "path": ""})

    for tag in ollama_models:
        entries.append({"name": tag, "engine": "ollama", "label": f"{tag} (Ollama)", "path": ""})

    for fname in local_files:
        spec = next((m for m in MODELS if m.gguf_filename == fname), None)
        model_name = spec.id if spec else fname
        model_path = str(service.llama.models_dir / fname)
        entries.append({"name": model_name, "engine": "local", "label": f"{model_name} (llama-server)", "path": model_path})

    if not entries:
        print("\033[33m[Jarvis] Brak pobranych modeli. Użyj /setup, aby pobrać model.\033[0m\n")
        return agent

    active_name = runtime.provider.model or runtime.settings.get("ollama_model") or ""
    active_backend = str(runtime.settings.get("model_backend") or "")
    print("\n\033[1mDostępne pobrane modele:\033[0m")
    for idx, item in enumerate(entries, start=1):
        is_active = item["name"] == active_name and (
            item["engine"] == "provider"
            or (active_backend == "local" and item["engine"] == "local")
            or (active_backend != "local" and item["engine"] == "ollama")
        )
        tag_str = " \033[32m[AKTYWNY]\033[0m" if is_active else ""
        print(f"  \033[36m[{idx}]\033[0m {item['label']}{tag_str}")
    print("\033[2m(Aby pobrać nowe pakiety modeli, użyj /setup)\033[0m")

    try:
        raw = input("\nWybierz numer modelu [Enter / 'anuluj' = przerwij]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return agent
    if not raw or raw.lower() in ("anuluj", "cancel", "q"):
        print("\033[2mAnulowano wybór modelu.\033[0m\n")
        return agent
    if not raw.isdigit() or not 1 <= int(raw) <= len(entries):
        print(f"\033[33mPodaj numer od 1 do {len(entries)}.\033[0m\n")
        return agent
    if runtime.config_locked:
        print("\033[33m[System] Konfiguracja modelu jest zablokowana w tym trybie pracy.\033[0m\n")
        return agent

    chosen = entries[int(raw) - 1]
    try:
        if chosen["engine"] == "provider":
            runtime.settings_store.update({"ollama_model": chosen["name"]})
            runtime.provider.SetModel(chosen["name"])
        elif chosen["engine"] == "ollama":
            endpoint = str(ollama_info.get("endpoint") or "http://127.0.0.1:11434/v1")
            service.llama.stop()
            runtime.settings_store.update({
                "model_backend": "ollama",
                "ollama_endpoint": endpoint,
                "ollama_model": chosen["name"],
            })
        else:
            from pathlib import Path as _Path
            from core.HardwareDetector import detect_hardware

            hw = detect_hardware(service.data_dir)
            service.llama.ensure_binary(hw)
            endpoint = service.llama.start(_Path(chosen["path"]), chosen["name"], hw=hw)
            runtime.settings_store.update({
                "model_backend": "local",
                "ollama_endpoint": endpoint,
                "ollama_model": chosen["name"],
                "local_model_id": chosen["name"],
                "local_model_path": chosen["path"],
            })
    except Exception as exc:
        print(f"\033[31m[Błąd] Nie udało się przełączyć modelu: {exc}\033[0m\n")
        return agent

    agent = _refresh_cli_after_setup(runtime, agent, current_chat_id, provider_lock=provider_lock)
    if runtime.provider_warning:
        print(f"\033[33m[Uwaga] {runtime.provider_warning}\033[0m\n")
    else:
        print(f"\033[32m[Jarvis] Aktywny model: {chosen['name']}.\033[0m\n")
    return agent


def _interactive_cli_setup(
    runtime: AppRuntime,
    agent: AgentBase | None = None,
    current_chat_id: str | None = None,
    *,
    ask_engine: bool = True,
    provider_lock: threading.Lock | None = None,
) -> AgentBase | None:
    if runtime.config_locked:
        print("\033[33m[System] Konfiguracja modelu jest zablokowana w tym trybie pracy.\033[0m\n")
        return agent

    service = _get_setup_service(runtime)
    status = service.get_status(runtime.settings, locked=False)
    _render_cli_hardware(status)

    engine = str(status.get("recommended_engine") or "local")
    if ask_engine:
        ollama_info = status.get("ollama") or {}
        ollama_state = str(ollama_info.get("status") or "not_installed")
        if ollama_state == "running":
            installed_list = list(ollama_info.get("installed_models") or [])
            models_note = (
                ", ".join(installed_list[:5]) + ("..." if len(installed_list) > 5 else "")
                if installed_list
                else "brak pobranych modeli"
            )
            print(
                f"\033[32m[Info] Masz już uruchomioną Ollamę ({models_note}). "
                "Możesz użyć jej poniżej lub wybrać llama-server.\033[0m"
            )
        elif ollama_state == "installed_not_running":
            print("\033[33m[Info] Masz już zainstalowaną Ollamę (obecnie zatrzymana).\033[0m")

        default_num = "2" if engine == "ollama" else "1"
        default_label = "Ollama" if default_num == "2" else "llama-server"
        print("Silnik:  [1] llama-server   [2] Ollama (" + ollama_state + ")")
        try:
            raw_eng = input(f"Wybierz silnik [Enter = {default_num} ({default_label}), 'anuluj' = przerwij]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return agent
        if raw_eng in ("anuluj", "cancel", "q"):
            print("\033[2mAnulowano kreator konfiguracji.\033[0m\n")
            return agent
        if raw_eng in ("2", "ollama"):
            engine = "ollama"
        elif raw_eng in ("1", "local", "llama"):
            engine = "local"

        if engine == "ollama" and ollama_state != "running":
            action = "start" if ollama_state == "installed_not_running" else "install"
            prompt_txt = "Uruchomić Ollamę teraz? [T/n]: " if action == "start" else "Zainstalować Ollamę teraz? [T/n]: "
            try:
                ans = input(prompt_txt).strip().lower()
            except (EOFError, KeyboardInterrupt):
                return agent
            if ans in ("n", "nie"):
                return agent
            try:
                res = service.handle_engine_action(
                    "ollama",
                    action,
                    confirmed=True,
                    on_progress=_cli_progress_callback if action == "install" else None,
                )
                if action == "install":
                    print()
                    if not res.get("ok"):
                        print(f"\033[33m{res.get('message') or 'Wymagana instalacja ręczna Ollamy.'}\033[0m\n")
                        return agent
                    service.handle_engine_action("ollama", "start", confirmed=True)
            except Exception as exc:
                print(f"\033[31mBłąd Ollamy: {exc}\033[0m\n")
                return agent

    print(f"\n\033[1mPakiety modeli ({status.get('platform_label')})\033[0m")
    indexed: list[dict[str, Any]] = []
    rec_idx = 1
    rec_id = str(status.get("recommended_model_id") or "")
    for pack in status.get("packs") or []:
        print(f"  \033[36m{pack.get('label')}\033[0m - {pack.get('summary')}")
        for m in pack.get("models") or []:
            indexed.append(m)
            num = len(indexed)
            if m.get("id") == rec_id:
                rec_idx = num
            tags = [t for cond, t in (
                (m.get("is_recommended"), "Polecany"),
                (m.get("installed"), "Zainstalowany"),
                (m.get("status") == "too_heavy", "Za ciężki"),
                (m.get("status") == "insufficient_disk", "Brak miejsca"),
            ) if cond]
            suffix = f" [{', '.join(tags)}]" if tags else ""
            print(f"    [{num}] {m['id']:<12} ({m['family']}, {m['disk_gb']:.1f} GB, min {m['min_memory_gb']:.0f} GB){suffix}")

    if not indexed:
        return agent
    try:
        raw_model = input(f"\nWybierz numer [Enter = {rec_idx} ({rec_id}), 'anuluj' = przerwij]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return agent
    if raw_model.lower() in ("anuluj", "cancel", "q"):
        print("\033[2mAnulowano wybór modelu.\033[0m\n")
        return agent
    if raw_model and (not raw_model.isdigit() or not 1 <= int(raw_model) <= len(indexed)):
        print("\033[33mNieprawidłowy numer modelu.\033[0m\n")
        return agent
    model_id = str(indexed[int(raw_model) - 1]["id"]) if raw_model else str(indexed[rec_idx - 1]["id"])

    try:
        confirm = input(f"Pobrać/uruchomić '{model_id}' przez '{engine}' i aktywować? [T/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return agent
    if confirm in ("n", "nie"):
        print("\033[2mAnulowano instalację.\033[0m\n")
        return agent

    try:
        result = service.install_and_activate(
            engine, model_id, runtime.settings_store, on_progress=_cli_progress_callback, confirmed=True
        )
        print()
    except Exception as exc:
        print(f"\n\033[31m[Błąd] Nie udało się skonfigurować modelu: {exc}\033[0m\n")
        return agent

    print(f"\033[32m[Gotowe] Aktywny model: {result.get('ollama_model')} ({result.get('engine')}).\033[0m\n")
    if agent is not None:
        return _refresh_cli_after_setup(runtime, agent, current_chat_id, provider_lock=provider_lock)
    return None


def run_cli_setup(runtime: AppRuntime) -> int:
    """Uruchamia interaktywny kreator sprzętu, silnika i modelu z flagi --setup."""
    _interactive_cli_setup(runtime, agent=None, ask_engine=True)
    return 0


def _execute_cli_voice_command(
    runtime: AppRuntime,
    agent: AgentBase,
    vc_res: VoiceCommandResult,
    current_chat_id: str | None,
    last_thinking: str,
    last_user_prompt: str | None,
    *,
    in_listen_mode: bool = False,
) -> tuple[str, str | None, str, str | None, str | None]:
    """Wykonuje lokalną komendę głosową w CLI bez wysyłania jej do LLM."""
    if not vc_res.authorized:
        print(f"\033[31m[VoiceControl] {vc_res.message}\033[0m\n")
        return "handled", current_chat_id, last_thinking, last_user_prompt, None

    action = vc_res.action
    if action in ("stop_tts", "stop_generation"):
        runtime.tts.stop()
        print("\033[32m[VoiceControl] Zatrzymano odtwarzanie głosu.\033[0m\n")
        return "handled", current_chat_id, last_thinking, last_user_prompt, None

    if action == "new_chat":
        agent.reset()
        _bind_cli_chat(agent, runtime, None)
        if runtime.interaction_broker is not None:
            runtime.interaction_broker.clear_session_allows()
        print("\033[32m[VoiceControl] Rozpoczęto nową rozmowę.\033[0m\n")
        return "handled", None, "", None, None

    if action in ("tts_on", "tts_off"):
        new_tts = action == "tts_on"
        runtime.settings_store.update({"tts_enabled": new_tts})
        if not new_tts:
            runtime.tts.stop()
        state_str = "\033[32mWŁĄCZONA\033[0m" if new_tts else "\033[31mWYŁĄCZONA\033[0m"
        print(f"[VoiceControl] Automatyczna synteza mowy (TTS): {state_str}.\n")
        return "handled", current_chat_id, last_thinking, last_user_prompt, None

    if action == "retry_response":
        if not last_user_prompt:
            print("\033[33m[VoiceControl] Brak poprzedniej wiadomości do ponowienia.\033[0m\n")
            return "handled", current_chat_id, last_thinking, last_user_prompt, None
        print(f"\033[32m[VoiceControl] Ponawiam: {last_user_prompt}\033[0m")
        return "retry", current_chat_id, last_thinking, last_user_prompt, last_user_prompt

    if action == "start_listening":
        msg = (
            "Tryb nasłuchiwania jest już aktywny."
            if in_listen_mode
            else "Użyj /listen, aby włączyć ciągłe nasłuchiwanie („Hey Jarvis”)."
        )
        print(f"\033[2m[VoiceControl] {msg}\033[0m\n")
        return "handled", current_chat_id, last_thinking, last_user_prompt, None

    if action == "stop_listening":
        if in_listen_mode:
            print("\033[32m[WakeWord] Zatrzymano nasłuchiwanie.\033[0m\n")
            return "stop_listen", current_chat_id, last_thinking, last_user_prompt, None
        print("\033[2m[VoiceControl] Nasłuchiwanie mikrofonu jest już zatrzymane.\033[0m\n")
        return "handled", current_chat_id, last_thinking, last_user_prompt, None

    if action == "exit_app":
        print("\033[2mDo widzenia!\033[0m")
        return "exit", current_chat_id, last_thinking, last_user_prompt, None

    if action in ("approval_allow", "approval_allow_session", "approval_deny"):
        print("\033[33m[VoiceControl] Brak oczekującej zgody na narzędzie.\033[0m\n")
        return "handled", current_chat_id, last_thinking, last_user_prompt, None

    print(
        f"\033[33m[VoiceControl] Komenda '{action}' jest dostępna tylko w trybie GUI.\033[0m\n"
    )
    return "handled", current_chat_id, last_thinking, last_user_prompt, None


def _run_cli_chat_turn(
    runtime: AppRuntime,
    agent: AgentBase,
    user_input: str,
    current_chat_id: str | None,
    last_thinking: str,
    last_user_prompt: str | None,
    *,
    provider_lock: threading.Lock,
    show_thinking_live: bool,
    voice_events: queue.Queue[Any] | None = None,
) -> tuple[str | None, str, str | None]:
    """Wysyła pojedynczą wypowiedź do agenta i obsługuje strumień odpowiedzi."""
    ready, ready_msg = _ensure_cli_provider_ready(
        runtime, agent, provider_lock=provider_lock
    )
    if not ready:
        print(f"\033[33m[System] {ready_msg}\033[0m")
        print(
            "\033[2mTryb offline — wpisz /help, aby zobaczyć dostępne komendy "
            "(np. /setup, /models, /chats, /tts, /reset, exit).\033[0m\n"
        )
        return current_chat_id, last_thinking, last_user_prompt

    if current_chat_id is None:
        current_chat_id = str(runtime.chat_store.create()["id"])
        _cleanup_cli_chats(runtime)
        _bind_cli_chat(agent, runtime, current_chat_id)
    last_user_prompt = user_input
    runtime.chat_store.append(current_chat_id, "user", user_input)

    thinking_parts: list[str] = []
    reply_parts: list[str] = []
    in_thinking = False
    header_printed = False
    interrupted = False

    try:
        for event in agent.stream(user_input):
            if event["type"] == "thinking":
                text = event["text"]
                thinking_parts.append(text)
                if show_thinking_live:
                    if not in_thinking:
                        print("\n\033[35m[Thinking]\033[0m ", end="", flush=True)
                        in_thinking = True
                    print(text, end="", flush=True)
                elif not in_thinking:
                    print("\r\033[2mJarvis myśli...\033[0m", end="", flush=True)
                    in_thinking = True

            elif event["type"] == "token":
                if in_thinking:
                    if show_thinking_live:
                        print("\n")
                    else:
                        print("\r" + " " * 30 + "\r", end="", flush=True)
                    in_thinking = False
                if not header_printed:
                    header_printed = True
                token_text = event["text"]
                reply_parts.append(token_text)
                print(token_text, end="", flush=True)

            elif event["type"] == "approval_required":
                _cli_approval(runtime, event, voice_events=voice_events)
            elif event["type"] == "user_input_required":
                _cli_question(runtime, event)
            elif event["type"] in ("approval_pending", "question_pending"):
                continue
            elif event["type"] == "warning":
                Logger.printWarning(event["message"])
            elif event["type"] == "stream_end":
                reason = event.get("reason") or "error"
                interrupted = reason not in ("complete", "length")
                if interrupted:
                    print(
                        "\n\033[33m[Jarvis] Odpowiedź przerwana "
                        f"({reason}). Możesz kontynuować rozmowę.\033[0m"
                    )
            elif event["type"] == "answer_reset":
                reply_parts.clear()
                thinking_parts.clear()
                header_printed = False
                in_thinking = False
                print("\n\033[33m[Retry]\033[0m Model opisał wywołanie narzędzia w treści — ponawiam z tool_calls.")
            elif event["type"] == "tool_start":
                print(f"\n\033[2m[tool] {_cli_tool_summary(event)}\033[0m")
            elif event["type"] == "tool_result":
                status = event.get("status", "ok")
                color = "\033[32m" if status == "ok" else "\033[31m"
                print(f"\033[2m[tool] {event.get('tool')}: {color}{status}\033[0m")
            elif event["type"] == "error":
                interrupted = True
                if in_thinking:
                    print("\r" + " " * 30 + "\r", end="", flush=True)
                    in_thinking = False
                print()
                Logger.printError(event["message"])
    except KeyboardInterrupt:
        interrupted = True
        flow = getattr(agent, "flow", None)
        broker = getattr(runtime, "interaction_broker", None)
        if broker is not None and flow is not None and getattr(flow, "run_id", None):
            broker.cancel_run(flow.run_id)
        print("\n\033[33m[Jarvis] Generowanie przerwane.\033[0m")

    if in_thinking and not header_printed:
        print("\r" + " " * 30 + "\r\033[2m(brak odpowiedzi)\033[0m", end="", flush=True)

    last_thinking = "".join(thinking_parts).strip()
    if last_thinking and not show_thinking_live:
        print("\n\033[2m  (wpisz /think, aby zobaczyć proces myślenia)\033[0m\n")
    else:
        print("\n")

    full_reply = "".join(reply_parts).strip()
    stored_reply = "".join(reply_parts)
    if last_thinking and "<think>" not in stored_reply:
        stored_reply = f"<think>{''.join(thinking_parts)}</think>\n{stored_reply}"
    if interrupted:
        stored_reply = f"{stored_reply}\n<stopped/>".strip()
    if stored_reply or interrupted:
        runtime.chat_store.append(current_chat_id, "assistant", stored_reply)

    if full_reply and not interrupted and runtime.audio_enabled and runtime.settings.get("tts_enabled"):
        _cli_speak(runtime, full_reply)

    return current_chat_id, last_thinking, last_user_prompt


def _run_cli_listen_loop(
    runtime: AppRuntime,
    agent: AgentBase,
    current_chat_id: str | None,
    last_thinking: str,
    last_user_prompt: str | None,
    *,
    provider_lock: threading.Lock,
    show_thinking_live: bool,
) -> tuple[bool, str | None, str, str | None]:
    """Ciągła pętla nasłuchiwania wake word w CLI (/listen)."""
    wake_word = getattr(runtime, "wake_word", None)
    if not runtime.audio_enabled or wake_word is None:
        print("\033[31m[System] Nasłuchiwanie wake word jest niedostępne (--no-audio).\033[0m\n")
        return False, current_chat_id, last_thinking, last_user_prompt

    event_queue: queue.Queue[Any] = queue.Queue()
    listener = lambda ev: event_queue.put(ev)
    wake_word.add_listener(listener)
    try:
        try:
            wake_word.start()
        except Exception as exc:
            print(f"\033[31m[WakeWord] Nie można uruchomić nasłuchiwania: {exc}\033[0m\n")
            return False, current_chat_id, last_thinking, last_user_prompt

        model_label = getattr(getattr(wake_word, "config", None), "model", "hey_jarvis")
        print(
            f"\033[32m[WakeWord] Nasłuchuję słowa „{model_label}”… "
            "(powiedz „zakończ nasłuchiwanie” lub naciśnij Ctrl+C, aby wrócić)\033[0m"
        )

        while True:
            try:
                ev = event_queue.get(timeout=0.25)
            except queue.Empty:
                if not getattr(wake_word, "is_running", True):
                    break
                continue

            ev_type = getattr(ev, "type", None) or (ev.get("type") if isinstance(ev, dict) else "")
            ev_data = getattr(ev, "data", None) if not isinstance(ev, dict) else ev
            ev_data = ev_data or {}

            if ev_type == "wake_word_detected":
                print("\n\033[36m[WakeWord] Wybudzono („Hey Jarvis”) — słucham…\033[0m", flush=True)
            elif ev_type == "transcribing":
                print("\033[2m[WakeWord] Rozpoznawanie mowy…\033[0m", flush=True)
            elif ev_type == "no_speech":
                print("\033[2m[WakeWord] Nie usłyszano komendy — czekam dalej…\033[0m", flush=True)
            elif ev_type == "auth_rejected":
                cmd_data = ev_data.get("command") or {}
                msg = cmd_data.get("message") or "Odrzucono komendę: brak autoryzacji głosowej."
                print(f"\033[31m[VoiceControl] {msg}\033[0m\n")
            elif ev_type == "error":
                print(f"\033[31m[WakeWord] {ev_data.get('message') or 'Błąd nasłuchiwania.'}\033[0m\n")
            elif ev_type == "command_executed":
                cmd_raw = ev_data.get("command")
                if isinstance(cmd_raw, dict):
                    vc_res = VoiceCommandResult(
                        matched=bool(cmd_raw.get("matched")),
                        action=cmd_raw.get("action"),
                        raw_text=str(cmd_raw.get("raw_text") or ev_data.get("text") or ""),
                        normalized_text=str(cmd_raw.get("normalized_text") or ""),
                        matched_phrase=cmd_raw.get("matched_phrase"),
                        confidence=float(cmd_raw.get("confidence") or 0.0),
                        authorized=bool(cmd_raw.get("authorized", True)),
                        auth_score=cmd_raw.get("auth_score"),
                        speaker_id=cmd_raw.get("speaker_id"),
                        executed_on_server=bool(cmd_raw.get("executed_on_server", False)),
                        message=str(cmd_raw.get("message") or ""),
                    )
                else:
                    vc_res = cmd_raw
                print(f"\033[2mRozpoznano:\033[0m {ev_data.get('text') or vc_res.raw_text}")
                outcome, current_chat_id, last_thinking, last_user_prompt, retry_prompt = (
                    _execute_cli_voice_command(
                        runtime,
                        agent,
                        vc_res,
                        current_chat_id,
                        last_thinking,
                        last_user_prompt,
                        in_listen_mode=True,
                    )
                )
                if outcome == "exit":
                    return True, current_chat_id, last_thinking, last_user_prompt
                if outcome == "stop_listen":
                    return False, current_chat_id, last_thinking, last_user_prompt
                if outcome == "retry" and retry_prompt:
                    current_chat_id, last_thinking, last_user_prompt = _run_cli_chat_turn(
                        runtime,
                        agent,
                        retry_prompt,
                        current_chat_id,
                        last_thinking,
                        last_user_prompt,
                        provider_lock=provider_lock,
                        show_thinking_live=show_thinking_live,
                        voice_events=event_queue,
                    )
            elif ev_type == "transcript_ready":
                text = str(ev_data.get("text") or "").strip()
                if not text:
                    continue
                print(f"\n\033[2mRozpoznano:\033[0m {text}")
                current_chat_id, last_thinking, last_user_prompt = _run_cli_chat_turn(
                    runtime,
                    agent,
                    text,
                    current_chat_id,
                    last_thinking,
                    last_user_prompt,
                    provider_lock=provider_lock,
                    show_thinking_live=show_thinking_live,
                    voice_events=event_queue,
                )
    except KeyboardInterrupt:
        try:
            runtime.tts.stop()
        except Exception:
            pass
        print("\n\033[33m[WakeWord] Zatrzymano nasłuchiwanie.\033[0m\n")
    finally:
        wake_word.remove_listener(listener)
        try:
            wake_word.stop()
        except Exception:
            pass

    return False, current_chat_id, last_thinking, last_user_prompt


def run_cli(runtime: AppRuntime, *, auto_listen: bool = False) -> int:
    """Tryb CLI korzystający z tej samej pętli agenta co GUI."""
    Logger.VERBOSE = 1
    agent = runtime.agent_factory(runtime.settings)
    model_name = runtime.provider.model or runtime.settings.get("ollama_model") or "domyślny"
    provider_warning = getattr(runtime, "provider_warning", None)

    _render_cli_banner(
        model_name,
        runtime.audio_enabled,
        runtime.provider.base_url,
        runtime.settings.get("tts_enabled", False),
        provider_warning=provider_warning,
    )

    if getattr(getattr(runtime, "voice_control", None), "authorizer", None) is not None:
        print("[Głos] Weryfikacja mówcy włączona. Wszystkie polecenia głosowe wymagają zgodnego profilu.")

    show_thinking_live = False
    last_thinking = ""
    last_user_prompt: str | None = None
    current_chat_id: str | None = None
    provider_lock = threading.Lock()
    watcher_stop = threading.Event()
    waiting_for_input = threading.Event()

    if provider_warning and sys.stdin.isatty() and not getattr(runtime, "config_locked", False):
        try:
            ans = input("Brak aktywnego modelu. Uruchomić kreator konfiguracji (/setup) teraz? [T/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans not in ("n", "nie"):
            refreshed = _interactive_cli_setup(
                runtime, agent, current_chat_id, ask_engine=True, provider_lock=provider_lock
            )
            if refreshed is not None:
                agent = refreshed
            provider_warning = getattr(runtime, "provider_warning", None)

    if provider_warning and sys.stdin.isatty():
        _start_cli_provider_watcher(
            runtime,
            agent,
            provider_lock,
            watcher_stop,
            waiting_for_input,
        )

    try:
        if auto_listen:
            should_exit, current_chat_id, last_thinking, last_user_prompt = _run_cli_listen_loop(
                runtime,
                agent,
                current_chat_id,
                last_thinking,
                last_user_prompt,
                provider_lock=provider_lock,
                show_thinking_live=show_thinking_live,
            )
            if should_exit:
                return 0

        while True:
            prompt = _cli_prompt_text(bool(getattr(runtime, "provider_warning", None)))
            waiting_for_input.set()
            try:
                # Claude-style prompt marker
                user_input = input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\033[2mKończenie sesji Jarvis CLI...\033[0m")
                break
            finally:
                waiting_for_input.clear()

            if not user_input:
                continue

            cmd = user_input.lower()
            if cmd in ("exit", "quit", "/exit", "/quit"):
                print("\033[2mDo widzenia!\033[0m")
                break
            if cmd == "/chats":
                chats = runtime.chat_store.list()
                if not chats:
                    print("\033[2m[Jarvis] Brak zapisanych rozmów.\033[0m\n")
                    continue
                print("\n\033[2mZapisane rozmowy (użyj '/load <nr lub id>', aby wznowić):\033[0m")
                for idx, chat in enumerate(chats, start=1):
                    active_tag = " \033[32m[AKTYWNY]\033[0m" if chat.get("id") == current_chat_id else ""
                    short_id = str(chat.get("id", ""))[:8]
                    updated = str(chat.get("updated_at", ""))[:19].replace("T", " ")
                    title = chat.get("title") or "Nowa rozmowa"
                    print(
                        f"  \033[36m[{idx}]\033[0m {short_id}  \033[2m{updated}\033[0m  "
                        f"{title}{active_tag}"
                    )
                print()
                continue
            if cmd == "/load" or cmd.startswith("/load "):
                parts = user_input.split(maxsplit=1)
                selector = parts[1].strip() if len(parts) > 1 else ""
                if not selector:
                    print("\033[33m[Jarvis] Użycie: /load <nr lub id> (zobacz /chats).\033[0m\n")
                    continue
                chats = runtime.chat_store.list()
                target_id, err_msg = _resolve_chat_id(chats, selector)
                if not target_id:
                    print(f"\033[31m[Jarvis] {err_msg}\033[0m\n")
                    continue
                try:
                    chat = runtime.chat_store.get(target_id)
                except KeyError:
                    print(f"\033[31m[Jarvis] Nie znaleziono czatu '{target_id}'.\033[0m\n")
                    continue
                messages = chat.get("messages", [])
                agent.load_history(messages)
                current_chat_id = str(chat["id"])
                _bind_cli_chat(agent, runtime, current_chat_id)
                if runtime.interaction_broker is not None:
                    runtime.interaction_broker.clear_session_allows()
                last_thinking = _extract_last_thinking(messages)
                last_user_prompt = next(
                    (
                        str(m.get("content") or "").strip()
                        for m in reversed(messages)
                        if m.get("role") == "user" and str(m.get("content") or "").strip()
                    ),
                    None,
                )
                print(
                    f"\033[32m[Jarvis] Wczytano rozmowę '{chat.get('title')}' "
                    f"({current_chat_id[:8]}, {len(messages)} wiadomości).\033[0m"
                )
                for msg in messages[-4:]:
                    role_label = "Ty" if msg.get("role") == "user" else "Jarvis"
                    preview = _CLI_THINK_RE.sub("", msg.get("content", "") or "").strip()
                    preview = " ".join(preview.split())
                    if len(preview) > 100:
                        preview = preview[:97].rstrip() + "..."
                    print(f"  \033[2m{role_label}: {preview or '(pusta)'}\033[0m")
                print()
                continue
            if cmd == "/reset":
                agent.reset()
                current_chat_id = None
                _bind_cli_chat(agent, runtime, None)
                if runtime.interaction_broker is not None:
                    runtime.interaction_broker.clear_session_allows()
                last_thinking = ""
                last_user_prompt = None
                print("\033[2m[Jarvis] Historia rozmowy wyczyszczona.\033[0m\n")
                continue
            if cmd == "/export" or cmd.startswith("/export "):
                parts = user_input.split(maxsplit=1)
                _handle_cli_export(runtime, current_chat_id, parts[1] if len(parts) > 1 else "")
                continue
            if cmd in ("/help", "/pomoc", "/?") or cmd.startswith(("/help ", "/pomoc ")):
                parts = user_input.split(maxsplit=1)
                _render_cli_help(runtime, parts[1] if len(parts) > 1 else "")
                continue
            if cmd in ("/voice commands", "/voice help"):
                _render_cli_voice_commands(runtime)
                continue
            if cmd in ("/listen", "/wakeword"):
                should_exit, current_chat_id, last_thinking, last_user_prompt = _run_cli_listen_loop(
                    runtime,
                    agent,
                    current_chat_id,
                    last_thinking,
                    last_user_prompt,
                    provider_lock=provider_lock,
                    show_thinking_live=show_thinking_live,
                )
                if should_exit:
                    break
                continue
            if cmd == "/voice":
                if not runtime.audio_enabled:
                    print("\033[31m[System] Funkcje audio są wyłączone flagą --no-audio.\033[0m\n")
                    continue
                try:
                    runtime.stt.start()
                    input("\033[33m● Nagrywanie z mikrofonu... [Enter = stop]\033[0m")
                    user_input = runtime.stt.stop().strip()
                    print(f"\033[2mRozpoznano:\033[0m {user_input}")
                    if not user_input:
                        continue
                except Exception as exc:
                    Logger.printError(f"STT: {exc}")
                    continue

                get_audio = getattr(runtime.stt, "get_last_audio", None)
                audio, sample_rate = get_audio() if callable(get_audio) else (None, 16_000)
                vc = getattr(runtime, "voice_control", None) or VoiceControl()
                vc_enabled = bool(runtime.settings.get("voice_control_enabled", True))
                vc_res = vc.handle(
                    user_input,
                    audio=audio,
                    sample_rate=sample_rate,
                    enabled=vc_enabled,
                )
                if vc_res.matched:
                    outcome, current_chat_id, last_thinking, last_user_prompt, retry_prompt = (
                        _execute_cli_voice_command(
                            runtime,
                            agent,
                            vc_res,
                            current_chat_id,
                            last_thinking,
                            last_user_prompt,
                            in_listen_mode=False,
                        )
                    )
                    if outcome == "exit":
                        break
                    if outcome == "retry" and retry_prompt:
                        user_input = retry_prompt
                    else:
                        continue
            if cmd.startswith("/devices"):
                try:
                    import sounddevice as sd

                    parts = cmd.split()
                    stt_handle = getattr(runtime.stt, "handle", None)

                    if len(parts) > 1 and parts[1].isdigit():
                        dev_id = int(parts[1])
                        if stt_handle is not None and hasattr(stt_handle, "input_device"):
                            setattr(stt_handle, "input_device", dev_id)
                            print(f"\033[32m[STT] Ustawiono urządzenie wejściowe audio na ID {dev_id}.\033[0m\n")
                        else:
                            print("\033[33m[STT] Aktywny adapter audio nie obsługuje zmiany urządzenia.\033[0m\n")
                        continue

                    devices = sd.query_devices()
                    curr_dev = getattr(stt_handle, "input_device", None) if stt_handle is not None else None
                    default_in = curr_dev if curr_dev is not None else sd.default.device[0]
                    print("\n\033[2mDostępne mikrofony (wpisz '/devices <id>', aby zmienić):\033[0m")
                    found = False
                    for idx, dev in enumerate(devices):
                        if dev.get("max_input_channels", 0) > 0:
                            is_def = " \033[32m[AKTYWNY]\033[0m" if idx == default_in else ""
                            print(f"  \033[36m[{idx}]\033[0m {dev.get('name')}{is_def}")
                            found = True
                    if not found:
                        print("  \033[31mNie wykryto żadnego mikrofonu w systemie.\033[0m")
                    print()
                except Exception as exc:
                    print(f"\033[31mBłąd odczytu urządzeń audio: {exc}\033[0m\n")
                continue

            if cmd.startswith("/tts"):
                if not runtime.audio_enabled:
                    print("\033[31m[System] Funkcje audio są wyłączone flagą --no-audio.\033[0m\n")
                    continue
                parts = user_input.split(maxsplit=1)
                arg = parts[1].strip() if len(parts) > 1 else ""

                if arg.lower() in ("test", "demo"):
                    test_text = "Cześć! Synteza mowy Piper działa poprawnie."
                    if _cli_speak(
                        runtime,
                        test_text,
                        f"[TTS] Testowanie syntezy mowy: '{test_text}'... (Ctrl+C aby przerwać)",
                    ):
                        print("\033[32m[TTS] Odtwarzanie zakończone pomyślnie.\033[0m\n")
                    continue

                if arg and arg.lower() not in ("on", "off"):
                    if _cli_speak(
                        runtime,
                        arg,
                        f"[TTS] Odtwarzanie tekstu: '{arg}'... (Ctrl+C aby przerwać)",
                    ):
                        print("\033[32m[TTS] Odtwarzanie zakończone.\033[0m\n")
                    continue

                current_tts = bool(runtime.settings.get("tts_enabled", False))
                if arg.lower() == "on":
                    new_tts = True
                elif arg.lower() == "off":
                    new_tts = False
                else:
                    new_tts = not current_tts

                runtime.settings_store.update({"tts_enabled": new_tts})
                state_str = "\033[32mWŁĄCZONA\033[0m" if new_tts else "\033[31mWYŁĄCZONA\033[0m"
                print(f"[Jarvis] Automatyczna synteza mowy (TTS): {state_str}.\n")
                continue

            if cmd == "/think":
                if last_thinking:
                    _render_thinking_block(last_thinking)
                else:
                    print("\033[2m[Jarvis] Ostatnia odpowiedź nie zawierała procesu myślenia.\033[0m\n")
                continue

            if cmd == "/think live":
                show_thinking_live = not show_thinking_live
                state = "WŁĄCZONY" if show_thinking_live else "WYŁĄCZONY"
                print(f"\033[2m[Jarvis] Podgląd myślenia na żywo: {state}.\033[0m\n")
                continue
            if cmd == "/logs" or cmd.startswith("/logs "):
                parts = user_input.split(maxsplit=1)
                _handle_cli_logs(runtime, parts[1] if len(parts) > 1 else "")
                continue
            if cmd in ("/hardware", "/system"):
                service = _get_setup_service(runtime)
                status = service.get_status(
                    runtime.settings,
                    locked=bool(getattr(runtime, "config_locked", False)),
                )
                _render_cli_hardware(status)
                continue
            if cmd == "/models":
                agent = _handle_cli_models(
                    runtime, agent, current_chat_id, provider_lock=provider_lock
                )
                continue
            if cmd == "/setup":
                refreshed = _interactive_cli_setup(
                    runtime, agent, current_chat_id, ask_engine=True, provider_lock=provider_lock
                )
                if refreshed is not None:
                    agent = refreshed
                continue
            if cmd == "/apikey":
                if runtime.config_locked:
                    print("\033[33m[System] Konfiguracja jest zablokowana w tym trybie pracy.\033[0m\n")
                    continue
                try:
                    if sys.stdin.isatty():
                        import getpass
                        raw_key = getpass.getpass("Klucz API sesji (Enter = wyczyść): ").strip()
                    else:
                        raw_key = input("Klucz API sesji (Enter = wyczyść): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n\033[2mAnulowano.\033[0m\n")
                    continue
                runtime.set_api_key(raw_key)
                agent = _refresh_cli_after_setup(
                    runtime, agent, current_chat_id, provider_lock=provider_lock
                )
                if runtime.has_api_key():
                    print("\033[32m[System] Zastosowano klucz API w pamięci sesji.\033[0m\n")
                else:
                    print("\033[2m[System] Wyczyszczono klucz API sesji.\033[0m\n")
                continue

            current_chat_id, last_thinking, last_user_prompt = _run_cli_chat_turn(
                runtime,
                agent,
                user_input,
                current_chat_id,
                last_thinking,
                last_user_prompt,
                provider_lock=provider_lock,
                show_thinking_live=show_thinking_live,
            )
    finally:
        watcher_stop.set()

    return 0

