from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Iterator

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import main as app_main
from core.AgentAdapter import AgentBase, RealSTT, STTBase, TTSBase
from core.Attachments import Attachment, AttachmentStore
from core.ChatStore import ChatStore, SettingsStore
from core.Cli import _render_cli_banner, run_cli
from core.Interactions import InteractionBroker
from core.RuntimeConfig import RuntimeConfig
from core.VoiceControl import (
    DEFAULT_VOICE_COMMANDS,
    SpeechCapture,
    VoiceAuthResult,
    VoiceControl,
    normalize_voice_text,
)
from handlers.STTHandle import STTHandle
from handlers.ToolHandle import ToolHandle


# ---------------------------------------------------------------------------
# 1–4. Jednostkowe testy VoiceControl (normalizacja, dopasowanie, VoiceAuth)
# ---------------------------------------------------------------------------


def test_normalize_and_exact_matching_with_wake_prefix() -> None:
    vc = VoiceControl()

    res_stop = vc.match("Stop.")
    assert res_stop.matched is True
    assert res_stop.action == "stop_tts"
    assert res_stop.confidence == 1.0

    res_tts = vc.match("Włącz głos!")
    assert res_tts.matched is True
    assert res_tts.action == "tts_on"

    res_tts_ascii = vc.match("wylacz czytanie")
    assert res_tts_ascii.matched is True
    assert res_tts_ascii.action == "tts_off"

    res_wake = vc.match("Hey Jarvis, nowy czat.")
    assert res_wake.matched is True
    assert res_wake.action == "new_chat"
    assert res_wake.confidence == 1.0

    res_wake_pl = vc.match("Hej Jarvis! Tryb ciemny.")
    assert res_wake_pl.matched is True
    assert res_wake_pl.action == "theme_dark"

    res_jarvis_stop = vc.match("Jarvis stop")
    assert res_jarvis_stop.matched is True
    assert res_jarvis_stop.action == "stop_tts"

    assert normalize_voice_text("Łódź, żółć!") == "lodz zolc"


def test_no_false_positives_for_regular_sentences() -> None:
    vc = VoiceControl()

    for text in (
        "napisz wiersz o znaku stop",
        "bolą mnie stopy",
        "jarvis",
        "hey jarvis",
        "co nowego na czacie?",
        "otwórz plik ustawienia.json",
        "",
        "   ",
    ):
        res = vc.match(text)
        assert res.matched is False, f"Nieoczekiwane dopasowanie dla: {text!r}"
        assert res.action is None


def test_conservative_fuzzy_matching() -> None:
    vc = VoiceControl()

    fuzzy_match = vc.match("nowy czad")
    assert fuzzy_match.matched is True
    assert fuzzy_match.action == "new_chat"
    assert 0.88 <= fuzzy_match.confidence < 1.0

    for non_match in ("stopy", "stopa"):
        assert vc.match(non_match).matched is False


def test_voice_authorizer_hook_allow_reject_fail_closed_and_auth_audio() -> None:
    class FakeAuthorizer:
        def __init__(self, authorized: bool, score: float = 0.91) -> None:
            self.authorized = authorized
            self.score = score
            self.calls: list[tuple[Any, int]] = []

        def verify(self, audio: Any, sample_rate: int = 16_000) -> VoiceAuthResult:
            self.calls.append((audio, sample_rate))
            return VoiceAuthResult(
                authorized=self.authorized,
                score=self.score,
                speaker_id="owner" if self.authorized else None,
                reason="" if self.authorized else "Głos nie pasuje do profilu właściciela.",
            )

    samples = np.ones(1600, dtype=np.float32) * 0.2
    extended_samples = np.ones(3200, dtype=np.float32) * 0.3

    # Odrzucenie nieautoryzowanego mówcy
    reject_auth = FakeAuthorizer(authorized=False, score=0.22)
    vc_reject = VoiceControl(authorizer=reject_auth)
    rejected = vc_reject.handle("Nowy czat.", audio=samples, sample_rate=16_000)
    assert rejected.matched is True
    assert rejected.authorized is False
    assert rejected.action == "unauthorized"
    assert rejected.auth_score == pytest.approx(0.22)
    assert "właściciela" in rejected.message
    assert len(reject_auth.calls) == 1

    # Akceptacja uprawnionego mówcy + preferencja auth_audio nad audio
    allow_auth = FakeAuthorizer(authorized=True, score=0.94)
    vc_allow = VoiceControl(authorizer=allow_auth)
    capture = SpeechCapture(text="Stop.", audio=samples, sample_rate=16_000, auth_audio=extended_samples)
    allowed = vc_allow.handle(
        capture.text,
        audio=capture.audio,
        sample_rate=capture.sample_rate,
        auth_audio=capture.auth_audio,
    )
    assert allowed.matched is True
    assert allowed.authorized is True
    assert allowed.action == "stop_tts"
    assert allowed.auth_score == pytest.approx(0.94)
    assert allowed.speaker_id == "owner"
    assert allow_auth.calls[0][0] is extended_samples

    # Fail-closed przy braku próbki audio
    missing_audio = vc_allow.handle("Stop.", audio=None)
    assert missing_audio.matched is True
    assert missing_audio.authorized is False
    assert missing_audio.action == "unauthorized"

    # Wyłączenie VoiceControl całkowicie pomija dopasowanie
    disabled = vc_allow.handle("Stop.", audio=samples, enabled=False)
    assert disabled.matched is False
    assert disabled.action is None


# ---------------------------------------------------------------------------
# 5. Zachowanie surowego audio w STTHandle i RealSTT
# ---------------------------------------------------------------------------


def test_stt_handle_preserves_last_audio_and_transcribe_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = STTHandle(sample_rate=16_000, language="pl")
    fake_model = NS(
        transcribe=lambda audio, beam_size=5, language="pl": (
            [NS(text="  Nowy czat. ")],
            None,
        )
    )
    monkeypatch.setattr(handle, "_get_model", lambda: fake_model)

    buf = np.linspace(-0.2, 0.2, 1600, dtype=np.float32)
    text = handle.transcribe_audio(buf)
    assert text == "Nowy czat."
    assert handle.last_audio is not None
    assert handle.last_audio.dtype == np.float32
    assert handle.last_audio.ndim == 1
    assert len(handle.last_audio) == 1600

    # stop_recording_with_audio + RealSTT.get_last_audio / transcribe_audio
    class FakeStream:
        def __init__(self, **_kwargs: Any) -> None:
            self.stopped = False
            self.closed = False

        def start(self) -> None:
            pass

        def stop(self) -> None:
            self.stopped = True

        def close(self) -> None:
            self.closed = True

    fake_sd = NS(
        PortAudioError=RuntimeError,
        query_devices=lambda device=None, kind="input": {"max_input_channels": 1},
        InputStream=lambda **kwargs: FakeStream(**kwargs),
    )
    monkeypatch.setattr(STTHandle, "_sounddevice", staticmethod(lambda: fake_sd))

    handle.start_recording()
    assert handle.last_audio is None
    handle._audio_chunks.append(buf.reshape(-1, 1))
    rec_text, rec_audio, rec_sr = handle.stop_recording_with_audio()
    assert rec_text == "Nowy czat."
    assert rec_sr == 16_000
    assert np.allclose(rec_audio, buf)

    adapter = RealSTT(handle)
    assert adapter.transcribe_audio(buf) == "Nowy czat."
    got_audio, got_sr = adapter.get_last_audio()
    assert got_sr == 16_000
    assert np.allclose(got_audio, buf)


# ---------------------------------------------------------------------------
# Pomocnicze klasy do testów WebGui i CLI
# ---------------------------------------------------------------------------


class FakeSTT(STTBase):
    def __init__(self, transcripts: list[str], audio: Any | None = None) -> None:
        self.transcripts = list(transcripts)
        self.audio = audio if audio is not None else np.ones(1600, dtype=np.float32) * 0.1
        self.started = 0

    def start(self) -> None:
        self.started += 1

    def stop(self) -> str:
        if not self.transcripts:
            return ""
        return self.transcripts.pop(0)

    def get_last_audio(self) -> tuple[Any | None, int]:
        return self.audio, 16_000


class FakeTTS(TTSBase):
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stop_calls = 0

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        self.stop_calls += 1


class RecordingAgent(AgentBase):
    def __init__(self) -> None:
        self.stream_calls: list[str] = []
        self.reset_calls = 0
        self.loaded_histories: list[list[dict]] = []

    def reset(self) -> None:
        self.reset_calls += 1

    def load_history(self, messages: list[dict]) -> None:
        self.loaded_histories.append(list(messages))

    def stream(
        self, user_text: str, attachments: list[Attachment] | None = None
    ) -> Iterator[dict]:
        self.stream_calls.append(user_text)
        yield {"type": "token", "text": f"Echo: {user_text}"}


# ---------------------------------------------------------------------------
# 6. Integracja WebGui (/api/stt/stop, /api/voice/command, /api/voice/commands)
# ---------------------------------------------------------------------------


def _make_webgui_app(
    tmp_path: Path,
    *,
    transcripts: list[str],
    authorizer: Any = None,
    audio_enabled: bool = True,
):
    pytest.importorskip("httpx")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient
    from core.WebGui import create_app

    settings_store = SettingsStore(tmp_path / "settings.json")
    chat_store = ChatStore(tmp_path / "chats")
    attachment_store = AttachmentStore(tmp_path / "attachments")
    fake_stt = FakeSTT(transcripts)
    fake_tts = FakeTTS()
    agent = RecordingAgent()
    provider = NS(
        model="test-model",
        base_url="http://127.0.0.1:11434/v1",
        GetModels=lambda: [NS(id="test-model")],
        SetModel=lambda _name: True,
    )
    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=chat_store,
        tool_handle=ToolHandle(),
        provider=provider,
        stt=fake_stt,
        tts=fake_tts,
        agent_factory=lambda _cfg: agent,
        attachment_store=attachment_store,
        audio_enabled=audio_enabled,
        interaction_broker=InteractionBroker(),
        voice_control=VoiceControl(authorizer=authorizer),
    )
    return TestClient(create_app(runtime=runtime)), runtime, fake_tts, settings_store


def test_webgui_stt_stop_intercepts_commands_and_passes_prompts(tmp_path: Path) -> None:
    client, _runtime, fake_tts, settings_store = _make_webgui_app(
        tmp_path,
        transcripts=["Stop.", "Nowy czat.", "Jaka jest pogoda?", "Stop."],
    )
    with client:
        # 1. "Stop." -> wykonuje tts.stop() po stronie serwera
        r1 = client.post("/api/stt/stop")
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["text"] == "Stop."
        assert b1["command"]["matched"] is True
        assert b1["command"]["action"] == "stop_tts"
        assert b1["command"]["executed_on_server"] is True
        assert fake_tts.stop_calls == 1

        # 2. "Nowy czat." -> komenda UI po stronie klienta (executed_on_server=False)
        r2 = client.post("/api/stt/stop")
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["text"] == "Nowy czat."
        assert b2["command"]["matched"] is True
        assert b2["command"]["action"] == "new_chat"
        assert b2["command"]["executed_on_server"] is False

        # 3. Zwykłe pytanie -> brak komendy (trafia do #prompt / LLM)
        r3 = client.post("/api/stt/stop")
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["text"] == "Jaka jest pogoda?"
        assert b3["command"] is None

        # 4. Wyłączone sterowanie głosowe w ustawieniach
        settings_store.update({"voice_control_enabled": False})
        r4 = client.post("/api/stt/stop")
        assert r4.status_code == 200
        b4 = r4.json()
        assert b4["text"] == "Stop."
        assert b4["command"] is None
        assert fake_tts.stop_calls == 1


def test_webgui_stt_stop_rejects_unauthorized_speaker(tmp_path: Path) -> None:
    class RejectAuth:
        def verify(self, audio: Any, sample_rate: int = 16_000) -> VoiceAuthResult:
            return VoiceAuthResult(authorized=False, score=0.15, reason="Odmowa")

    client, _runtime, fake_tts, _store = _make_webgui_app(
        tmp_path, transcripts=["Stop."], authorizer=RejectAuth()
    )
    with client:
        resp = client.post("/api/stt/stop")
        assert resp.status_code == 200
        body = resp.json()
        assert body["text"] == "Stop."
        assert body["command"]["matched"] is True
        assert body["command"]["authorized"] is False
        assert body["command"]["action"] == "unauthorized"
        assert fake_tts.stop_calls == 0


def test_webgui_voice_command_endpoints_and_headless_503(tmp_path: Path) -> None:
    client, _runtime, fake_tts, settings_store = _make_webgui_app(
        tmp_path, transcripts=[]
    )
    with client:
        cmd_list = client.get("/api/voice/commands")
        assert cmd_list.status_code == 200
        assert cmd_list.json()["enabled"] is True
        actions = {c["action"] for c in cmd_list.json()["commands"]}
        assert {"stop_tts", "new_chat", "tts_on", "tts_off"}.issubset(actions)

        r_on = client.post("/api/voice/command", json={"text": "Włącz głos."})
        assert r_on.status_code == 200
        assert r_on.json()["command"]["action"] == "tts_on"
        assert settings_store.get()["tts_enabled"] is True

        r_off = client.post("/api/voice/command", json={"text": "Wyłącz głos."})
        assert r_off.status_code == 200
        assert r_off.json()["command"]["action"] == "tts_off"
        assert settings_store.get()["tts_enabled"] is False
        assert fake_tts.stop_calls == 1

    # Headless runtime (audio_enabled=False) -> /api/voice/command zwraca 503
    pytest.importorskip("httpx")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient
    from core.WebGui import create_app

    cfg = RuntimeConfig(data_dir=tmp_path / "headless_data", workspace=tmp_path)
    headless_rt = app_main.build_api_runtime(cfg, tool_factory=ToolHandle)
    with TestClient(create_app(runtime=headless_rt)) as headless_client:
        res = headless_client.post("/api/voice/command", json={"text": "Stop"})
        assert res.status_code == 503


# ---------------------------------------------------------------------------
# 7. Integracja CLI (run_cli z /voice i VoiceControl)
# ---------------------------------------------------------------------------


def _make_cli_runtime(
    tmp_path: Path,
    *,
    transcripts: list[str],
    authorizer: Any = None,
    tts_enabled: bool = True,
):
    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.update({"tts_enabled": tts_enabled})
    chat_store = ChatStore(tmp_path / "chats")
    attachment_store = AttachmentStore(tmp_path / "attachments")
    agent = RecordingAgent()
    fake_stt = FakeSTT(transcripts)
    fake_tts = FakeTTS()
    provider = NS(
        model="test-model",
        base_url="http://127.0.0.1:11434/v1",
        GetModels=lambda: [NS(id="test-model")],
        SetModel=lambda _name: True,
    )
    runtime = app_main.AppRuntime(
        settings_store=settings_store,
        chat_store=chat_store,
        tool_handle=ToolHandle(),
        provider=provider,
        stt=fake_stt,
        tts=fake_tts,
        agent_factory=lambda _cfg: agent,
        attachment_store=attachment_store,
        audio_enabled=True,
        interaction_broker=InteractionBroker(),
        voice_control=VoiceControl(authorizer=authorizer),
    )
    return runtime, agent, fake_tts


def test_cli_voice_commands_intercepted_before_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, agent, fake_tts = _make_cli_runtime(
        tmp_path,
        transcripts=[
            "Nowy czat.",
            "Wyłącz głos.",
            "Jaka jest pogoda?",
            "Zakończ program.",
        ],
    )
    # Kolejne inputy: /voice -> Enter (stop nagrania) x4
    inputs = iter(["/voice", "", "/voice", "", "/voice", "", "/voice", ""])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))

    rc = run_cli(runtime)
    assert rc == 0
    assert agent.reset_calls == 1
    assert runtime.settings["tts_enabled"] is False
    assert fake_tts.stop_calls >= 1
    assert agent.stream_calls == ["Jaka jest pogoda?"]


def test_cli_voice_command_rejected_by_authorizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class RejectAuth:
        def verify(self, audio: Any, sample_rate: int = 16_000) -> VoiceAuthResult:
            return VoiceAuthResult(authorized=False, score=0.1, reason="Nieznany mówca")

    runtime, agent, _fake_tts = _make_cli_runtime(
        tmp_path,
        transcripts=["Nowy czat."],
        authorizer=RejectAuth(),
    )
    inputs = iter(["/voice", "", "exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))

    rc = run_cli(runtime)
    assert rc == 0
    assert agent.reset_calls == 0
    assert agent.stream_calls == []
    out = capsys.readouterr().out
    assert "Nieznany mówca" in out


def test_cli_banner_is_compact_and_points_to_help(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _render_cli_banner("test-model", True, "http://127.0.0.1:11434/v1", tts_enabled=False)
    out = capsys.readouterr().out
    for essential in ("/voice", "/listen", "/tts", "/chats", "/reset", "/help", "exit"):
        assert essential in out
    for secondary in ("/apikey", "/hardware", "/logs", "/devices"):
        assert secondary not in out


def test_cli_help_commands_print_all_categories_and_voice_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime, agent, _fake_tts = _make_cli_runtime(tmp_path, transcripts=[])
    inputs = iter(["/help", "/pomoc", "/?", "/help voice", "exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))

    rc = run_cli(runtime)
    assert rc == 0
    assert agent.stream_calls == []
    out = capsys.readouterr().out
    assert "Dostępne komendy Jarvis CLI" in out
    for cmd_name in ("/voice", "/tts", "/devices", "/chats", "/load", "/reset", "/export", "/models", "/setup", "/hardware", "/apikey", "/think", "/logs", "/help"):
        assert cmd_name in out
    assert "Komendy głosowe (/voice)" in out
    assert "stop_tts" in out


def test_cli_help_works_in_offline_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime, agent, _fake_tts = _make_cli_runtime(tmp_path, transcripts=[])
    runtime.provider_warning = "Brak połączenia z serwerem modeli."
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    inputs = iter(["/help", "exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))

    rc = run_cli(runtime)
    assert rc == 0
    assert agent.stream_calls == []
    out = capsys.readouterr().out
    assert "Tryb offline: wpisz /help" in out
    assert "Dostępne komendy Jarvis CLI" in out


def test_all_actions_have_unique_phrases_and_english_aliases() -> None:
    vc = VoiceControl()
    seen: dict[str, str] = {}
    for spec in DEFAULT_VOICE_COMMANDS:
        for phrase in spec.phrases:
            norm = normalize_voice_text(phrase)
            assert norm, f"Pusta fraza w {spec.action}"
            assert norm not in seen, f"Kolizja frazy {norm!r} między {seen[norm]} a {spec.action}"
            seen[norm] = spec.action

    english_cases = {
        "Stop speaking.": "stop_tts",
        "Cancel response.": "stop_generation",
        "Hey Jarvis, new chat!": "new_chat",
        "Turn on voice.": "tts_on",
        "Voice off.": "tts_off",
        "Dark mode.": "theme_dark",
        "Light mode.": "theme_light",
        "Toggle theme.": "theme_toggle",
        "Open settings.": "open_settings",
        "Back to chat.": "open_chat",
        "Try again.": "retry_response",
        "Start listening.": "start_listening",
        "Stop listening.": "stop_listening",
        "Allow once.": "approval_allow",
        "Allow in session.": "approval_allow_session",
        "Deny.": "approval_deny",
        "Exit application.": "exit_app",
    }
    assert set(english_cases.values()) == {spec.action for spec in DEFAULT_VOICE_COMMANDS}
    for utterance, expected_action in english_cases.items():
        res = vc.match(utterance)
        assert res.matched is True, f"Nie dopasowano angielskiej komendy: {utterance!r}"
        assert res.action == expected_action

    assert vc.match("Zezwalam.").action == "approval_allow"
    assert vc.match("Zezwól w sesji.").action == "approval_allow_session"
    assert vc.match("Odmawiam.").action == "approval_deny"


def test_english_no_false_positives_for_regular_sentences() -> None:
    vc = VoiceControl()
    for sentence in (
        "tell me a story about a stop sign",
        "please explain how dark mode works in CSS",
        "open settings file in python",
        "can we chat about machine learning",
        "I want to cancel my subscription tomorrow",
    ):
        res = vc.match(sentence)
        assert res.matched is False, f"Nieoczekiwane dopasowanie dla: {sentence!r}"


def test_whisper_typos_and_wake_prefixes_without_false_positives() -> None:
    vc = VoiceControl()

    slip = vc.match("Cezwalam.")
    assert slip.matched is True
    assert slip.action == "approval_allow"

    hay = vc.match("Hay Jarvis, zezwól w sesji.")
    assert hay.matched is True
    assert hay.action == "approval_allow_session"

    assert vc.match("Zgoda.").action == "approval_allow"
    assert vc.match("Zatrzymaj.").action == "stop_tts"
    assert vc.match("Zatrzymaj na słuch.").action == "stop_listening"
    assert vc.match("zatrzymaj na słuchiewanie.").action == "stop_listening"
    assert vc.match("stop wakeworld").action == "stop_listening"
    assert vc.match("stop wake word").action == "stop_listening"
    assert vc.match("zatrzymaj słuch").action == "stop_listening"
    assert vc.match("włącz wake word").action == "start_listening"
    assert vc.match("nowy kot").matched is False
    assert vc.match("nowy czat proszę").matched is False


@pytest.mark.parametrize("text", [
    "Hej darwis, nowa rosmowa.",
    "Hej, Jarwiz nowa rozmowa.",
    "Hej Jarwis, nowa rozmowa.",
    "Hej Jarvis, otworzno wyczad.",
    "Hej Jarvis, otwórz nowy czat.",
])
def test_observed_whisper_new_chat_transcripts(text):
    result = VoiceControl().match(text)
    assert result.matched and result.action == "new_chat"


@pytest.mark.parametrize("text", ["hej darwis", "darwis", "Hej darwis, napisz historię o nowej rozmowie.", "hej jarwiz", "jarwiz", "Hej Jarwiz, napisz historię o nowej rozmowie."])
def test_wake_alias_alone_or_in_regular_prompt_is_not_command(text):
    assert not VoiceControl().match(text).matched
