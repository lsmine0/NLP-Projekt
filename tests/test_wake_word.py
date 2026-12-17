from __future__ import annotations

import builtins
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Iterator

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import main as app_main
from core.AgentAdapter import AgentBase, STTBase, TTSBase
from core.Attachments import Attachment, AttachmentStore
from core.ChatStore import ChatStore, SettingsStore
from core.Cli import run_cli
from core.Interactions import InteractionBroker
from core.RuntimeConfig import RuntimeConfig
from core.VoiceControl import VoiceAuthResult, VoiceControl
from handlers.ToolHandle import ToolHandle
from handlers.WakeWord import (
    WakeWordConfig,
    WakeWordDependencyError,
    WakeWordEvent,
    WakeWordListener,
)


class FakeWakeModel:
    """Atrapa modelu openWakeWord zwracająca zadane wyniki dla kolejnych ramek."""

    def __init__(self, scores: list[float] | None = None) -> None:
        self._scores = list(scores or [])
        self.reset_calls = 0
        self.predict_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def predict(self, _pcm_int16: Any) -> dict[str, float]:
        self.predict_calls += 1
        score = self._scores.pop(0) if self._scores else 0.0
        return {"hey_jarvis": score}


class FakeInputStream:
    def __init__(self, callback: Any) -> None:
        self.callback = callback
        self.stopped = False
        self.closed = False

    def push(self, amplitude: float = 0.0, samples: int = 1280) -> None:
        frame = np.full((samples, 1), amplitude, dtype=np.float32)
        self.callback(frame)

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class FakeSTTBuffer(STTBase):
    def __init__(self, transcript: str = "Jaka jest pogoda?") -> None:
        self.transcript = transcript
        self.transcribed_buffers: list[np.ndarray] = []

    def start(self) -> None:
        pass

    def stop(self) -> str:
        return self.transcript

    def transcribe_audio(self, audio: Any) -> str:
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        self.transcribed_buffers.append(arr)
        return self.transcript


def _wait_for_event(
    events: list[WakeWordEvent],
    event_type: str,
    timeout: float = 2.0,
) -> WakeWordEvent:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for ev in list(events):
            if ev.type == event_type:
                return ev
        time.sleep(0.01)
    raise AssertionError(f"Timeout waiting for event {event_type!r}; got {[e.type for e in events]}")


def test_wake_word_triggers_speech_silence_autostop_and_transcript() -> None:
    events: list[WakeWordEvent] = []
    model = FakeWakeModel([0.05, 0.82])
    streams: list[FakeInputStream] = []
    stt = FakeSTTBuffer("Jaka jest pogoda?")

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=0.08,
        no_speech_timeout=0.5,
        max_record_seconds=1.0,
        cooldown_seconds=0.05,
        pre_roll_seconds=0.3,
    )
    listener = WakeWordListener(
        stt=stt,
        voice_control=VoiceControl(),
        config=cfg,
        on_event=events.append,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )

    listener.start()
    try:
        stream = streams[0]
        stream.push(0.02)  # pre-roll 1 (score 0.05)
        stream.push(0.02)  # wake trigger (score 0.82)
        _wait_for_event(events, "recording_started")

        stream.push(0.25)  # mowa (powyżej progu RMS)
        stream.push(0.25)
        stream.push(0.001)  # cisza
        ev = _wait_for_event(events, "transcript_ready")
        assert ev.data["text"] == "Jaka jest pogoda?"
        assert len(stt.transcribed_buffers) == 1
    finally:
        listener.stop()


def test_wake_word_intercepts_voice_command_and_runs_server_hook() -> None:
    events: list[WakeWordEvent] = []
    server_actions: list[str] = []
    model = FakeWakeModel([0.9])
    streams: list[FakeInputStream] = []
    stt = FakeSTTBuffer("Stop.")

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=0.06,
        no_speech_timeout=0.5,
        max_record_seconds=1.0,
    )

    def on_server(cmd):
        server_actions.append(str(cmd.action))
        return cmd

    listener = WakeWordListener(
        stt=stt,
        voice_control=VoiceControl(),
        config=cfg,
        on_event=events.append,
        on_server_command=on_server,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    try:
        streams[0].push(0.01)
        _wait_for_event(events, "recording_started")
        streams[0].push(0.2)
        streams[0].push(0.0)
        ev = _wait_for_event(events, "command_executed")
        assert ev.data["command"]["action"] == "stop_tts"
        assert server_actions == ["stop_tts"]
        assert not any(e.type == "transcript_ready" for e in events)
    finally:
        listener.stop()


def test_wake_word_no_speech_timeout_skips_transcription() -> None:
    events: list[WakeWordEvent] = []
    model = FakeWakeModel([0.95])
    streams: list[FakeInputStream] = []
    stt = FakeSTTBuffer("Nie powinno być wywołane")

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=0.08,
        no_speech_timeout=0.1,
        max_record_seconds=1.0,
    )
    listener = WakeWordListener(
        stt=stt,
        voice_control=VoiceControl(),
        config=cfg,
        on_event=events.append,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    try:
        streams[0].push(0.01)
        _wait_for_event(events, "recording_started")
        streams[0].push(0.0)
        ev = _wait_for_event(events, "no_speech")
        assert "Nie usłyszano" in ev.data["message"]
        assert stt.transcribed_buffers == []
    finally:
        listener.stop()


def test_wake_word_max_record_seconds_cuts_off_continuous_speech() -> None:
    events: list[WakeWordEvent] = []
    model = FakeWakeModel([0.9])
    streams: list[FakeInputStream] = []
    stt = FakeSTTBuffer("Długa wypowiedź")

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=5.0,
        no_speech_timeout=5.0,
        max_record_seconds=0.12,
    )
    listener = WakeWordListener(
        stt=stt,
        voice_control=VoiceControl(),
        config=cfg,
        on_event=events.append,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    try:
        streams[0].push(0.01)
        _wait_for_event(events, "recording_started")
        # Ciągła mowa (brak ciszy) aż do limitu max_record_seconds
        streams[0].push(0.3)
        time.sleep(0.14)
        streams[0].push(0.3)
        ev = _wait_for_event(events, "transcript_ready")
        assert ev.data["text"] == "Długa wypowiedź"
    finally:
        listener.stop()


def test_wake_word_cooldown_prevents_double_trigger() -> None:
    events: list[WakeWordEvent] = []
    # 5 wysokich wyników z rzędu; po 1. trafieniu reszta w stanie recording lub cooldown
    model = FakeWakeModel([0.95, 0.95, 0.95, 0.95, 0.95])
    streams: list[FakeInputStream] = []
    stt = FakeSTTBuffer("Nowy czat.")

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=0.05,
        no_speech_timeout=0.1,
        cooldown_seconds=5.0,
    )
    listener = WakeWordListener(
        stt=stt,
        voice_control=VoiceControl(),
        config=cfg,
        on_event=events.append,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    try:
        streams[0].push(0.01)  # trigger #1
        _wait_for_event(events, "recording_started")
        streams[0].push(0.2)
        streams[0].push(0.0)
        _wait_for_event(events, "command_executed")
        # Kolejne ramki podczas długiego cooldownu nie mogą wybudzić drugi raz
        streams[0].push(0.01)
        streams[0].push(0.01)
        time.sleep(0.08)
        detections = [e for e in events if e.type == "wake_word_detected"]
        assert len(detections) == 1
        assert model.reset_calls >= 2
    finally:
        listener.stop()


def test_wake_word_pauses_during_tts() -> None:
    events: list[WakeWordEvent] = []
    model = FakeWakeModel([0.99, 0.99])
    streams: list[FakeInputStream] = []
    speaking = True

    cfg = WakeWordConfig(threshold=0.5, pause_during_tts=True, tts_grace_seconds=0.05)
    listener = WakeWordListener(
        stt=FakeSTTBuffer(),
        voice_control=VoiceControl(),
        config=cfg,
        is_speaking_fn=lambda: speaking,
        on_event=events.append,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    try:
        streams[0].push(0.2)
        streams[0].push(0.2)
        time.sleep(0.08)
        assert model.predict_calls == 0
        assert not any(e.type == "wake_word_detected" for e in events)
    finally:
        listener.stop()


def test_wake_word_barge_in_stops_tts_by_default() -> None:
    events: list[WakeWordEvent] = []
    model = FakeWakeModel([0.85])
    stt = FakeSTTBuffer("Stop.")
    streams: list[FakeInputStream] = []
    speaking = True
    tts_stopped = False

    def stop_tts() -> None:
        nonlocal speaking, tts_stopped
        tts_stopped = True
        speaking = False

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=0.05,
        no_speech_timeout=0.2,
    )
    listener = WakeWordListener(
        stt=stt,
        voice_control=VoiceControl(),
        config=cfg,
        is_speaking_fn=lambda: speaking,
        on_wake_word=stop_tts,
        on_event=events.append,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    try:
        streams[0].push(0.2)
        _wait_for_event(events, "recording_started")
        assert tts_stopped is True
        streams[0].push(0.2)
        streams[0].push(0.0)
        ev = _wait_for_event(events, "command_executed")
        assert ev.data["command"]["action"] == "stop_tts"
    finally:
        listener.stop()


def test_wake_word_passes_extended_preroll_to_authorizer_and_rejects() -> None:
    events: list[WakeWordEvent] = []
    captured_audio_lengths: list[int] = []

    class RejectingAuth:
        def verify(self, audio: Any, sample_rate: int = 16_000) -> VoiceAuthResult:
            captured_audio_lengths.append(len(audio))
            return VoiceAuthResult(authorized=False, score=0.1, reason="Brak autoryzacji")

    model = FakeWakeModel([0.0, 0.0, 0.92])
    streams: list[FakeInputStream] = []
    stt = FakeSTTBuffer("Nowy czat.")

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=0.06,
        pre_roll_seconds=0.5,
    )
    listener = WakeWordListener(
        stt=stt,
        voice_control=VoiceControl(authorizer=RejectingAuth()),
        config=cfg,
        on_event=events.append,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    try:
        streams[0].push(0.02)  # pre-roll frame 1
        streams[0].push(0.02)  # pre-roll frame 2
        streams[0].push(0.02)  # wake frame (also in pre-roll)
        _wait_for_event(events, "recording_started")
        streams[0].push(0.2)   # command frame
        streams[0].push(0.0)
        ev = _wait_for_event(events, "auth_rejected")
        assert ev.data["command"]["authorized"] is False
        assert len(captured_audio_lengths) == 1
        # auth_audio zawiera pre-roll + komendę (więcej niż sama komenda)
        assert captured_audio_lengths[0] > len(stt.transcribed_buffers[0])
    finally:
        listener.stop()


def test_wake_word_stop_listening_command_stops_listener() -> None:
    events: list[WakeWordEvent] = []
    model = FakeWakeModel([0.91])
    streams: list[FakeInputStream] = []
    stt = FakeSTTBuffer("Zatrzymaj rozpoznawanie.")

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=0.06,
    )
    listener = WakeWordListener(
        stt=stt,
        voice_control=VoiceControl(),
        config=cfg,
        on_event=events.append,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    streams[0].push(0.01)
    _wait_for_event(events, "recording_started")
    streams[0].push(0.2)
    streams[0].push(0.0)
    ev = _wait_for_event(events, "command_executed")
    assert ev.data["command"]["action"] == "stop_listening"
    time.sleep(0.1)
    assert listener.is_running is False
    assert streams[0].closed is True


def test_wake_word_manual_trigger_records_without_wake_phrase() -> None:
    events: list[WakeWordEvent] = []
    # Model nigdy nie zwraca wake word (0.0), ale trigger_recording() uruchamia nagrywanie
    model = FakeWakeModel([0.0, 0.0])
    streams: list[FakeInputStream] = []
    stt = FakeSTTBuffer("Zezwól w sesji.")

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=0.06,
        no_speech_timeout=0.5,
    )
    listener = WakeWordListener(
        stt=stt,
        voice_control=VoiceControl(),
        config=cfg,
        on_event=events.append,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    try:
        assert listener.trigger_recording(no_speech_timeout=0.5) is True
        _wait_for_event(events, "recording_started")
        streams[0].push(0.25)
        streams[0].push(0.0)
        ev = _wait_for_event(events, "command_executed")
        assert ev.data["command"]["action"] == "approval_allow_session"
        assert not any(e.type == "wake_word_detected" for e in events)
    finally:
        listener.stop()


def test_wake_word_trigger_during_transcribing_queues_second_recording() -> None:
    events: list[WakeWordEvent] = []
    model = FakeWakeModel([0.0, 0.0, 0.0])
    streams: list[FakeInputStream] = []
    retriggered: list[bool] = []
    responses = iter(["Hey Jarvis", "Zezwól w sesji."])

    class MultiSTT:
        def transcribe_audio(self, _audio: Any) -> str:
            return next(responses)

    listener: WakeWordListener | None = None

    def handle_event(ev: WakeWordEvent) -> None:
        events.append(ev)
        if ev.type == "transcript_ready" and listener is not None and not retriggered:
            retriggered.append(listener.trigger_recording(no_speech_timeout=0.5))

    cfg = WakeWordConfig(
        threshold=0.5,
        speech_rms_threshold=0.05,
        silence_timeout=0.06,
        no_speech_timeout=0.5,
    )
    listener = WakeWordListener(
        stt=MultiSTT(),
        voice_control=VoiceControl(),
        config=cfg,
        on_event=handle_event,
        model_factory=lambda _c: model,
        stream_factory=lambda _c, cb: streams.append(FakeInputStream(cb)) or streams[-1],
    )
    listener.start()
    try:
        assert listener.trigger_recording(no_speech_timeout=0.5) is True
        _wait_for_event(events, "recording_started")
        streams[0].push(0.25)
        streams[0].push(0.0)
        _wait_for_event(events, "transcript_ready")
        assert retriggered == [True]
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if sum(1 for e in events if e.type == "recording_started") >= 2:
                break
            time.sleep(0.02)
        assert sum(1 for e in events if e.type == "recording_started") >= 2
        streams[0].push(0.25)
        streams[0].push(0.0)
        ev = _wait_for_event(events, "command_executed")
        assert ev.data["command"]["action"] == "approval_allow_session"
    finally:
        listener.stop()


def test_wake_word_missing_dependency_raises_clean_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("openwakeword"):
            raise ImportError("No module named 'openwakeword'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    listener = WakeWordListener(stt=FakeSTTBuffer(), voice_control=VoiceControl())
    with pytest.raises(WakeWordDependencyError, match="openwakeword"):
        listener.start()


# ---------------------------------------------------------------------------
# CLI /listen integration test
# ---------------------------------------------------------------------------


class RecordingAgent(AgentBase):
    def __init__(self) -> None:
        self.stream_calls: list[str] = []
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def load_history(self, _messages: list[dict]) -> None:
        pass

    def stream(
        self, user_text: str, attachments: list[Attachment] | None = None
    ) -> Iterator[dict]:
        self.stream_calls.append(user_text)
        yield {"type": "token", "text": f"Echo: {user_text}"}


class FakeTTS(TTSBase):
    def __init__(self) -> None:
        self.stop_calls = 0

    def speak(self, _text: str) -> None:
        pass

    def stop(self) -> None:
        self.stop_calls += 1


class ScriptedWakeWord:
    def __init__(self, scripted_events: list[WakeWordEvent]) -> None:
        self.config = WakeWordConfig(model="hey_jarvis")
        self._scripted = list(scripted_events)
        self._listeners: list[Any] = []
        self.is_running = False
        self.start_calls = 0
        self.stop_calls = 0

    def add_listener(self, cb: Any) -> None:
        self._listeners.append(cb)

    def remove_listener(self, cb: Any) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)

    def start(self) -> None:
        self.is_running = True
        self.start_calls += 1

        def emit_all() -> None:
            time.sleep(0.02)
            for ev in self._scripted:
                for cb in list(self._listeners):
                    cb(ev)
                time.sleep(0.01)
            self.is_running = False

        threading.Thread(target=emit_all, daemon=True).start()

    def stop(self) -> None:
        self.is_running = False
        self.stop_calls += 1


def test_cli_listen_mode_executes_commands_and_chat_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vc = VoiceControl()
    cmd_new = vc.handle("Nowy czat.").to_dict()
    cmd_stop_listen = vc.handle("Zatrzymaj rozpoznawanie.").to_dict()
    fake_ww = ScriptedWakeWord(
        [
            WakeWordEvent("wake_word_detected", {"model": "hey_jarvis", "score": 0.9}),
            WakeWordEvent("command_executed", {"text": "Nowy czat.", "command": cmd_new}),
            WakeWordEvent("transcript_ready", {"text": "Cześć Jarvis"}),
            WakeWordEvent(
                "command_executed",
                {"text": "Zatrzymaj rozpoznawanie.", "command": cmd_stop_listen},
            ),
        ]
    )

    agent = RecordingAgent()
    runtime = app_main.AppRuntime(
        settings_store=SettingsStore(tmp_path / "settings.json"),
        chat_store=ChatStore(tmp_path / "chats"),
        tool_handle=ToolHandle(),
        provider=NS(
            model="test-model",
            base_url="http://127.0.0.1:11434/v1",
            GetModels=lambda: [NS(id="test-model")],
            SetModel=lambda _n: True,
        ),
        stt=FakeSTTBuffer(),
        tts=FakeTTS(),
        agent_factory=lambda _cfg: agent,
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=True,
        interaction_broker=InteractionBroker(),
        voice_control=vc,
        wake_word=fake_ww,
    )

    inputs = iter(["/listen", "exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(inputs))

    rc = run_cli(runtime)
    assert rc == 0
    assert fake_ww.start_calls == 1
    assert fake_ww.stop_calls >= 1
    assert agent.reset_calls == 1
    assert agent.stream_calls == ["Cześć Jarvis"]


def test_cli_listen_voice_approval_allows_tool_via_wake_word_or_trigger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vc = VoiceControl()
    broker = InteractionBroker()
    pending = broker.register_approval(
        tool="search_web",
        risk=["read", "external"],
        arguments={"query": "kurs euro"},
        allow_session=True,
    )
    resolved_decisions: list[str | None] = []

    class ApprovalAgent(AgentBase):
        def reset(self) -> None:
            pass

        def load_history(self, _messages: list[dict]) -> None:
            pass

        def stream(
            self, user_text: str, attachments: list[Attachment] | None = None
        ) -> Iterator[dict]:
            yield {
                "type": "approval_required",
                "id": pending.id,
                "tool": "search_web",
                "source": "builtin",
                "risk": ["read", "external"],
                "arguments": {"query": "kurs euro"},
                "allow_session": True,
            }
            resolved_decisions.append(pending.decision)
            yield {"type": "token", "text": "Gotowe."}

    class ApprovalWakeWord:
        def __init__(self) -> None:
            self.config = WakeWordConfig(model="hey_jarvis")
            self._listeners: list[Any] = []
            self.is_running = False
            self.trigger_calls: list[float | None] = []
            self._cmd_allow_session = vc.handle("Zezwól w sesji.").to_dict()
            self._cmd_stop_listen = vc.handle("Zatrzymaj rozpoznawanie.").to_dict()

        def add_listener(self, cb: Any) -> None:
            self._listeners.append(cb)

        def remove_listener(self, cb: Any) -> None:
            if cb in self._listeners:
                self._listeners.remove(cb)

        def _emit(self, ev: WakeWordEvent) -> None:
            for cb in list(self._listeners):
                cb(ev)

        def start(self) -> None:
            self.is_running = True

            def emit_initial() -> None:
                time.sleep(0.02)
                self._emit(WakeWordEvent("transcript_ready", {"text": "Sprawdź kurs euro"}))

            threading.Thread(target=emit_initial, daemon=True).start()

        def trigger_recording(self, *, no_speech_timeout: float | None = None) -> bool:
            self.trigger_calls.append(no_speech_timeout)
            call_num = len(self.trigger_calls)

            def emit_reply() -> None:
                time.sleep(0.02)
                if call_num == 1:
                    self._emit(WakeWordEvent("transcript_ready", {"text": "Hey Jarvis"}))
                elif call_num == 2:
                    self._emit(
                        WakeWordEvent(
                            "command_executed",
                            {"text": "Zezwól w sesji.", "command": self._cmd_allow_session},
                        )
                    )
                    time.sleep(0.05)
                    self._emit(
                        WakeWordEvent(
                            "command_executed",
                            {
                                "text": "Zatrzymaj rozpoznawanie.",
                                "command": self._cmd_stop_listen,
                            },
                        )
                    )

            threading.Thread(target=emit_reply, daemon=True).start()
            return True

        def stop(self) -> None:
            self.is_running = False

    fake_ww = ApprovalWakeWord()
    runtime = app_main.AppRuntime(
        settings_store=SettingsStore(tmp_path / "settings.json"),
        chat_store=ChatStore(tmp_path / "chats"),
        tool_handle=ToolHandle(),
        provider=NS(
            model="test-model",
            base_url="http://127.0.0.1:11434/v1",
            GetModels=lambda: [NS(id="test-model")],
            SetModel=lambda _n: True,
        ),
        stt=FakeSTTBuffer(),
        tts=FakeTTS(),
        agent_factory=lambda _cfg: ApprovalAgent(),
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=True,
        interaction_broker=broker,
        voice_control=vc,
        wake_word=fake_ww,
    )

    inputs = iter(["/listen", "exit"])

    def scripted_input(prompt: str = "") -> str:
        assert "Zgoda:" not in prompt, "Blokujący input() nie powinien być użyty w /listen!"
        return next(inputs)

    monkeypatch.setattr("builtins.input", scripted_input)

    rc = run_cli(runtime)
    assert rc == 0
    assert len(fake_ww.trigger_calls) == 2
    assert resolved_decisions == ["allow_session"]
    assert pending.resolved is True


# ---------------------------------------------------------------------------
# WebGui wakeword endpoints & headless 503
# ---------------------------------------------------------------------------


def test_webgui_wakeword_endpoints_and_headless_503(tmp_path: Path) -> None:
    pytest.importorskip("httpx")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient
    from core.WebGui import create_app

    class DummyWakeWord:
        def __init__(self) -> None:
            self.config = WakeWordConfig()
            self.is_running = False
            self._listeners: list[Any] = []
            self._on_server_command: Any = None

        def add_listener(self, cb: Any) -> None:
            self._listeners.append(cb)

        def configure(self, **kwargs: Any) -> None:
            pass

        def start(self) -> None:
            self.is_running = True

        def stop(self) -> None:
            self.is_running = False

        def status(self) -> dict[str, Any]:
            return {
                "available": True,
                "running": self.is_running,
                "state": "listening" if self.is_running else "idle",
                "model": "hey_jarvis",
                "threshold": 0.5,
                "error": None,
            }

    runtime = app_main.AppRuntime(
        settings_store=SettingsStore(tmp_path / "settings.json"),
        chat_store=ChatStore(tmp_path / "chats"),
        tool_handle=ToolHandle(),
        provider=NS(
            model="test-model",
            base_url="http://127.0.0.1:11434/v1",
            GetModels=lambda: [NS(id="test-model")],
            SetModel=lambda _n: True,
        ),
        stt=FakeSTTBuffer(),
        tts=FakeTTS(),
        agent_factory=lambda _cfg: RecordingAgent(),
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=True,
        interaction_broker=InteractionBroker(),
        voice_control=VoiceControl(),
        wake_word=DummyWakeWord(),
    )
    with TestClient(create_app(runtime=runtime)) as client:
        st0 = client.get("/api/voice/wakeword/status").json()
        assert st0["running"] is False

        st1 = client.post("/api/voice/wakeword/start").json()
        assert st1["running"] is True
        assert st1["state"] == "listening"

        st2 = client.post("/api/voice/wakeword/stop").json()
        assert st2["running"] is False

    cfg = RuntimeConfig(data_dir=tmp_path / "headless", workspace=tmp_path)
    headless_rt = app_main.build_api_runtime(cfg, tool_factory=ToolHandle)
    with TestClient(create_app(runtime=headless_rt)) as headless_client:
        assert headless_client.post("/api/voice/wakeword/start").status_code == 503
        assert headless_client.get("/api/voice/events").status_code == 503
