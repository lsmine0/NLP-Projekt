"""Lokalna detekcja słowa wybudzającego (wake word) z użyciem openWakeWord."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, fields, replace
from importlib.util import find_spec
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable

from core import Logger
from core.VoiceControl import VoiceCommandResult, VoiceControl
from handlers.STTHandle import EmptyRecordingError, SilenceDetectedError


class WakeWordError(RuntimeError):
    """Bazowy wyjątek błędów obsługi wake word."""


class WakeWordDependencyError(WakeWordError):
    """Wymagany pakiet (np. openwakeword, sounddevice, onnxruntime) nie jest zainstalowany."""


class WakeWordModelError(WakeWordError):
    """Nie udało się pobrać lub załadować modelu wake word."""


@dataclass(frozen=True)
class WakeWordConfig:
    """Konfiguracja detektora słowa wybudzającego i automatycznego nagrywania."""

    model: str = "hey_jarvis"
    threshold: float = 0.25
    sample_rate: int = 16_000
    chunk_samples: int = 1280
    input_device: int | str | None = None
    speech_rms_threshold: float = 0.01
    silence_timeout: float = 1.5
    no_speech_timeout: float = 5.0
    max_record_seconds: float = 60.0
    cooldown_seconds: float = 1.0
    pre_roll_seconds: float = 1.5
    pause_during_tts: bool = False
    tts_barge_in_margin: float = 0.0
    tts_grace_seconds: float = 0.5


@dataclass(frozen=True)
class WakeWordEvent:
    """Zdarzenie emitowane przez nasłuchiwanie wake word (SSE / CLI)."""

    type: str
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "timestamp": self.timestamp,
            **self.data,
        }


class WakeWordListener:
    """Ciągły strumień 16 kHz zarządzający stanem wake word -> nagrywanie -> STT."""

    def __init__(
        self,
        stt: Any,
        voice_control: VoiceControl,
        *,
        config: WakeWordConfig | None = None,
        is_speaking_fn: Callable[[], bool] | None = None,
        on_wake_word: Callable[[], None] | None = None,
        voice_control_enabled_fn: Callable[[], bool] | None = None,
        on_event: Callable[[WakeWordEvent], None] | None = None,
        on_server_command: Callable[[VoiceCommandResult], VoiceCommandResult] | None = None,
        model_factory: Callable[[WakeWordConfig], Any] | None = None,
        stream_factory: Callable[[WakeWordConfig, Callable[..., None]], Any] | None = None,
    ) -> None:
        self._stt = stt
        self._voice_control = voice_control
        self.config = config or WakeWordConfig()
        self._is_speaking_fn = is_speaking_fn
        self._on_wake_word = on_wake_word
        self._voice_control_enabled_fn = voice_control_enabled_fn
        self._on_server_command = on_server_command
        self._model_factory = model_factory
        self._stream_factory = stream_factory

        self._listeners: list[Callable[[WakeWordEvent], None]] = []
        if on_event is not None:
            self._listeners.append(on_event)
        self._listeners_lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._state_lock = threading.Lock()

        self._state = "idle"
        self._last_error: str | None = None
        self._stop_event = threading.Event()
        self._manual_trigger = threading.Event()
        self._manual_no_speech_timeout: float | None = None
        self._frame_queue: queue.Queue[Any] = queue.Queue(maxsize=256)
        self._stream: Any | None = None
        self._worker: threading.Thread | None = None
        self._model: Any | None = None

    @staticmethod
    def is_available() -> bool:
        """Sprawdza obecność wymaganych pakietów bez ich importowania."""
        return all(
            find_spec(mod) is not None
            for mod in ("openwakeword", "onnxruntime", "sounddevice", "numpy")
        )

    @property
    def is_running(self) -> bool:
        with self._lifecycle_lock:
            return bool(
                self._worker is not None
                and self._worker.is_alive()
                and not self._stop_event.is_set()
            )

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            state = self._state
            last_error = self._last_error
        return {
            "available": self.is_available(),
            "running": self.is_running,
            "state": state,
            "model": self.config.model,
            "threshold": self.config.threshold,
            "error": last_error,
        }

    def add_listener(self, callback: Callable[[WakeWordEvent], None]) -> None:
        with self._listeners_lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[WakeWordEvent], None]) -> None:
        with self._listeners_lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def configure(self, **kwargs: Any) -> WakeWordConfig:
        valid_names = {f.name for f in fields(WakeWordConfig)}
        updates = {k: v for k, v in kwargs.items() if k in valid_names and v is not None}
        if not updates:
            return self.config
        old_model = self.config.model
        self.config = replace(self.config, **updates)
        if "model" in updates and updates["model"] != old_model:
            self._model = None
        return self.config

    def _set_state(self, state: str, error: str | None = None) -> None:
        with self._state_lock:
            self._state = state
            if error is not None:
                self._last_error = error

    def _emit(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        event = WakeWordEvent(type=event_type, data=dict(data or {}))
        with self._listeners_lock:
            callbacks = list(self._listeners)
        for cb in callbacks:
            try:
                cb(event)
            except Exception:
                pass

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_factory is not None:
            self._model = self._model_factory(self.config)
            return self._model

        try:
            from openwakeword.model import Model
            from openwakeword.utils import download_models
        except ImportError as exc:
            raise WakeWordDependencyError(
                "Brak pakietu openwakeword. Zainstaluj: pip install openwakeword"
            ) from exc

        model_ref = str(self.config.model or "hey_jarvis").strip() or "hey_jarvis"
        is_local_path = Path(model_ref).expanduser().is_file()
        try:
            self._model = Model(
                wakeword_models=[model_ref],
                inference_framework="onnx",
            )
            return self._model
        except Exception as first_exc:
            if is_local_path:
                raise WakeWordModelError(
                    f"Nie można załadować modelu wake word '{model_ref}': {first_exc}"
                ) from first_exc
            try:
                download_models(model_names=[model_ref])
            except Exception as dl_exc:
                Logger.printWarning(
                    f"[WakeWord] Nie udało się pobrać modelu '{model_ref}' ({dl_exc}) — próbuję użyć cache."
                )
            try:
                self._model = Model(
                    wakeword_models=[model_ref],
                    inference_framework="onnx",
                )
            except Exception as exc:
                raise WakeWordModelError(
                    f"Nie można załadować modelu wake word '{model_ref}': {exc}"
                ) from exc
            return self._model

    def _open_stream(self, callback: Callable[..., None]) -> Any:
        if self._stream_factory is not None:
            return self._stream_factory(self.config, callback)
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise WakeWordDependencyError(
                "Brak pakietu sounddevice. Zainstaluj: pip install sounddevice"
            ) from exc

        try:
            stream = sd.InputStream(
                device=self.config.input_device,
                samplerate=self.config.sample_rate,
                channels=1,
                blocksize=self.config.chunk_samples,
                dtype="float32",
                callback=callback,
            )
            stream.start()
            return stream
        except Exception as exc:
            raise WakeWordError(
                f"Nie można uruchomić mikrofonu dla wake word: {exc}"
            ) from exc

    def _audio_callback(self, indata: Any, *_args: Any) -> None:
        if self._stop_event.is_set():
            return
        try:
            frame = indata[:, 0].copy() if getattr(indata, "ndim", 1) > 1 else indata.copy()
        except Exception:
            frame = indata
        try:
            self._frame_queue.put_nowait(frame)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                pass

    def _close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        for method_name in ("stop", "close"):
            fn = getattr(stream, method_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

    @staticmethod
    def _drain_queue(q: queue.Queue[Any]) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                return

    def start(self) -> None:
        """Uruchamia ciągłe nasłuchiwanie słowa wybudzającego w wątku w tle."""
        with self._lifecycle_lock:
            if self.is_running:
                return
            self._last_error = None
            model = self._load_model()
            reset_fn = getattr(model, "reset", None)
            if callable(reset_fn):
                try:
                    reset_fn()
                except Exception:
                    pass

            self._stop_event.clear()
            self._manual_trigger.clear()
            self._manual_no_speech_timeout = None
            self._drain_queue(self._frame_queue)
            self._stream = self._open_stream(self._audio_callback)
            self._set_state("listening", None)
            worker = threading.Thread(
                target=self._run_loop,
                args=(model,),
                name="wake-word-worker",
                daemon=True,
            )
            self._worker = worker
            worker.start()
        Logger.printInfo(
            f"[WakeWord] Nasłuchiwanie aktywne (model={self.config.model}, threshold={self.config.threshold:.2f})."
        )
        self._emit("status", self.status())

    def trigger_recording(self, *, no_speech_timeout: float | None = None) -> bool:
        """Natychmiast przełącza aktywny nasłuch na nagrywanie komendy bez wake word."""
        with self._state_lock:
            state = self._state
        if not self.is_running or state not in ("listening", "transcribing"):
            return False
        self._manual_no_speech_timeout = no_speech_timeout
        self._manual_trigger.set()
        return True

    def stop(self) -> None:
        """Zatrzymuje nasłuchiwanie i zwalnia strumień mikrofonu."""
        with self._lifecycle_lock:
            self._stop_event.set()
            self._manual_trigger.clear()
            self._close_stream()
            worker = self._worker
            self._worker = None
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2.0)
        self._drain_queue(self._frame_queue)
        self._set_state("idle")
        self._emit("status", self.status())

    def close(self) -> None:
        self.stop()

    def _run_loop(self, model: Any) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            self._set_state("idle", f"Brak pakietu numpy: {exc}")
            self._emit("error", {"message": self._last_error})
            return

        cfg = self.config
        preroll_chunks = max(
            1, int(round((cfg.pre_roll_seconds * cfg.sample_rate) / max(1, cfg.chunk_samples)))
        )
        pre_roll: deque[Any] = deque(maxlen=preroll_chunks)
        cooldown_until = 0.0
        tts_quiet_until = 0.0
        tts_reset_done = False
        near_miss_peak = 0.0
        near_miss_rms = 0.0
        near_miss_started = 0.0
        near_miss_name = cfg.model
        tts_diag_active = False
        tts_diag_started = 0.0
        tts_diag_frames = 0
        tts_diag_max_score = 0.0
        tts_diag_max_rms = 0.0

        rec_active = False
        recorded: list[Any] = []
        wake_preroll: list[Any] = []
        speech_started = False
        rec_start = 0.0
        last_speech = 0.0
        active_no_speech_timeout = cfg.no_speech_timeout

        def reset_tts_diag() -> None:
            nonlocal tts_diag_active, tts_diag_started, tts_diag_frames, tts_diag_max_score, tts_diag_max_rms
            tts_diag_active = False
            tts_diag_started = 0.0
            tts_diag_frames = 0
            tts_diag_max_score = 0.0
            tts_diag_max_rms = 0.0

        def reset_model() -> None:
            fn = getattr(model, "reset", None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

        try:
            while not self._stop_event.is_set():
                try:
                    frame = self._frame_queue.get(timeout=0.05)
                except queue.Empty:
                    frame = None

                now = time.monotonic()
                cfg = self.config

                if not rec_active:
                    if self._manual_trigger.is_set():
                        self._manual_trigger.clear()
                        near_miss_peak = 0.0
                        reset_tts_diag()
                        reset_model()
                        wake_preroll = list(pre_roll)
                        pre_roll.clear()
                        recorded = []
                        speech_started = False
                        rec_start = now
                        last_speech = now
                        active_no_speech_timeout = (
                            self._manual_no_speech_timeout or cfg.no_speech_timeout
                        )
                        self._manual_no_speech_timeout = None
                        rec_active = True
                        self._set_state("recording")
                        Logger.printInfo(
                            "[WakeWord] Aktywowano nagrywanie (oczekiwanie na komendę/decyzję)..."
                        )
                        self._emit(
                            "recording_started",
                            {"max_duration": cfg.max_record_seconds},
                        )
                        continue

                    is_tts_speaking = bool(
                        self._is_speaking_fn is not None and self._is_speaking_fn()
                    )
                    active_threshold = (
                        min(0.95, cfg.threshold + cfg.tts_barge_in_margin)
                        if is_tts_speaking
                        else cfg.threshold
                    )

                    if is_tts_speaking:
                        if not tts_diag_active:
                            tts_diag_active = True
                            tts_diag_started = now
                            tts_diag_frames = 0
                            tts_diag_max_score = 0.0
                            tts_diag_max_rms = 0.0
                    elif tts_diag_active:
                        if tts_diag_frames > 0:
                            Logger.printInfo(
                                f"[WakeWord] Koniec TTS: frames={tts_diag_frames}, max_score={tts_diag_max_score:.2f} (próg={active_threshold:.2f}), max_rms={tts_diag_max_rms:.3f}"
                            )
                        reset_tts_diag()

                    if frame is None:
                        if is_tts_speaking and tts_diag_active and (now - tts_diag_started) >= 4.0:
                            Logger.printInfo(
                                f"[WakeWord] Podczas TTS: frames={tts_diag_frames}, max_score={tts_diag_max_score:.2f} (próg={active_threshold:.2f}), max_rms={tts_diag_max_rms:.3f}"
                            )
                            tts_diag_started = now
                            tts_diag_frames = 0
                            tts_diag_max_score = 0.0
                            tts_diag_max_rms = 0.0
                        continue

                    if cfg.pause_during_tts and is_tts_speaking:
                        tts_quiet_until = now + cfg.tts_grace_seconds
                        pre_roll.clear()
                        if not tts_reset_done:
                            reset_model()
                            tts_reset_done = True
                        continue

                    tts_reset_done = False
                    if now < tts_quiet_until:
                        continue

                    samples = np.asarray(frame, dtype=np.float32).reshape(-1)
                    if samples.size == 0:
                        continue
                    pre_roll.append(samples)
                    frame_rms = float(np.sqrt(np.mean(samples * samples)))

                    pcm_int16 = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
                    try:
                        scores = model.predict(pcm_int16) or {}
                    except Exception as exc:
                        self._set_state("idle", f"Błąd detekcji wake word: {exc}")
                        self._emit("error", {"message": self._last_error})
                        break

                    best_name = cfg.model
                    best_score = 0.0
                    for name, raw_score in scores.items():
                        val = float(raw_score)
                        if val > best_score:
                            best_score = val
                            best_name = str(name)

                    if is_tts_speaking and tts_diag_active:
                        tts_diag_frames += 1
                        if best_score > tts_diag_max_score:
                            tts_diag_max_score = best_score
                        if frame_rms > tts_diag_max_rms:
                            tts_diag_max_rms = frame_rms
                        if (now - tts_diag_started) >= 4.0:
                            Logger.printInfo(
                                f"[WakeWord] Podczas TTS: frames={tts_diag_frames}, max_score={tts_diag_max_score:.2f} (próg={active_threshold:.2f}), max_rms={tts_diag_max_rms:.3f}"
                            )
                            tts_diag_started = now
                            tts_diag_frames = 0
                            tts_diag_max_score = 0.0
                            tts_diag_max_rms = 0.0

                    if best_score >= active_threshold and now >= cooldown_until:
                        near_miss_peak = 0.0
                        reset_tts_diag()
                        # When speaker verification is active, wake detection
                        # alone must not interrupt TTS before authenticating.
                        if self._on_wake_word is not None and self._voice_control.authorizer is None:
                            try:
                                self._on_wake_word()
                            except Exception:
                                pass
                        if is_tts_speaking:
                            self._drain_queue(self._frame_queue)
                        reset_model()
                        cooldown_until = now + cfg.cooldown_seconds
                        wake_preroll = list(pre_roll)
                        pre_roll.clear()
                        recorded = []
                        speech_started = False
                        rec_start = now
                        last_speech = now
                        active_no_speech_timeout = cfg.no_speech_timeout
                        rec_active = True
                        self._set_state("recording")
                        Logger.printInfo(
                            f"[WakeWord] Wybudzono ({best_name}, score={best_score:.2f}) — nagrywam komendę..."
                        )
                        self._emit(
                            "wake_word_detected",
                            {"model": best_name, "score": round(best_score, 4)},
                        )
                        self._emit(
                            "recording_started",
                            {"max_duration": cfg.max_record_seconds},
                        )
                    elif now >= cooldown_until:
                        if 0.15 <= best_score < active_threshold:
                            if near_miss_peak == 0.0:
                                near_miss_started = now
                            if best_score > near_miss_peak:
                                near_miss_peak = best_score
                                near_miss_name = best_name
                                near_miss_rms = frame_rms
                        elif near_miss_peak > 0.0 and (
                            best_score < 0.08 or (now - near_miss_started) >= 1.2
                        ):
                            Logger.printInfo(
                                f"[WakeWord] Zbliżone wybudzenie ({near_miss_name}, score={near_miss_peak:.2f} < próg {active_threshold:.2f}, rms={near_miss_rms:.3f}) — obniż próg w Ustawieniach jeśli mówiłeś 'Hey Jarvis'."
                            )
                            near_miss_peak = 0.0
                    continue

                # Stan: recording
                if frame is not None:
                    samples = np.asarray(frame, dtype=np.float32).reshape(-1)
                    if samples.size > 0:
                        recorded.append(samples)
                        rms = float(np.sqrt(np.mean(samples * samples)))
                        if rms >= cfg.speech_rms_threshold:
                            speech_started = True
                            last_speech = now

                elapsed = now - rec_start
                if not speech_started and elapsed >= active_no_speech_timeout:
                    rec_active = False
                    recorded.clear()
                    wake_preroll.clear()
                    self._set_state("listening")
                    Logger.printInfo("[WakeWord] Brak mowy po wybudzeniu — wracam do nasłuchiwania.")
                    self._emit("no_speech", {"message": "Nie usłyszano komendy."})
                    self._emit("status", self.status())
                    continue

                silence_elapsed = now - last_speech
                if (speech_started and silence_elapsed >= cfg.silence_timeout) or (
                    elapsed >= cfg.max_record_seconds
                ):
                    rec_active = False
                    self._set_state("transcribing")
                    Logger.printInfo(f"[WakeWord] Zakończono nagrywanie ({elapsed:.1f}s) -> transkrypcja...")
                    self._emit("transcribing", {"duration": round(elapsed, 2)})
                    self._process_recording(np, recorded, wake_preroll)
                    recorded.clear()
                    wake_preroll.clear()
                    if self._stop_event.is_set():
                        break
                    reset_model()
                    self._drain_queue(self._frame_queue)
                    cooldown_until = time.monotonic() + cfg.cooldown_seconds
                    self._set_state("listening")
                    self._emit("status", self.status())
        finally:
            with self._lifecycle_lock:
                self._close_stream()
                if self._worker is threading.current_thread():
                    self._worker = None
            self._set_state("idle")
            if self._stop_event.is_set():
                self._emit("status", self.status())

    def _process_recording(self, np: Any, recorded: list[Any], wake_preroll: list[Any]) -> None:
        if not recorded:
            self._emit("no_speech", {"message": "Nagranie jest puste."})
            return

        command_audio = np.concatenate(recorded, axis=0).astype(np.float32).reshape(-1)
        if wake_preroll:
            auth_audio = np.concatenate(wake_preroll + recorded, axis=0).astype(np.float32).reshape(-1)
        else:
            auth_audio = command_audio

        try:
            text = str(self._stt.transcribe_audio(command_audio)).strip()
        except (SilenceDetectedError, EmptyRecordingError):
            Logger.printInfo("[WakeWord] Nie rozpoznano mowy w nagraniu (cisza lub pusta transkrypcja).")
            self._emit("no_speech", {"message": "Nie rozpoznano mowy w nagraniu."})
            return
        except Exception as exc:
            Logger.printError(f"[WakeWord] Błąd transkrypcji: {exc}")
            self._emit("error", {"message": f"Błąd STT: {exc}"})
            return

        if not text:
            Logger.printInfo("[WakeWord] Nie rozpoznano mowy w nagraniu (cisza lub pusta transkrypcja).")
            self._emit("no_speech", {"message": "Nie rozpoznano mowy w nagraniu."})
            return

        Logger.printInfo(f"[WakeWord] Rozpoznano: {text!r}")
        vc_enabled = (
            bool(self._voice_control_enabled_fn())
            if self._voice_control_enabled_fn is not None
            else True
        )
        cmd = self._voice_control.handle(
            text,
            audio=command_audio,
            sample_rate=self.config.sample_rate,
            auth_audio=auth_audio,
            enabled=vc_enabled,
        )

        if cmd.matched and not cmd.authorized:
            Logger.printWarning(f"[WakeWord] Odrzucono komendę (auth): {cmd.message}")
            self._emit(
                "auth_rejected",
                {"text": text, "command": cmd.to_dict()},
            )
            return

        if self._voice_control.authorizer is not None and self._on_wake_word is not None:
            try:
                self._on_wake_word()
            except Exception:
                pass

        if cmd.matched:
            if self._on_server_command is not None:
                try:
                    cmd = self._on_server_command(cmd)
                except Exception as exc:
                    self._emit("error", {"message": f"Błąd wykonania komendy: {exc}"})
                    return
            Logger.printInfo(f"[WakeWord] Wykonano komendę: {cmd.action}")
            self._emit(
                "command_executed",
                {"text": text, "command": cmd.to_dict()},
            )
            if cmd.action == "stop_listening":
                self._stop_event.set()
            return

        self._emit("transcript_ready", {"text": text})
