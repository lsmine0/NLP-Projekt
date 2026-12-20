"""Local, opt-in speaker verification. No microphone/network work on import.

This is speaker similarity, not replay/deepfake detection. Enrollment is a local
operator action; the agent is never allowed to enroll or replace the owner.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

from core.VoiceControl import VoiceAuthResult, VoiceControl

MODEL_NAME = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/" + MODEL_NAME
MODEL_SHA256 = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"
DEFAULT_THRESHOLD = 0.65


class VoiceAuthError(ValueError):
    """Invalid recording, model or owner profile."""


def _numpy():
    import numpy as np
    return np


def prepare_audio(audio: Any, sample_rate: int, *, min_speech: float = .7):
    """Validate PCM and trim quiet edges. Energy gate is NOT a liveness detector."""
    np = _numpy()
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 96000:
        raise VoiceAuthError("Nieprawidłowa częstotliwość nagrania (8000–96000 Hz).")
    samples = np.asarray(audio)
    if samples.dtype.kind not in 'if':
        raise VoiceAuthError("Nieprawidłowy format próbek audio.")
    if samples.dtype.kind == 'i':
        limits = np.iinfo(samples.dtype)
        samples = samples.astype(np.float32) / max(abs(limits.min), limits.max)
    else:
        samples = samples.astype(np.float32)
    if samples.ndim == 2 and samples.shape[1] in (1, 2):
        samples = samples.mean(axis=1)
    elif samples.ndim != 1:
        raise VoiceAuthError("Nagranie musi być mono lub stereo.")
    if len(samples) > sample_rate * 30:
        raise VoiceAuthError("Nagranie jest za długie (maksymalnie 30 sekund).")
    if len(samples) < sample_rate or not np.isfinite(samples).all():
        raise VoiceAuthError("Nagranie jest puste, uszkodzone lub za krótkie; powiedz pełną frazę (min. 1 s).")
    if np.max(np.abs(samples)) > 1.05 or np.mean(np.abs(samples) >= .999) > .05:
        raise VoiceAuthError("Nagranie jest przesterowane.")
    if sample_rate != 16000:
        from scipy.signal import resample_poly
        divisor = math.gcd(sample_rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, sample_rate // divisor).astype(np.float32)
    frame_size = 320
    frames = samples[:len(samples) // frame_size * frame_size].reshape(-1, frame_size)
    energy = np.sqrt(np.mean(frames ** 2, axis=1))
    gate = max(.005, min(.02, float(energy.max()) * .1))
    active = np.flatnonzero(energy >= gate)
    if len(active) * .02 < min_speech:
        raise VoiceAuthError("Za mało wyraźnej mowy; nagraj dłuższą frazę w cichym miejscu.")
    start = max(0, int(active[0]) - 5) * frame_size
    end = min(len(samples), (int(active[-1]) + 6) * frame_size)
    return np.ascontiguousarray(samples[start:end])


def _unit(vector):
    np = _numpy()
    value = np.asarray(vector, dtype=np.float32)
    if value.ndim != 1 or not 16 <= len(value) <= 4096 or not np.isfinite(value).all():
        raise VoiceAuthError("Nieprawidłowy wektor głosu.")
    norm = float(np.linalg.norm(value))
    if norm < 1e-8:
        raise VoiceAuthError("Pusty wektor głosu.")
    return value / norm


class SherpaSpeakerEncoder:
    """One cached CPU extractor; no Torch, no cloud, no implicit download."""

    def __init__(self, model_path: Path):
        if not model_path.is_file():
            raise VoiceAuthError("Brak modelu głosu. Uruchom: python -m core.VoiceAuth download-model")
        self.model_id = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if self.model_id != MODEL_SHA256:
            raise VoiceAuthError("Suma kontrolna modelu głosu nie pasuje. Pobierz model ponownie.")
        import sherpa_onnx
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path), num_threads=2, provider="cpu", debug=False,
        )
        if not config.validate():
            raise VoiceAuthError("Nieprawidłowy model ONNX.")
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def embed(self, samples):
        stream = self.extractor.create_stream()
        stream.accept_waveform(sample_rate=16000, waveform=samples)
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            raise VoiceAuthError("Model wymaga dłuższej próbki mowy.")
        return _unit(self.extractor.compute(stream))


class VoiceAuth:
    """Verifies each utterance against one explicitly enrolled owner."""

    require_auth_for_all = True

    def __init__(self, directory: Path, *, threshold: float = DEFAULT_THRESHOLD, encoder=None):
        if isinstance(threshold, bool) or not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise VoiceAuthError("Próg głosu musi być skończoną liczbą z zakresu (0, 1].")
        self.directory = Path(directory)
        self.profile_path = self.directory / "owner.json"
        self.model_path = self.directory / MODEL_NAME
        self.threshold = float(threshold)
        self._encoder = encoder
        self._lock = threading.RLock()
        self.last_inference_ms: float | None = None

    def status(self):
        return {"enabled": True, "profile_exists": self.profile_path.is_file(),
                "model_exists": self.model_path.is_file(), "threshold": self.threshold}

    def _get_encoder(self):
        if self._encoder is None:
            self._encoder = SherpaSpeakerEncoder(self.model_path)
        return self._encoder

    def _load_profile(self):
        if not self.profile_path.is_file():
            raise VoiceAuthError("Brak profilu właściciela. Najpierw zarejestruj głos lokalnie.")
        if self.profile_path.stat().st_size > 65536:
            raise VoiceAuthError("Uszkodzony profil głosu.")
        try:
            profile = json.loads(self.profile_path.read_text(encoding="utf-8"))
            if (profile.get("version") != 1 or profile.get("speaker_id") != "owner"
                    or not isinstance(profile.get("sample_count"), int) or profile["sample_count"] < 3):
                raise VoiceAuthError("Uszkodzony profil głosu.")
            vector = _unit(profile["embedding"])
            if profile.get("model_sha256") != self._get_encoder().model_id:
                raise VoiceAuthError("Profil został utworzony innym modelem; zarejestruj głos ponownie.")
            return vector
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise VoiceAuthError("Uszkodzony profil głosu.") from exc

    def enroll(self, recordings, *, replace: bool = False):
        """Three or more separate, >=1.5 s speech recordings (longer recommended); no raw audio saved."""
        np = _numpy()
        if not 3 <= len(recordings) <= 10:
            raise VoiceAuthError("Rejestracja wymaga 3–10 osobnych próbek głosu.")
        with self._lock:
            if self.profile_path.exists() and not replace:
                raise VoiceAuthError("Profil już istnieje. Zastąpienie wymaga lokalnej opcji --replace.")
            encoder = self._get_encoder()
            vectors = [_unit(encoder.embed(prepare_audio(audio, rate, min_speech=1.5))) for audio, rate in recordings]
            center = _unit(np.mean(vectors, axis=0))
            similarities = [float(np.dot(vector, center)) for vector in vectors]
            if min(similarities) < self.threshold:
                raise VoiceAuthError("Próbki rejestracji są niespójne; nagraj ponownie ten sam głos.")
            profile = {"version": 1, "speaker_id": "owner", "model_sha256": encoder.model_id,
                       "sample_count": len(vectors), "embedding": center.tolist()}
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.directory.chmod(0o700)
            descriptor, temporary = tempfile.mkstemp(prefix=".owner-", dir=self.directory)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    json.dump(profile, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.profile_path)
            finally:
                Path(temporary).unlink(missing_ok=True)
            return {"enrolled": True, "samples": len(vectors), "min_consistency": min(similarities)}

    def verify(self, audio: Any, sample_rate: int = 16000) -> VoiceAuthResult:
        started = time.perf_counter()
        with self._lock:
            try:
                profile = self._load_profile()
                samples = prepare_audio(audio, sample_rate)
                candidate = _unit(self._get_encoder().embed(samples))
                if candidate.shape != profile.shape:
                    raise VoiceAuthError("Wymiar profilu nie pasuje do modelu.")
                score = max(-1., min(1., float(_numpy().dot(profile, candidate))))
                accepted = score >= self.threshold
                return VoiceAuthResult(accepted, score, "owner" if accepted else None,
                                       "" if accepted else "Odrzucono komendę: głos nie pasuje do profilu.")
            except VoiceAuthError as exc:
                return VoiceAuthResult(False, reason=str(exc))
            except Exception:
                return VoiceAuthResult(False, reason="Weryfikacja głosu jest niedostępna; komenda została zablokowana.")
            finally:
                self.last_inference_ms = (time.perf_counter() - started) * 1000


class UnavailableVoiceAuth:
    require_auth_for_all = True

    def status(self):
        return {"enabled": True, "configuration_error": True}

    def verify(self, audio, sample_rate=16000):
        return VoiceAuthResult(False, reason="Nieprawidłowa konfiguracja autoryzacji głosowej; komenda zablokowana.")


def build_voice_control(data_dir: Path, *, environ=None) -> VoiceControl:
    """Explicit host opt-in, independent from GUI command matching settings."""
    env = os.environ if environ is None else environ
    enabled = str(env.get("NLP_VOICE_AUTH", "0")).strip().lower()
    if enabled in ("", "0", "false", "off"):
        return VoiceControl()
    try:
        if enabled not in ("1", "true", "on"):
            raise VoiceAuthError("Nieprawidłowa flaga NLP_VOICE_AUTH.")
        authorizer = VoiceAuth(Path(data_dir) / "voice_auth",
                               threshold=float(env.get("NLP_VOICE_AUTH_THRESHOLD", DEFAULT_THRESHOLD)))
    except (ValueError, TypeError):
        authorizer = UnavailableVoiceAuth()
    return VoiceControl(authorizer=authorizer)


def download_model(directory: Path):
    """Explicit download only, pinned digest, atomic install; never on import."""
    import urllib.request
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = directory / MODEL_NAME
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == MODEL_SHA256:
        return target
    descriptor, temporary = tempfile.mkstemp(prefix=".model-", dir=directory)
    try:
        digest = hashlib.sha256()
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "NLP-Projekt-VoiceAuth"})
        with os.fdopen(descriptor, "wb") as stream, urllib.request.urlopen(request, timeout=60) as response:
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > 40 * 1024 * 1024:
                    raise VoiceAuthError("Przekroczono rozmiar modelu.")
                digest.update(chunk)
                stream.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise VoiceAuthError("Pobrany model ma nieprawidłową sumę kontrolną.")
        os.replace(temporary, target)
        return target
    finally:
        Path(temporary).unlink(missing_ok=True)


def _read_audio(path):
    import soundfile as sf
    audio, sample_rate = sf.read(path, dtype="float32")
    return audio, sample_rate


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Lokalna rejestracja i weryfikacja głosu (#106).")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("CHAT_DATA_DIR") or Path(__file__).resolve().parents[1] / "data"))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download-model")
    enroll = commands.add_parser("enroll", help="Próbki WAV/FLAC lub nagranie trzech próbek z mikrofonu.")
    enroll.add_argument("files", nargs="*", type=Path)
    enroll.add_argument("--replace", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument("file", type=Path)
    test_mic = commands.add_parser("test-mic", help="Test: 3 nowe nagrania właściciela i 3 innej osoby; zapis samych wyników.")
    test_mic.add_argument("--output", type=Path, default=Path("reports/voice_auth_microphone.json"))
    commands.add_parser("status")
    commands.add_parser("delete-profile")
    args = parser.parse_args(argv)
    directory = args.data_dir.expanduser().resolve() / "voice_auth"
    try:
        auth = VoiceAuth(directory, threshold=args.threshold)
        if args.command == "download-model":
            print("Pobieranie modelu mówcy (~30 MB)…")
            print(download_model(directory))
        elif args.command == "status":
            print(json.dumps({"profile_exists": auth.profile_path.is_file(), "model_exists": auth.model_path.is_file(), "threshold": auth.threshold}, ensure_ascii=False))
        elif args.command == "delete-profile":
            auth.profile_path.unlink(missing_ok=True)
            print("Profil głosu usunięty. Włączona autoryzacja będzie blokować komendy do ponownej rejestracji.")
        elif args.command == "test-mic":
            import sounddevice as sd
            # Fail before touching the microphone if setup is incomplete.
            with auth._lock:
                auth._load_profile()
            rows = []
            print("Test wymaga właściciela profilu i drugiej osoby. Nie zmieniaj głosu ani nie używaj próbek rejestracji.")
            print("Powiedz np. «Hej Jarvis, otwórz nowy czat i poczekaj na moje polecenie». Audio nie będzie zapisywane.")
            for expected, label in ((True, "Właściciel"), (False, "Inna osoba")):
                for index in range(3):
                    input(f"{label}, próba {index + 1}/3 — Enter rozpocznie nagranie 4 sekund: ")
                    audio = sd.rec(4 * 16000, samplerate=16000, channels=1, dtype="float32")
                    sd.wait()
                    result = auth.verify(audio, 16000)
                    rows.append({"expected": expected, "authorized": result.authorized,
                                 "score": result.score, "reason": result.reason,
                                 "verification_ms": auth.last_inference_ms})
                    print(f"{'ZAAKCEPTOWANO' if result.authorized else 'ODRZUCONO'}; wynik: {result.score}; {result.reason}")
            report = {"verification": "real_microphone_user_labeled_trials", "threshold": auth.threshold,
                      "genuine_trials": 3, "impostor_trials": 3,
                      "far": sum(row["authorized"] for row in rows if not row["expected"]) / 3,
                      "frr": sum(not row["authorized"] for row in rows if row["expected"]) / 3,
                      "trials": rows,
                      "limitations": ["Mała próba; brak detekcji odtwarzania i deepfake."]}
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Raport: {args.output}; FAR={report['far']:.1%}, FRR={report['frr']:.1%}")
        elif args.command == "enroll":
            if auth.profile_path.exists() and not args.replace:
                raise VoiceAuthError("Profil już istnieje; użyj --replace tylko jeśli chcesz go zastąpić.")
            auth._get_encoder()  # Check setup before asking for microphone recordings.
            if args.files:
                recordings = [_read_audio(path) for path in args.files]
            else:
                import sounddevice as sd
                recordings = []
                print("Nagramy 3 próbki po 6 sekund. Mów różne pełne zdania przez cały czas nagrania.")
                print("Dźwięk pozostaje w pamięci; zapisany zostanie tylko profil głosu.")
                for index in range(3):
                    input(f"Próbka {index + 1}/3 — naciśnij Enter, gdy będziesz gotowa/gotowy: ")
                    print("Mów teraz…")
                    audio = sd.rec(6 * 16000, samplerate=16000, channels=1, dtype="float32")
                    sd.wait()
                    recordings.append((audio, 16000))
            print(json.dumps(auth.enroll(recordings, replace=args.replace), ensure_ascii=False))
        else:
            result = auth.verify(*_read_audio(args.file))
            print(json.dumps({"authorized": result.authorized, "score": result.score, "reason": result.reason,
                              "verification_ms": auth.last_inference_ms}, ensure_ascii=False))
            return 0 if result.authorized else 1
    except KeyboardInterrupt:
        print("Przerwano nagrywanie lub konfigurację.")
        return 130
    except Exception as exc:
        print(f"Błąd: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
