"""Evaluate held-out WAV/FLAC trials. No microphone or external requests.

python -m core.VoiceAuthEvaluate manifest.json --model-dir data/voice_auth --output reports/voice_auth_evaluation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

from core.VoiceAuth import DEFAULT_THRESHOLD, MODEL_NAME, SherpaSpeakerEncoder, VoiceAuth, VoiceAuthError, _read_audio


def evaluate(manifest_path: Path, model_dir: Path, threshold=DEFAULT_THRESHOLD):
    import numpy as np
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    enrollment=manifest['enrollment']
    trials=manifest['trials']
    if not isinstance(enrollment,list) or not 3 <= len(enrollment) <= 10 or not isinstance(trials,list) or not trials:
        raise VoiceAuthError('Manifest wymaga 3–10 próbek rejestracji i osobnych prób testowych.')
    base=manifest_path.resolve().parent
    paths=[(base/name).resolve() for name in enrollment]
    enrollment_hashes={hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if len(enrollment_hashes)!=len(paths):
        raise VoiceAuthError('Próbki rejestracji muszą być osobnymi nagraniami.')
    for trial in trials:
        if type(trial.get('expected')) is not bool:
            raise VoiceAuthError('Każda próba wymaga expected: true lub false.')
        if hashlib.sha256((base/trial['file']).read_bytes()).hexdigest() in enrollment_hashes:
            raise VoiceAuthError('Nagranie rejestracyjne nie może być równocześnie testowym.')
    if {trial['expected'] for trial in trials}!={True,False}:
        raise VoiceAuthError('Test wymaga nagrań właściciela oraz innych mówców.')
    started=time.perf_counter()
    encoder=SherpaSpeakerEncoder(model_dir/MODEL_NAME)
    cold_ms=(time.perf_counter()-started)*1000
    rows=[]
    with tempfile.TemporaryDirectory(prefix='voice-auth-eval-') as temporary:
        auth=VoiceAuth(Path(temporary),threshold=threshold,encoder=encoder)
        enrollment_result=auth.enroll([_read_audio(path) for path in paths])
        for index,trial in enumerate(trials):
            audio,rate=_read_audio(base/trial['file'])
            if 'max_seconds' in trial:
                seconds=float(trial['max_seconds'])
                if not np.isfinite(seconds) or seconds<=0:
                    raise VoiceAuthError('Nieprawidłowa długość próby.')
                audio=audio[:int(seconds*rate)]
            result=auth.verify(audio,rate)
            rows.append({'case': index+1,'expected':trial['expected'],'authorized':result.authorized,
                         'score':result.score,'reason':result.reason,'audio_seconds':len(audio)/rate,
                         'verification_ms':auth.last_inference_ms})
    genuine=[r for r in rows if r['expected']]
    impostors=[r for r in rows if not r['expected']]
    false_accepts=sum(r['authorized'] for r in impostors)
    false_rejects=sum(not r['authorized'] for r in genuine)
    return {'verification':'real_local_speaker_model_on_held_out_recordings',
            'model_sha256':encoder.model_id,'threshold':threshold,'cold_load_ms':cold_ms,
            'enrollment_samples':len(paths),'enrollment_min_consistency':enrollment_result['min_consistency'],
            'genuine_trials':len(genuine),'impostor_trials':len(impostors),
            'false_accepts':false_accepts,'false_rejects':false_rejects,
            'far':false_accepts/len(impostors),'frr':false_rejects/len(genuine),
            'quality_rejections':sum(r['score'] is None for r in rows),
            'verification_p50_ms':float(np.percentile([r['verification_ms'] for r in rows],50)),
            'verification_p95_ms':float(np.percentile([r['verification_ms'] for r in rows],95)),
            'trials':rows,
            'limitations':['Mały test nie dowodzi ogólnej skuteczności.',
                           'Brak detekcji odtwarzania nagrań i deepfake.',
                           'Próg należy sprawdzić na osobnych nagraniach docelowego użytkownika.']}


def main(argv=None):
    parser=argparse.ArgumentParser(description='Rzeczywista ocena lokalnej weryfikacji mówcy.')
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--model-dir',type=Path,default=Path('data/voice_auth'))
    parser.add_argument('--threshold',type=float,default=DEFAULT_THRESHOLD)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    report=evaluate(args.manifest,args.model_dir,args.threshold)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f"FAR: {report['far']:.1%}, FRR: {report['frr']:.1%}; p50: {report['verification_p50_ms']:.1f} ms; p95: {report['verification_p95_ms']:.1f} ms")
    print(f'Raport: {args.output}')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
