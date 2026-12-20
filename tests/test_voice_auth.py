"""Deterministic logic/integration tests. Fake embeddings are NOT biometric evidence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.VoiceAuth import VoiceAuth, VoiceAuthError, build_voice_control, prepare_audio
from core.VoiceControl import VoiceControl


class FakeEncoder:
    model_id = "test-only-encoder"

    def embed(self, samples):
        embedding = np.zeros(32, dtype=np.float32)
        embedding[0 if samples.mean() > 0 else 1] = 1
        return embedding


def waveform(seconds=4, sign=1, rate=16000):
    return np.full(int(seconds * rate), .1 * sign, dtype=np.float32)


@pytest.fixture
def owner(tmp_path):
    auth = VoiceAuth(tmp_path / "voice_auth", encoder=FakeEncoder())
    auth.enroll([(waveform(), 16000) for _ in range(3)])
    return auth


def test_enroll_verify_reject_and_private_profile(owner):
    assert owner.verify(waveform()).authorized
    rejected = owner.verify(waveform(sign=-1))
    assert not rejected.authorized and rejected.score == 0
    assert rejected.speaker_id is None
    assert owner.profile_path.stat().st_mode & 0o777 == 0o600
    assert owner.directory.stat().st_mode & 0o777 == 0o700
    assert [p.name for p in owner.directory.iterdir()] == ["owner.json"]
    with pytest.raises(VoiceAuthError, match="Profil już istnieje"):
        owner.enroll([(waveform(), 16000)] * 3)


@pytest.mark.parametrize("audio", [None, [], np.zeros(32000), waveform(.3), np.array([np.nan]*16000), np.array([np.inf]*16000), np.full(32000,2.), waveform(31), np.zeros((32000,4))])
def test_bad_audio_fails_closed(owner, audio):
    assert not owner.verify(audio).authorized


@pytest.mark.parametrize("rate", [True, 0, 1000, 16000.5, 192000])
def test_invalid_rate_fails_closed(owner, rate):
    assert not owner.verify(waveform(), rate).authorized


def test_resampling_and_pcm_stereo(owner):
    assert owner.verify(waveform(rate=48000), 48000).authorized
    stereo = np.full((64000,2), 3200, dtype=np.int16)
    assert owner.verify(stereo,16000).authorized
    assert owner.verify(stereo[:,0],16000).authorized


@pytest.mark.parametrize("threshold", [0,-1,1.1,float('nan'),float('inf'),True])
def test_invalid_threshold(tmp_path, threshold):
    with pytest.raises(VoiceAuthError):
        VoiceAuth(tmp_path,threshold=threshold)


def test_missing_corrupt_deleted_or_different_model_profile(owner):
    original=owner.profile_path.read_text()
    owner.profile_path.unlink()
    assert not owner.verify(waveform()).authorized
    owner.profile_path.write_text('broken')
    assert not owner.verify(waveform()).authorized
    profile=json.loads(original)
    profile['model_sha256']='other'
    owner.profile_path.write_text(json.dumps(profile))
    assert not owner.verify(waveform()).authorized
    profile['model_sha256']=FakeEncoder.model_id
    profile['embedding']=[float('nan')]*32
    owner.profile_path.write_text(json.dumps(profile))
    assert not owner.verify(waveform()).authorized


def test_insufficient_inconsistent_and_replace_enrollment(tmp_path, owner):
    auth=VoiceAuth(tmp_path/'new',encoder=FakeEncoder())
    with pytest.raises(VoiceAuthError):
        auth.enroll([(waveform(),16000)]*2)
    with pytest.raises(VoiceAuthError):
        auth.enroll([(waveform(),16000),(waveform(sign=-1),16000),(waveform(sign=-1),16000)])
    assert not auth.profile_path.exists()
    owner.enroll([(waveform(sign=-1),16000)]*3,replace=True)
    assert owner.verify(waveform(sign=-1)).authorized
    assert not owner.verify(waveform()).authorized


def test_backend_failure_blocks(owner):
    owner._encoder.embed=lambda _: (_ for _ in ()).throw(RuntimeError('private-debug'))
    result=owner.verify(waveform())
    assert not result.authorized and 'private-debug' not in result.reason


@pytest.mark.parametrize("enabled", [True,False])
@pytest.mark.parametrize("text", ["Stop", "Napisz wiadomość i wyślij", "Zezwól w sesji"])
def test_authorization_applies_to_all_voice_with_matching_disabled(owner,enabled,text):
    vc=VoiceControl(authorizer=owner)
    rejected=vc.handle(text,audio=waveform(sign=-1),enabled=enabled)
    assert rejected.matched and not rejected.authorized and rejected.action=='unauthorized'
    assert vc.handle(text,audio=waveform(),enabled=enabled).authorized
    assert not vc.handle(text,enabled=enabled).authorized


def test_generic_authorizer_exception_fails_closed():
    class Broken:
        def verify(self,*args):
            raise RuntimeError('private')
    assert not VoiceControl(authorizer=Broken()).handle('Stop',audio=waveform()).authorized


def test_opt_in_and_no_implicit_model_download(tmp_path):
    assert build_voice_control(tmp_path,environ={}).authorizer is None
    vc=build_voice_control(tmp_path,environ={'NLP_VOICE_AUTH':'1'})
    assert not vc.handle('Polecenie',audio=waveform()).authorized
    assert not tmp_path.joinpath('voice_auth').exists()
    for value in ('mistake','true'):
        vc=build_voice_control(tmp_path,environ={'NLP_VOICE_AUTH':value,'NLP_VOICE_AUTH_THRESHOLD':'nan'})
        assert not vc.handle('Stop',audio=waveform()).authorized


def test_gui_real_authorizer_blocks_commands_prompts_and_text_bypass(tmp_path,owner):
    from test_voice_control import _make_webgui_app
    client,runtime,tts,settings=_make_webgui_app(tmp_path,transcripts=['Stop.','Jaka jest pogoda?','Stop.'],authorizer=owner)
    runtime.stt.audio=waveform(sign=-1)
    with client:
        status=client.get('/api/voice/commands').json()['voice_auth']
        assert status['enabled'] and status['profile_exists']
        assert 'embedding' not in status
        first=client.post('/api/stt/stop').json()
        assert first['command']['authorized'] is False
        assert tts.stop_calls==0
        settings.update({'voice_control_enabled':False})
        prompt=client.post('/api/stt/stop').json()
        assert prompt['command']['action']=='unauthorized'
        bypass=client.post('/api/voice/command',json={'text':'Stop'}).json()
        assert bypass['command']['authorized'] is False
        settings.update({'voice_control_enabled':True})
        runtime.stt.audio=waveform()
        result=client.post('/api/stt/stop').json()
        assert result['command']['authorized'] is True
        assert tts.stop_calls==1


def test_cli_rejected_voice_prompt_never_reaches_llm(tmp_path,owner,monkeypatch):
    from test_voice_control import _make_cli_runtime
    from core.Cli import run_cli
    runtime,agent,_tts=_make_cli_runtime(tmp_path,transcripts=['Napisz maila'],authorizer=owner)
    runtime.stt.audio=waveform(sign=-1)
    runtime.settings_store.update({'voice_control_enabled':False})
    inputs=iter(['/voice','','exit'])
    monkeypatch.setattr('builtins.input',lambda _='':next(inputs))
    assert run_cli(runtime)==0
    assert agent.stream_calls==[]


@pytest.mark.parametrize('accepted',[True,False])
def test_wake_word_gates_transcript_commands_and_tts(tmp_path,owner,accepted):
    from handlers.WakeWord import WakeWordListener
    from test_wake_word import FakeSTTBuffer
    events=[]
    effects=[]
    listener=WakeWordListener(stt=FakeSTTBuffer('Napisz wiadomość'),voice_control=VoiceControl(authorizer=owner),on_event=events.append,on_wake_word=lambda:effects.append('tts_stop'))
    listener._process_recording(np,[waveform(sign=1 if accepted else -1)],[])
    assert bool(effects) is accepted
    assert any(e.type=='transcript_ready' for e in events) is accepted
    assert any(e.type=='auth_rejected' for e in events) is not accepted


def test_model_checksum_is_verified_before_loading(tmp_path):
    from core.VoiceAuth import SherpaSpeakerEncoder
    path=tmp_path/'wrong.onnx'
    path.write_bytes(b'wrong-model')
    with pytest.raises(VoiceAuthError,match='Suma kontrolna'):
        SherpaSpeakerEncoder(path)


def test_profile_is_blocked_by_actual_file_tools(tmp_path,owner):
    from core.ChatStore import SettingsStore
    from core.RuntimeConfig import RuntimeConfig
    from core.main import _protected_tool_paths
    from tools.ToolBuilder import build_tools
    config=RuntimeConfig(data_dir=tmp_path,workspace=tmp_path)
    protected=_protected_tool_paths(SettingsStore(tmp_path/'settings.json'),config)
    tools=build_tools(workspace_dir=tmp_path,protected_paths=protected,
                      risk_policies={'read':'allow','write':'allow'})
    for name,args in [('read_file',{'path':str(owner.profile_path)}),
                      ('write_file',{'path':str(owner.profile_path),'content':'{}'}),
                      ('delete_file',{'path':str(owner.profile_path)})]:
        prepared=tools.prepare_tool_call(name,args)
        assert prepared.denial['code']=='protected_path'
    assert owner.verify(waveform()).authorized


def test_evaluation_rejects_enrollment_as_test_data(tmp_path):
    from core.VoiceAuthEvaluate import evaluate
    for index in range(3):
        (tmp_path/f'{index}.wav').write_bytes(str(index).encode())
    manifest={'enrollment':['0.wav','1.wav','2.wav'],
              'trials':[{'file':'0.wav','expected':True},{'file':'1.wav','expected':False}]}
    path=tmp_path/'manifest.json'
    path.write_text(json.dumps(manifest))
    with pytest.raises(VoiceAuthError,match='rejestracyjne'):
        evaluate(path,tmp_path)


def test_microphone_wizard_reports_results_without_saving_audio(tmp_path,owner,monkeypatch):
    import importlib
    import sounddevice as sd
    module=importlib.import_module('core.VoiceAuth')
    monkeypatch.setattr(module,'VoiceAuth',lambda *args,**kwargs:owner)
    audio=iter([waveform()]*3+[waveform(sign=-1)]*3)
    monkeypatch.setattr(sd,'rec',lambda *args,**kwargs:next(audio))
    monkeypatch.setattr(sd,'wait',lambda:None)
    monkeypatch.setattr('builtins.input',lambda _='':'')
    output=tmp_path/'results.json'
    assert module.main(['test-mic','--output',str(output)])==0
    report=json.loads(output.read_text())
    assert report['far']==0 and report['frr']==0
    assert len(report['trials'])==6
    assert 'embedding' not in output.read_text()
    assert not list(tmp_path.rglob('*.wav'))


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("transcript", ["Hej darwis, nowa rosmowa.", "Hej Jarvis, otworzno wyczad.", "Hej, Jarwiz nowa rozmowa."])
def test_observed_transcript_executes_locally_only_for_owner(tmp_path, owner, monkeypatch, accepted, transcript):
    from test_voice_control import _make_cli_runtime
    from core.Cli import run_cli
    runtime, agent, _ = _make_cli_runtime(tmp_path, transcripts=[transcript], authorizer=owner)
    runtime.stt.audio = waveform(sign=1 if accepted else -1)
    inputs = iter(["/voice", "", "exit"])
    monkeypatch.setattr("builtins.input", lambda _="": next(inputs))
    assert run_cli(runtime) == 0
    assert agent.reset_calls == int(accepted)
    assert agent.stream_calls == []


@pytest.mark.parametrize("accepted", [True, False])
def test_gui_observed_jarwiz_transcript_requires_owner(tmp_path, owner, accepted):
    from test_voice_control import _make_webgui_app
    client, runtime, _tts, _settings = _make_webgui_app(
        tmp_path, transcripts=["Hej, Jarwiz nowa rozmowa."], authorizer=owner,
    )
    runtime.stt.audio = waveform(sign=1 if accepted else -1)
    with client:
        result = client.post("/api/stt/stop").json()
    command = result["command"]
    assert command["authorized"] is accepted
    assert command["action"] == ("new_chat" if accepted else "unauthorized")
    assert runtime.agent_factory({}).stream_calls == []
