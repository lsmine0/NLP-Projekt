"""Offline tests exercising the real ASGI lifespan and real AgentFlow with a fake provider."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.api import create_app
from core.main import build_api_runtime
from core.RuntimeConfig import RuntimeConfig
from handlers.ToolHandle import ToolHandle


class FakeProvider:
    def __init__(self, config, tools, models=('test-model',)):
        self.config = config
        self.ToolsHandle = tools
        self.base_url = config.endpoint
        self.model = config.model or None
        self.closed = 0
        self.available = True
        self.calls = 0
        self.chats = []
        self.model_calls = []
        self.models = models

    def GetModels(self):
        self.calls += 1
        if not self.available:
            raise RuntimeError('private-secret http://private-host')
        return [NS(id=name) for name in self.models]

    def SetModel(self, name):
        if name not in self.models:
            return False
        self.model = name
        return True

    def GetNumCtx(self):
        return 16384

    def GetVisionMap(self, names):
        return {name: True for name in names}

    def GetThinkingMap(self, names):
        return {name: True for name in names}

    def GetToolsMap(self, names):
        return {name: True for name in names}

    def InvalidateCapabilityCaches(self):
        self.calls += 1

    def EnsureContextBudget(self, messages, **kwargs):
        return None

    def ChatStream(self, messages, **kwargs):
        self.chats.append(messages)
        self.model_calls.append(self.model)
        yield NS(choices=[NS(delta=NS(content='Odpowiedź testowa', tool_calls=None,
                                    reasoning_content=None))])

    def close(self):
        self.closed += 1


def setup_app(tmp_path, models=('test-model',), **config_changes):
    model = config_changes.pop('model', 'test-model')
    config = RuntimeConfig(data_dir=tmp_path / 'data', workspace=tmp_path,
                           model=model, api_key='private-secret', **config_changes)
    made = []
    def make(config, tools):
        provider = FakeProvider(config, tools, models)
        made.append(provider)
        return provider
    def factory():
        return build_api_runtime(config, provider_factory=make, tool_factory=ToolHandle)
    return create_app(runtime_factory=factory), made


def test_lifespan_injection_stream_and_shutdown(tmp_path):
    app, providers = setup_app(tmp_path)
    assert providers == []  # no construction or network on import/factory creation
    with TestClient(app) as client:
        assert len(providers) == 1
        assert providers[0].calls == 0
        assert client.get('/health/live').json() == {'status': 'alive'}
        assert providers[0].calls == 0
        assert client.get('/health/ready').status_code == 200
        response = client.post('/api/chat', json={'message': 'Cześć'})
        assert response.status_code == 200
        events = [json.loads(line) for line in response.text.splitlines()]
        assert {'type': 'token', 'text': 'Odpowiedź testowa'} in events
        assert len(providers) == 2
        agent = next(iter(app.state.api.sessions.values()))
        assert agent.flow.ollama is providers[1]
        assert providers[1].chats
    assert all(p.closed == 1 for p in providers)
    assert not hasattr(app.state, 'api')


def test_liveness_does_not_depend_on_model_and_readiness_is_redacted(tmp_path):
    app, providers = setup_app(tmp_path)
    with TestClient(app) as client:
        providers[0].available = False
        assert client.get('/health/live').status_code == 200
        response = client.get('/health/ready')
        assert response.status_code == 503
        assert response.json()['components']['provider'] is False
        assert 'private-secret' not in response.text
        assert 'private-host' not in response.text
        assert client.get('/api/models').status_code == 502
        assert 'private-secret' not in client.get('/api/models').text
        providers[0].available = True
        assert client.get('/health/ready').status_code == 200


def test_missing_configured_model_is_not_ready(tmp_path):
    app, providers = setup_app(tmp_path)
    with TestClient(app) as client:
        providers[0].GetModels = lambda: [NS(id='different')]
        assert client.get('/health/ready').status_code == 503


def test_two_apps_do_not_share_sessions_or_storage(tmp_path):
    left, lp = setup_app(tmp_path / 'left')
    right, rp = setup_app(tmp_path / 'right')
    with TestClient(left) as one, TestClient(right) as two:
        one.post('/api/chat', json={'message': 'Pierwsza'})
        assert len(one.get('/api/chats').json()) == 1
        assert two.get('/api/chats').json() == []
        assert left.state.api.sessions is not right.state.api.sessions
        two.post('/api/chat', json={'message': 'Druga'})
        assert one.get('/api/chats').json()[0]['title'] == 'Pierwsza'
    assert all(p.closed == 1 for p in lp + rp)


def test_settings_apply_endpoint_key_and_model_and_stay_session_only(tmp_path):
    """Ustawienia zmieniają serwer/klucz/model i realnie przebudowują providera."""
    app, providers = setup_app(tmp_path, models=('model-a', 'model-b'), model='model-a')
    with TestClient(app) as client:
        settings = client.get('/api/settings').json()
        model_config = settings['model_configuration']
        assert model_config['endpoint_editable'] is True
        assert model_config['model_editable'] is True
        assert model_config['endpoint_reason'] == ''
        assert model_config['model_reason'] == ''
        model_list = client.get('/api/models').json()
        # current bierze się z initial config (settings.json nie istnieje jeszcze)
        assert model_list['current'] == 'model-a'
        assert model_list['model_configuration']['endpoint_editable'] is True

        # Klucz API: zapis sesji, nigdy w settings.json, trwale w providerze
        resp = client.put('/api/settings', json={'api_key': 'sk-session-123'})
        assert resp.status_code == 200
        runtime = app.state.api.runtime
        assert runtime.has_api_key()
        assert runtime.provider.config.api_key == 'sk-session-123'
        # Wyczyszczenie klucza sesji przywraca skonfigurowany klucz providera
        resp = client.put('/api/settings', json={'api_key': ''})
        assert resp.status_code == 200
        runtime = app.state.api.runtime
        assert runtime.provider.config.api_key == 'private-secret'

        # Endpoint: potwierdzenie formatu, zapis oraz przebudowa providera
        resp = client.put('/api/settings', json={'ollama_endpoint': 'http://other.example/v1'})
        assert resp.status_code == 200
        assert app.state.api.runtime.provider.base_url == 'http://other.example/v1'
        bad = client.put('/api/settings', json={'ollama_endpoint': 'http://user:secret@host'})
        assert bad.status_code == 400

        # Model: zapis nawet bez obecności na liście serwera
        resp = client.put('/api/settings', json={'ollama_model': 'not-on-server-model'})
        assert resp.status_code == 200
        assert resp.json()['ollama_model'] == 'not-on-server-model'
        settings_text = (tmp_path / 'data/settings.json').read_text()
        assert 'not-on-server-model' in settings_text
        assert 'sk-session-123' not in settings_text
        assert 'private-secret' not in settings_text
        assert client.get('/api/settings').json()['ollama_model'] == 'not-on-server-model'
        assert 'private-secret' not in client.get('/api/settings').text
        assert 'sk-session-123' not in client.get('/api/settings').text

        assert client.put('/api/settings', json={'theme': 'light'}).status_code == 200
        assert client.get('/api/settings').json()['audio_enabled'] is False
        assert client.post('/api/stt/start').status_code == 503
        assert client.post('/api/stt/stop').status_code == 503
        assert client.post('/api/tts/speak', json={'text': 'test'}).status_code == 503
        stopped = client.post('/api/tts/stop')
        assert stopped.status_code == 200
        assert stopped.json()['ok'] is True


def test_editable_model_change_is_used_by_new_chat_and_survives_reload(tmp_path):
    app, providers = setup_app(tmp_path, models=('model-a', 'model-b'), model='')
    with TestClient(app) as client:
        app.state.api.runtime.config_locked = False
        models = client.get('/api/models').json()
        assert models['current'] == 'model-a'
        assert models['model_configuration']['model_editable'] is True

        updated = client.put('/api/settings', json={'ollama_model': 'model-b'})
        assert updated.status_code == 200
        assert updated.json()['ollama_model'] == 'model-b'

        response = client.post('/api/chat', json={'message': 'Użyj modelu B'})
        assert response.status_code == 200
        assert providers[-1].model_calls == ['model-b']
        assert client.get('/api/models').json()['current'] == 'model-b'
        assert client.get('/api/settings').json()['ollama_model'] == 'model-b'


def test_saved_model_missing_from_empty_model_list_is_preserved(tmp_path):
    app, _ = setup_app(tmp_path, models=(), model='saved-model')
    with TestClient(app) as client:
        models = client.get('/api/models').json()
        assert models['models'] == []
        assert models['current'] == 'saved-model'


def test_saved_model_missing_from_nonempty_model_list_is_preserved(tmp_path):
    app, _ = setup_app(tmp_path, models=('model-a',), model='saved-model')
    with TestClient(app) as client:
        models = client.get('/api/models').json()
        assert models['models'] == ['model-a']
        assert models['current'] == 'saved-model'


def test_unavailable_model_can_be_saved(tmp_path):
    """Model nie obecny na liście serwera można zapisać i zastosować."""
    app, _ = setup_app(tmp_path, models=('model-a',), model='')
    with TestClient(app) as client:
        response = client.put('/api/settings', json={'ollama_model': 'not-installed'})
        assert response.status_code == 200
        assert response.json()['ollama_model'] == 'not-installed'
        assert client.get('/api/settings').json()['ollama_model'] == 'not-installed'


def test_model_update_is_accepted_despite_lost_connection(tmp_path):
    """Zmiana modelu jest akceptowana nawet gdy lista modeli jest nieosiągalna."""
    app, providers = setup_app(tmp_path, models=('model-a', 'model-b'), model='')
    with TestClient(app) as client:
        providers[0].available = False
        response = client.put('/api/settings', json={'ollama_model': 'model-b'})
        assert response.status_code == 200
        assert response.json()['ollama_model'] == 'model-b'


def test_process_model_lock_does_not_lock_editable_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv('NLP_MODEL', 'model-a')
    app, _ = setup_app(tmp_path, models=('model-a', 'model-b'), model='model-a')
    with TestClient(app) as client:
        app.state.api.runtime.config_locked = False
        configuration = client.get('/api/settings').json()['model_configuration']
        assert configuration['endpoint_editable'] is True
        assert configuration['model_editable'] is False
        assert client.put('/api/settings', json={'ollama_model': 'model-b'}).status_code == 400


def test_process_endpoint_lock_does_not_lock_editable_model(tmp_path, monkeypatch):
    endpoint = 'http://locked.example/v1'
    monkeypatch.setenv('NLP_ENDPOINT', endpoint)
    app, _ = setup_app(
        tmp_path, models=('model-a', 'model-b'), model='', endpoint=endpoint
    )
    with TestClient(app) as client:
        app.state.api.runtime.config_locked = False
        configuration = client.get('/api/settings').json()['model_configuration']
        assert configuration['endpoint_editable'] is False
        assert configuration['model_editable'] is True
        assert client.put(
            '/api/settings', json={'ollama_endpoint': 'http://other.example/v1'}
        ).status_code == 400
        assert client.put('/api/settings', json={'ollama_model': 'model-b'}).status_code == 200
        # Klucz API nadal działa pod zamrożonym endpoint
        runtime = app.state.api.runtime
        resp = client.put('/api/settings', json={'api_key': 'sk-session-key'})
        assert resp.status_code == 200
        assert runtime.has_api_key()
        assert runtime.provider.config.api_key == 'sk-session-key'


def test_environment_configuration_and_secret_repr(tmp_path):
    config = RuntimeConfig.from_env(environ={
        'NLP_ENDPOINT': 'http://example.test/v1', 'OPENAI_API_KEY': 'secret-key',
        'NLP_REQUEST_TIMEOUT': '7.5', 'NLP_WORKSPACE': str(tmp_path),
        'CHAT_DATA_DIR': str(tmp_path / 'data'), 'NLP_MODEL': 'my-model',
    })
    assert config.request_timeout == 7.5
    assert config.workspace == tmp_path
    assert config.model == 'my-model'
    assert 'secret-key' not in repr(config)



def test_allowed_directories_and_approval_timeout_from_env(tmp_path):
    extra = tmp_path / 'extra'
    extra.mkdir()
    config = RuntimeConfig.from_env(environ={
        'NLP_WORKSPACE': str(tmp_path),
        'NLP_ALLOWED_DIRS': str(extra),
        'NLP_APPROVAL_TIMEOUT': '12.5',
        'NLP_ENDPOINT': 'http://127.0.0.1:11434/v1',
    })
    assert config.allowed_directories == (tmp_path.resolve(), extra.resolve())
    assert config.approval_timeout == 12.5

    # Katalog może powstać później; istniejący plik nie może być katalogiem.
    RuntimeConfig(workspace=tmp_path, allowed_directories=(tmp_path / 'missing',))
    not_a_dir = tmp_path / 'file.txt'
    not_a_dir.write_text('x', encoding='utf-8')
    with pytest.raises(ValueError):
        RuntimeConfig(workspace=tmp_path, allowed_directories=(not_a_dir,))

@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf')])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError):
        RuntimeConfig(request_timeout=timeout)


def test_import_does_not_import_gui_or_audio_dependencies():
    code = '''
import sys
class BlockOptional:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'webview', 'sounddevice', 'faster_whisper', 'piper', 'numpy', 'onnxruntime'}:
            raise AssertionError('Optional dependency imported: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
from core.api import create_app
app = create_app()
print('headless import OK')
'''
    result = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'headless import OK' in result.stdout


def test_startup_failure_closes_owned_runtime(tmp_path, monkeypatch):
    import core.WebGui as api
    runtime = build_api_runtime(RuntimeConfig(workspace=tmp_path, data_dir=tmp_path / 'data'),
                                provider_factory=FakeProvider, tool_factory=ToolHandle)
    monkeypatch.setattr(api, 'run_cleanup', lambda request: (_ for _ in ()).throw(RuntimeError('cleanup failed')))
    with pytest.raises(RuntimeError, match='cleanup failed'):
        with TestClient(create_app(runtime_factory=lambda: runtime)):
            pass
    assert runtime.provider.closed == 1


def test_workspace_is_bound_without_changing_process_cwd(tmp_path):
    from tools.ToolBuilder import build_tools
    cwd = Path.cwd()
    tools = build_tools(
        files=True, math=False, web=False, code=False, workspace_dir=tmp_path,
        risk_policies={"write": "allow", "destructive": "allow"},
    )
    result = json.loads(tools.execute_tool('create_file', {'path': 'sample.txt', 'content': 'ok'}))
    assert result['success']
    assert (tmp_path / 'sample.txt').read_text() == 'ok'
    outside = json.loads(tools.execute_tool('read_file', {'path': '../outside.txt'}))
    assert outside['success'] is False
    assert Path.cwd() == cwd


def test_default_request_timeout_allows_slow_local_models():
    assert RuntimeConfig(workspace=Path.cwd()).request_timeout == 300.0


def test_ollama_adapter_applies_timeout_and_closes_client(tmp_path):
    from core.ModelProvider import create_provider
    provider = create_provider(RuntimeConfig(workspace=tmp_path, request_timeout=7.5), ToolHandle())
    assert provider.client.timeout == 7.5
    assert provider.client.max_retries == 0
    assert provider.request_timeout == 7.5
    provider.close()
    assert provider.client.is_closed()


def test_injected_runtime_is_not_closed_by_app_owner(tmp_path):
    runtime = build_api_runtime(RuntimeConfig(workspace=tmp_path, data_dir=tmp_path / 'data'),
                                provider_factory=FakeProvider, tool_factory=ToolHandle)
    with TestClient(create_app(runtime=runtime)) as client:
        assert client.get('/health/live').status_code == 200
    assert runtime.provider.closed == 0
    runtime.close()
    runtime.close()
    assert runtime.provider.closed == 1


def test_attachment_upload_reaches_provider_as_path_free_data_url(tmp_path):
    """End-to-end #51: upload -> /api/chat -> payload bez ścieżki z dysku."""
    import io
    from PIL import Image

    app, providers = setup_app(tmp_path)
    with TestClient(app) as client:
        buffer = io.BytesIO()
        Image.new("RGB", (8, 6), "red").save(buffer, format="PNG")
        upload = client.post("/api/attachments",
                             files={"file": ("kot.png", buffer.getvalue(), "image/png")})
        assert upload.status_code == 200
        attachment_id = upload.json()["id"]

        response = client.post("/api/chat",
                               json={"message": "opisz", "attachments": [attachment_id]})
        assert response.status_code == 200
        assert {'type': 'token', 'text': 'Odpowiedź testowa'} in [
            json.loads(line) for line in response.text.splitlines() if line.strip()]

        # Session provider (drugi created) dostał multimodalny payload...
        session_provider = providers[-1]
        assert session_provider.chats, "provider nie otrzymał messages"
        sent_user = [m for m in session_provider.chats[-1] if m.get('role') == 'user'][-1]
        parts = sent_user['content']
        assert isinstance(parts, list) and len(parts) >= 2   # text + manifest + image
        assert any(p.get('type') == 'image_url' for p in parts)
        url = [p for p in parts if p.get('type') == 'image_url'][0]['image_url']['url']
        assert url.startswith('data:image/png;base64,')

        # ...a nigdzie w zapytaniu nie ma ścieżki store ani tmp_path (#51).
        store_dir = str(app.state.api.attachment_store.directory)
        dumped = json.dumps(session_provider.chats[-1])
        assert store_dir not in dumped and '/attachments/' not in dumped

        # Kontekst zapisany w czacie: ID załącznika, nie base64/ścieżka.
        chat_id = [json.loads(line) for line in response.text.splitlines()
                   if line.strip()][0]['id']
        stored = client.get(f'/api/chats/{chat_id}').json()['messages'][0]
        assert stored['attachments'] == [attachment_id]
