"""Application contract, real agent approvals and GitHub transport (offline)."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.AgentAdapter import OllamaAgent
from core.Interactions import InteractionBroker
from handlers.ToolHandle import ToolHandle, use_tool_session
from integrations.base import ApplicationResult, Operation
from integrations.github import GitHubAdapter
from integrations.registry import ApplicationRegistry, build_applications


class NotesAdapter:
    """Fake app with a text operation; no dependency on calendar implementation."""
    def __init__(self, application_id='notes', config=None):
        self.id = application_id
        self.calls = []
        self.closed = 0
        self.error = None

    def operations(self):
        return (Operation('add', 'Notatki: zapisz tekst.', {
            'type': 'object', 'properties': {'text': {'type': 'string', 'maxLength': 250}},
            'required': ['text'], 'additionalProperties': False,
        }, True),)

    def check_connection(self):
        return ApplicationResult(True, {'connected': True})

    def execute(self, operation, arguments, *, chat_id):
        self.calls.append((operation, dict(arguments), chat_id))
        if self.error:
            raise self.error
        return ApplicationResult(True, {'saved_text': arguments['text']})

    def close(self):
        self.closed += 1


class CalendarAdapter:
    """Second fake app: independent operation/schema and read-only result."""
    def __init__(self, application_id='calendar', config=None):
        self.id = application_id
        self.days = (config or {}).get('days', {})
        self.closed = 0

    def operations(self):
        return (Operation('add', 'Kalendarz testowy: odczytaj wydarzenia dnia.', {
            'type': 'object', 'properties': {'day': {'type': 'integer', 'minimum': 1, 'maximum': 31}},
            'required': ['day'], 'additionalProperties': False,
        }),)

    def check_connection(self):
        return ApplicationResult(True, {'connected': True})

    def execute(self, operation, arguments, *, chat_id):
        return ApplicationResult(True, {'events': self.days.get(str(arguments['day']), [])})

    def close(self):
        self.closed += 1


class ScriptProvider:
    def __init__(self, tools, scripts):
        self.ToolsHandle = tools
        self.scripts = list(scripts)
        self.base_url = 'http://fake/v1'
        self.model = 'scripted-model'
        self.payloads = []

    def ChatStream(self, messages, **kwargs):
        self.payloads.append(json.loads(json.dumps(messages)))
        yield from self.scripts.pop(0)

    def ChatNoTools(self, messages, **kwargs):
        return NS(choices=[NS(message=NS(content='Koniec'))])

    def GetNumCtx(self): return 16384
    def EnsureContextBudget(self, messages, **kwargs): pass
    def GetModels(self): return [NS(id=self.model)]
    def SetModel(self, name): self.model = name; return True
    def close(self): pass


def tool_script(name, arguments, call_id='c1'):
    fragment = NS(index=0, id=call_id, function=NS(name=name, arguments=json.dumps(arguments)))
    return [NS(choices=[NS(delta=NS(content=None, tool_calls=[fragment], reasoning_content=None))])]


def answer(text='Gotowe'):
    return [NS(choices=[NS(delta=NS(content=text, tool_calls=None, reasoning_content=None))])]


def make_agent(tools, broker, scripts, chat_id='chat-a'):
    provider = ScriptProvider(tools, scripts)
    agent = OllamaAgent('http://fake/v1', '', tool_handle=tools,
                        provider=provider, interaction_broker=broker)
    agent.bind_attachments(None, chat_id)
    return agent, provider


def collect(agent, broker, decisions):
    events = []
    decisions = iter(decisions)
    for event in agent.stream('wykonaj polecenie'):
        events.append(event)
        if event['type'] == 'approval_required':
            assert broker.resolve_approval(event['id'], next(decisions)).ok
    return events


def test_configuration_registers_two_independent_apps_without_collisions(tmp_path):
    path = tmp_path / 'applications.json'
    path.write_text(json.dumps({'applications': {
        'notes': {'adapter': 'notes'},
        'calendar': {'adapter': 'calendar', 'config': {'days': {'2': ['Spotkanie']}}},
    }}))
    tools = ToolHandle(risk_policies={'external': 'allow'})
    registry = build_applications(tools, path, factories={'notes': NotesAdapter, 'calendar': CalendarAdapter})
    payload = json.loads(tools.execute_tool('app_calendar_add', {'day': 2}))
    assert payload['result']['data'] == {'events': ['Spotkanie']}
    assert tools.get_tool('app_notes_add') is not None
    assert tools.get_tool('app_calendar_add') is not None
    with pytest.raises(ValueError):
        registry.add(NotesAdapter())
    adapters = list(registry._adapters.values())
    registry.close(); registry.close()
    assert all(a.closed == 1 for a in adapters)
    assert tools.get_tools_list() == []


def test_real_flow_approval_result_to_model_and_session_scope():
    tools = ToolHandle()
    registry = ApplicationRegistry(tools)
    notes = NotesAdapter(); registry.add(notes)
    broker = InteractionBroker(timeout=2)
    agent, provider = make_agent(tools, broker, [tool_script('app_notes_add', {'text': 'Zakupy'}), answer()])
    events = collect(agent, broker, ['allow_once'])
    approval = next(e for e in events if e['type'] == 'approval_required')
    assert approval['source'] == 'application'
    assert approval['arguments'] == {'text': 'Zakupy'}
    assert approval['allow_session'] is False
    assert 'Notatki' in approval['description']
    assert notes.calls == [('add', {'text': 'Zakupy'}, 'chat-a')]
    tool_message = next(m for m in provider.payloads[-1] if m['role'] == 'tool')
    assert json.loads(tool_message['content'])['result']['data']['saved_text'] == 'Zakupy'
    assert any(e['type'] == 'tool_result' and e['status'] == 'ok' for e in events)


@pytest.mark.parametrize('mode', ['deny', 'timeout', 'cancel'])
def test_denial_timeout_and_cancellation_never_execute(mode):
    tools = ToolHandle(); notes = NotesAdapter(); ApplicationRegistry(tools).add(notes)
    broker = InteractionBroker(timeout=0.02 if mode == 'timeout' else 2)
    agent, _ = make_agent(tools, broker, [tool_script('app_notes_add', {'text': 'x'}), answer()])
    for e in agent.stream('zapisz'):
        if e['type'] == 'approval_required':
            if mode == 'deny': assert broker.resolve_approval(e['id'], 'deny').ok
            if mode == 'cancel': broker.cancel_chat('chat-a')
    assert notes.calls == []


def test_changed_parameters_and_another_chat_require_new_decisions():
    tools = ToolHandle(); notes = NotesAdapter(); ApplicationRegistry(tools).add(notes)
    broker = InteractionBroker(timeout=2)
    # Even pre-existing broad session permission cannot authorize application writes.
    broker.allow_session('chat-a', 'app_notes_add')
    agent, _ = make_agent(tools, broker, [tool_script('app_notes_add', {'text': 'pierwsza'}),
                                         tool_script('app_notes_add', {'text': 'druga'}, 'c2'), answer()])
    events = collect(agent, broker, ['allow_once', 'deny'])
    assert sum(e['type'] == 'approval_required' for e in events) == 2
    second, _ = make_agent(tools, broker, [tool_script('app_notes_add', {'text': 'trzecia'}), answer()], 'chat-b')
    events2 = collect(second, broker, ['deny'])
    assert sum(e['type'] == 'approval_required' for e in events2) == 1
    assert notes.calls == [('add', {'text': 'pierwsza'}, 'chat-a')]


def test_session_decision_rejected_for_application_action():
    broker = InteractionBroker(timeout=2)
    pending = broker.register_approval(tool='app_notes_add', risk=['write'], arguments={'text': 'x'}, allow_session=False)
    assert broker.resolve_approval(pending.id, 'allow_session').code == 'invalid_decision'
    assert broker.resolve_approval(pending.id, 'allow_once').ok


@pytest.mark.parametrize('arguments', [{}, {'text': 3}, {'text': 'x', 'token': 'secret'}, {'text': 'x' * 251}])
def test_invalid_arguments_do_not_reach_adapter(arguments):
    tools = ToolHandle(risk_policies={'external': 'allow'})
    notes = NotesAdapter(); ApplicationRegistry(tools).add(notes)
    # Host explicitly allows tool to exercise executor's validation as well as ask policy.
    tools.set_policy_config(policy_overrides={'app_notes_add': 'allow'})
    result = json.loads(tools.execute_tool('app_notes_add', arguments))
    assert result['success'] is False
    assert notes.calls == []


def test_direct_call_cannot_skip_approval_and_policy_deny_wins():
    tools = ToolHandle(); notes = NotesAdapter(); ApplicationRegistry(tools).add(notes)
    assert json.loads(tools.execute_tool('app_notes_add', {'text': 'x'}))['success'] is False
    tools.set_policy_config(policy_overrides={'app_notes_add': 'deny'})
    prepared = tools.prepare_tool_call('app_notes_add', {'text': 'x'})
    assert prepared.denial['code'] == 'policy_denied'
    assert notes.calls == []


@pytest.mark.parametrize('error', [TimeoutError('private-token'), RuntimeError('private-token')])
def test_ambiguous_write_is_not_retried_or_leaked(error):
    tools = ToolHandle(); notes = NotesAdapter(); notes.error = error
    ApplicationRegistry(tools).add(notes)
    tools.set_policy_config(policy_overrides={'app_notes_add': 'allow'})
    payload = tools.execute_tool('app_notes_add', {'text': 'x'})
    assert len(notes.calls) == 1
    assert 'private-token' not in payload
    assert json.loads(payload)['error'] == 'application_outcome_unknown_do_not_retry'


class Response:
    def __init__(self, status=200, data=None):
        self.status_code = status
        self.data = data if data is not None else {'number': 71, 'title': 'Integracja', 'state': 'open'}
        self.closed = 0
    def json(self): return self.data
    def close(self): self.closed += 1


def github(transport, **config):
    return GitHubAdapter('github', {'repository': 'lsmine0/NLP-Projekt', **config},
                         environ={'NLP_GITHUB_TOKEN': 'private-token'}, transport=transport)


def test_github_read_and_create_use_fixed_repository_and_no_redirects():
    calls = []; response = Response()
    def transport(method, url, **kwargs):
        calls.append((method, url, kwargs))
        response.status_code = 201 if method == 'POST' else 200
        return response
    adapter = github(transport, allow_create=True)
    assert adapter.execute('read_issue', {'number': 71}, chat_id='a').success
    assert adapter.execute('create_issue', {'title': 'Tytuł', 'body': 'Opis'}, chat_id='a').success
    assert calls[0][1] == 'https://api.github.com/repos/lsmine0/NLP-Projekt/issues/71'
    assert calls[1][2]['json'] == {'title': 'Tytuł', 'body': 'Opis'}
    assert calls[1][2]['headers']['Authorization'] == 'Bearer private-token'
    assert calls[1][2]['allow_redirects'] is False
    assert calls[1][2]['timeout'] == 5
    assert response.closed == 2
    assert 'private-token' not in str(adapter.operations())
    adapter.close(); assert adapter._token == ''


@pytest.mark.parametrize('status', [401, 403, 404, 429, 500, 302])
def test_github_errors_are_explicit_without_raw_response(status):
    result = github(lambda *a, **k: Response(status, {'secret': 'private-token'})).execute('read_issue', {'number': 71}, chat_id=None)
    assert not result.success and result.error
    assert 'private-token' not in repr(result)


def test_github_write_timeout_is_uncertain_and_sent_only_once():
    calls = []
    def transport(*a, **k):
        calls.append(1)
        raise requests.Timeout('private-token')
    result = github(transport, allow_create=True).execute('create_issue', {'title': 'x', 'body': 'y'}, chat_id='a')
    assert result.error == 'github_write_outcome_unknown_do_not_retry'
    assert len(calls) == 1


def test_github_missing_credentials_and_bad_parameters_never_connect():
    def forbidden(*a, **k): raise AssertionError('No network expected')
    adapter = GitHubAdapter('github', {'repository': 'lsmine0/NLP-Projekt', 'allow_create': True}, environ={}, transport=forbidden)
    assert adapter.execute('create_issue', {'title': 'x', 'body': 'y'}, chat_id=None).error == 'github_missing_credentials'
    for args in ({'number': True}, {'number': -1}, {'number': 1, 'repository': 'other/repo'}):
        assert adapter.execute('read_issue', args, chat_id=None).error == 'invalid_arguments'


def test_configuration_is_explicit_and_rejects_secrets_or_unknown_factories(tmp_path):
    tools = ToolHandle()
    registry = build_applications(tools)
    assert tools.get_tools_list() == []
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps({'applications': {'github': {'adapter': 'github', 'config': {
        'repository': 'lsmine0/NLP-Projekt', 'token': 'private-token'}}}}))
    with pytest.raises(ValueError) as exc:
        build_applications(tools, path)
    assert 'private-token' not in str(exc.value)
    assert tools.get_tools_list() == []


def test_github_flow_returns_real_transport_result_to_model():
    response = Response(data={'number': 71, 'title': 'Integracje', 'body': 'Opis', 'state': 'open'})
    tools = ToolHandle(); ApplicationRegistry(tools).add(github(lambda *a, **k: response))
    broker = InteractionBroker(timeout=2)
    agent, provider = make_agent(tools, broker, [tool_script('app_github_read_issue', {'number': 71}), answer('Odczytano')])
    events = collect(agent, broker, ['allow_once'])
    tool_message = next(m for m in provider.payloads[-1] if m['role'] == 'tool')
    assert json.loads(tool_message['content'])['result']['data']['number'] == 71
    assert response.closed == 1
    assert any(e['type'] == 'token' and e['text'] == 'Odczytano' for e in events)


def test_runtime_opt_in_config_no_startup_network_and_close(tmp_path, monkeypatch):
    from core.main import build_api_runtime
    from core.RuntimeConfig import RuntimeConfig
    from core.api import create_app
    from fastapi.testclient import TestClient
    config_path = tmp_path / 'apps.json'
    config_path.write_text(json.dumps({'applications': {'github': {'adapter': 'github', 'config': {'repository': 'lsmine0/NLP-Projekt'}}}}))
    def forbidden(*args, **kwargs): raise AssertionError('Unexpected network')
    monkeypatch.setattr(requests, 'request', forbidden)
    cfg = RuntimeConfig(data_dir=tmp_path / 'data', workspace=tmp_path, applications_config=config_path)
    def factory():
        return build_api_runtime(cfg, provider_factory=lambda cfg, tools: ScriptProvider(tools, []), tool_factory=ToolHandle)
    runtime = factory()
    with TestClient(create_app(runtime=runtime)) as client:
        response = client.get('/api/tools')
        assert response.status_code == 200
        assert 'app_github_read_issue' in response.text
        assert 'private-token' not in response.text
    runtime.close(); runtime.close()
    assert runtime.tool_handle.get_tool('app_github_read_issue') is None
    assert cfg.applications_config == config_path


def test_mcp_connection_loss_never_replays_current_call(tmp_path):
    pytest.importorskip('mcp')
    from handlers.MCPHandle import MCPHandle, MCPServerConfig
    from handlers.MCPRuntime import MCPConnectionError
    handle = MCPHandle(None, ToolHandle())
    handle._servers['app'] = MCPServerConfig('app', 'unused', (), None, None, 1, 1, True,
                                            True, frozenset(), frozenset(), frozenset(), frozenset({'external'}))
    calls = []
    def failed(*args):
        calls.append(args)
        raise MCPConnectionError('lost after write')
    handle._runtime = NS(call_tool=failed)
    with pytest.raises(MCPConnectionError, match='nieznany'):
        handle.call_tool('app', 'send', {'text': 'x'})
    assert len(calls) == 1
    assert handle._needs_reconnect == {'app'}


def test_runtime_config_reads_integration_paths_without_credentials(tmp_path):
    from core.RuntimeConfig import RuntimeConfig
    cfg = RuntimeConfig.from_env(environ={'NLP_APPLICATIONS_CONFIG': str(tmp_path / 'apps.json'),
                                         'NLP_MCP_CONFIG': str(tmp_path / 'mcp.json'),
                                         'NLP_GITHUB_TOKEN': 'private-token'})
    assert cfg.applications_config == tmp_path / 'apps.json'
    assert cfg.mcp_config == tmp_path / 'mcp.json'
    assert 'private-token' not in repr(cfg)


@pytest.mark.parametrize('decision', ['allow_once', 'deny'])
def test_api_chat_approval_preview_and_write_execution(tmp_path, decision):
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue
    from fastapi.testclient import TestClient
    from core.api import create_app
    from core.main import build_api_runtime
    from core.RuntimeConfig import RuntimeConfig
    tools = ToolHandle()
    transport_calls = []
    def transport(*args, **kwargs):
        transport_calls.append((args, kwargs))
        return Response(201, {'number': 123, 'title': 'Tytuł', 'body': 'Opis', 'state': 'open'})
    registry = ApplicationRegistry(tools)
    registry.add(github(transport, allow_create=True))
    def provider_factory(config, tools):
        return ScriptProvider(tools, [tool_script('app_github_create_issue', {'title': 'Tytuł', 'body': 'Opis'}), answer()])
    runtime = build_api_runtime(RuntimeConfig(data_dir=tmp_path / 'data', workspace=tmp_path),
                                provider_factory=provider_factory, tool_factory=lambda: tools)
    runtime.application_registry.close()
    runtime.application_registry = registry
    pending_queue = Queue()
    original_register = runtime.interaction_broker.register_approval
    def register(**kwargs):
        pending = original_register(**kwargs)
        pending_queue.put(pending)
        return pending
    runtime.interaction_broker.register_approval = register
    with TestClient(create_app(runtime_factory=lambda: runtime)) as client, ThreadPoolExecutor() as pool:
        response_future = pool.submit(client.post, '/api/chat', json={'message': 'Utwórz zadanie'})
        pending = pending_queue.get(timeout=5)
        assert pending.payload['arguments'] == {'title': 'Tytuł', 'body': 'Opis'}
        assert 'lsmine0/NLP-Projekt' in pending.payload['description']
        refused = client.post(f'/api/approvals/{pending.id}', json={'decision': 'allow_session'})
        assert refused.status_code == 400
        accepted = client.post(f'/api/approvals/{pending.id}', json={'decision': decision})
        assert accepted.status_code == 200
        response = response_future.result(timeout=5)
        assert response.status_code == 200
        events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
        approval = next(e for e in events if e['type'] == 'approval_required')
        assert approval['allow_session'] is False
        assert approval['arguments']['body'] == 'Opis'
        result = next(e for e in events if e['type'] == 'tool_result')
        assert result['status'] == ('ok' if decision == 'allow_once' else 'denied')
        assert len(transport_calls) == (1 if decision == 'allow_once' else 0)
        assert 'private-token' not in response.text
    assert tools.get_tool('app_github_create_issue') is None


def test_invalid_schema_arguments_are_rejected_before_any_approval():
    tools = ToolHandle(); notes = NotesAdapter(); ApplicationRegistry(tools).add(notes)
    prepared = tools.prepare_tool_call('app_notes_add', {'text': 123})
    assert prepared.denial['code'] == 'invalid_arguments'
    assert not prepared.requires_approval
    assert notes.calls == []
