"""Odzyskiwanie czatu po timeoucie, ciszy modelu i przerwanym strumieniu.

Testy nie wymagają działającej Ollamy: korzystają z atrap providerów oraz
prawdziwej pętli AgentFlow/AgentAdapter i ASGI z `TestClient`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.AgentAdapter import AgentBase, OllamaAgent
from core.AgentFlow import AgentFlow
from core.Attachments import AttachmentStore
from core.ChatStore import ChatStore, SettingsStore
from core.Interactions import InteractionBroker
from core.RuntimeConfig import RuntimeConfig
from core.api import create_app
from core.main import (
    AppRuntime,
    DisabledSTT,
    DisabledTTS,
    build_api_runtime,
    run_cli,
)
from handlers.ToolHandle import ToolHandle


def delta(content=None, fragments=None, finish_reason=None):
    return NS(
        choices=[
            NS(
                delta=NS(
                    content=content,
                    reasoning_content=None,
                    reasoning=None,
                    tool_calls=fragments,
                ),
                finish_reason=finish_reason,
            )
        ]
    )


def fragment(call_id, name, arguments, index=0):
    return NS(
        id=call_id,
        index=index,
        function=NS(name=name, arguments=json.dumps(arguments)),
    )


class ScriptProvider:
    """Kolejne wywołania ChatStream zużywają kolejny skrypt."""

    def __init__(self, tools, scripts=None):
        self.ToolsHandle = tools
        self.base_url = "http://fake/v1"
        self.model = "test-model"
        self.scripts = list(scripts or [])
        self.closed = 0
        self.payloads = []

    def GetModels(self):
        return [NS(id=self.model)]

    def SetModel(self, name):
        self.model = name
        return True

    def GetNumCtx(self):
        return 8192

    def EnsureContextBudget(self, messages, **kwargs):
        return None

    def supports_vision(self):
        return True

    def ChatStream(self, messages, **kwargs):
        self.payloads.append(messages)
        script = self.scripts.pop(0) if self.scripts else [delta("OK")]
        yield from script

    def close(self):
        self.closed += 1


class FlakyProvider(ScriptProvider):
    """Wyłączony model: GetModels rzuca, po włączeniu zwraca model."""

    def __init__(self, tools):
        super().__init__(tools)
        self.model = ""
        self.available_model = "test-model"
        self.enabled = False

    def GetModels(self):
        if not self.enabled:
            raise ConnectionError("provider disabled")
        return [NS(id=self.available_model)]


def build_agent(tools, scripts=None, **limits):
    provider = ScriptProvider(tools, scripts)
    agent = OllamaAgent(
        "http://fake/v1",
        "",
        system_prompt="SYS",
        tool_handle=tools,
        provider=provider,
        **limits,
    )
    return agent, provider


def slow_stream():
    def generator():
        time.sleep(0.5)
        yield delta("spóźniony chunk")

    return generator()


def empty_stream():
    if False:
        yield delta("never")


def broken_stream():
    yield delta("Część")
    raise ConnectionError("stream cut")


def event_types(events):
    return [event.get("type") for event in events]


# ---------------------------------------------------------------- provider off
def test_disabled_provider_reports_error_and_recovers():
    tools = ToolHandle()
    provider = FlakyProvider(tools)
    agent = OllamaAgent(
        "http://fake/v1", "", system_prompt="SYS", tool_handle=tools,
        provider=provider,
    )

    events = list(agent.stream("Cześć"))

    assert any(event["type"] == "error" for event in events)
    provider.enabled = True
    provider.scripts = [[delta("Wróciłem")]]
    events = list(agent.stream("Cześć ponownie"))
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Wróciłem"


# ---------------------------------------------------------------- silent model
def test_silent_stream_times_out_and_next_turn_works():
    tools = ToolHandle()
    provider = ScriptProvider(tools, [slow_stream()])
    agent = OllamaAgent(
        "http://fake/v1",
        "",
        system_prompt="SYS",
        tool_handle=tools,
        provider=provider,
        stream_idle_timeout=0.05,
        response_timeout=0.2,
    )

    started = time.monotonic()
    events = list(agent.stream("Cześć"))
    elapsed = time.monotonic() - started

    assert elapsed < 2.0, "watchdog nie przerwał milczącego strumienia"
    assert "stream_end" in event_types(events)
    assert any(
        event["type"] == "stream_end" and event["reason"] == "idle_timeout"
        for event in events
    )
    assert any(event["type"] == "error" for event in events)

    provider.scripts = [[delta("Działa")]]
    events = list(agent.stream("Następne"))
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Działa"


# --------------------------------------------------------------- broken stream
def test_broken_stream_keeps_partial_and_next_turn_works():
    tools = ToolHandle()
    provider = ScriptProvider(tools, [broken_stream(), [delta("Dalej")]])
    agent = OllamaAgent(
        "http://fake/v1", "", system_prompt="SYS", tool_handle=tools,
        provider=provider,
    )

    events = list(agent.stream("Cześć"))
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Część"
    assert any(
        event["type"] == "stream_end" and event["reason"] == "broken"
        for event in events
    )
    assert agent.flow.context[-1]["role"] == "assistant"
    assert agent.flow.context[-1]["content"] == "Część"

    events = list(agent.stream("Kontynuuj"))
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Dalej"
    assert [m["role"] for m in agent.flow.context] == [
        "system", "user", "assistant", "user", "assistant",
    ]


# ---------------------------------------------------------------- empty stream
def test_empty_stream_reports_no_answer_instead_of_silence():
    tools = ToolHandle()
    provider = ScriptProvider(tools, [empty_stream()])
    agent = OllamaAgent(
        "http://fake/v1", "", system_prompt="SYS", tool_handle=tools,
        provider=provider,
    )

    events = list(agent.stream("Cześć"))

    assert any(event["type"] == "error" for event in events)
    assert any(
        event["type"] == "stream_end" and event["reason"] == "empty"
        for event in events
    )


def test_length_finish_reason_warns_and_keeps_answer():
    tools = ToolHandle()
    provider = ScriptProvider(
        tools, [[delta("Odpowiedź obcięta", finish_reason="length")]]
    )
    agent = OllamaAgent(
        "http://fake/v1", "", system_prompt="SYS", tool_handle=tools,
        provider=provider, max_response_tokens=8,
    )

    events = list(agent.stream("Napisz długo"))

    assert any(event["type"] == "warning" for event in events)
    assert any(
        event["type"] == "stream_end" and event["reason"] == "length"
        for event in events
    )
    assert agent.flow.context[-1]["content"] == "Odpowiedź obcięta"


# ------------------------------------------------------------ approval timeout
def make_write_tool(tools, calls):
    def probe(path):
        calls.append(path)
        return {"success": True, "path": path}

    tools.create_tool(
        "probe",
        "probe",
        properties={"path": {"type": "string"}},
        required=["path"],
        function=probe,
        risk=("write",),
        path_args=("path",),
    )


def test_approval_timeout_denies_tool_and_allows_next_turn(tmp_path):
    calls = []
    tools = ToolHandle(allowed_directories=[tmp_path], primary_root=tmp_path)
    make_write_tool(tools, calls)
    provider = ScriptProvider(
        tools,
        [
            [delta(fragments=[fragment("c1", "probe", {"path": "a.txt"})])],
            [delta("Nie wykonano narzędzia.")],
            [delta("Nowa odpowiedź.")],
        ],
    )
    broker = InteractionBroker(timeout=0.05)
    agent = OllamaAgent(
        "http://fake/v1",
        "",
        system_prompt="SYS",
        tool_handle=tools,
        provider=provider,
        interaction_broker=broker,
    )

    events = list(agent.stream("zrób"))
    denied = [
        event for event in events
        if event["type"] == "tool_result" and event.get("status") == "denied"
    ]
    assert denied and denied[0]["code"] == "approval_timeout"
    assert not calls
    assert "".join(e["text"] for e in events if e["type"] == "token") == (
        "Nie wykonano narzędzia."
    )

    events = list(agent.stream("następne"))
    assert "".join(e["text"] for e in events if e["type"] == "token") == (
        "Nowa odpowiedź."
    )


# --------------------------------------------------------------- late worker
def test_late_tool_worker_does_not_block_or_corrupt_context():
    seen = []

    def slow_tool(prepared):
        time.sleep(0.2)
        seen.append("late")
        return json.dumps({"success": True, "result": "late"})

    tools = ToolHandle()
    tools.create_tool(
        "slow",
        "slow",
        properties={},
        required=[],
        function=lambda: {"success": True},
    )
    tools.execute_prepared = slow_tool
    provider = ScriptProvider(
        tools,
        [
            [delta(fragments=[fragment("c1", "slow", {})])],
            [delta("Po timeoucie.")],
        ],
    )
    flow = AgentFlow(
        tool_handle=tools,
        provider=provider,
        tool_timeout=0.05,
        stream_idle_timeout=1,
        response_timeout=2,
    )

    started = time.monotonic()
    events = list(flow.RunStream("uruchom", as_events=True))
    elapsed = time.monotonic() - started

    assert elapsed < 1.0, "agent czekał na późnego workera"
    assert any(
        event["type"] == "tool_result" and event["status"] == "error"
        for event in events
    )
    tool_messages = [m for m in flow.context if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert "timed out" in tool_messages[0]["content"]
    assert "late" not in tool_messages[0]["content"]

    time.sleep(0.3)
    assert len([m for m in flow.context if m.get("role") == "tool"]) == 1
    assert seen == ["late"], "worker miał dokończyć w tle, ale nie zmienić kontekstu"


# --------------------------------------------------------------- runtime config
def test_runtime_config_reads_response_limits_from_env_and_settings(tmp_path):
    config = RuntimeConfig.from_env(
        settings={
            "max_response_tokens": 111,
            "response_timeout": 22,
            "stream_idle_timeout": 3,
            "tool_timeout": 4,
        },
        environ={
            "NLP_ENDPOINT": "http://127.0.0.1:11434/v1",
            "NLP_MAX_RESPONSE_TOKENS": "222",
            "NLP_RESPONSE_TIMEOUT": "44",
            "NLP_STREAM_IDLE_TIMEOUT": "5",
            "NLP_TOOL_TIMEOUT": "6",
            "NLP_WORKSPACE": str(tmp_path),
            "CHAT_DATA_DIR": str(tmp_path / "data"),
        },
    )
    assert config.max_response_tokens == 222
    assert config.response_timeout == 44
    assert config.stream_idle_timeout == 5
    assert config.tool_timeout == 6


def test_settings_reject_invalid_response_limits(tmp_path):
    app, _ = make_api_app(tmp_path)
    with TestClient(app) as client:
        assert client.put(
            "/api/settings", json={"max_response_tokens": -1}
        ).status_code == 400
        assert client.put(
            "/api/settings", json={"response_timeout": 0}
        ).status_code == 400
        assert client.put(
            "/api/settings", json={"stream_idle_timeout": "nan"}
        ).status_code == 400
        assert client.put(
            "/api/settings", json={"tool_timeout": 5}
        ).status_code == 200


# ------------------------------------------------------------------- API/WebGui
class ApiProvider:
    def __init__(self, config, tools):
        self.config = config
        self.ToolsHandle = tools
        self.base_url = config.endpoint
        self.model = config.model or "test-model"
        self.mode = "silent"
        self.closed = 0

    def GetModels(self):
        return [NS(id=self.model)]

    def SetModel(self, name):
        self.model = name
        return True

    def GetNumCtx(self):
        return 8192

    def EnsureContextBudget(self, messages, **kwargs):
        return None

    def ChatStream(self, messages, **kwargs):
        if self.mode == "silent":
            time.sleep(0.5)
            yield delta("za późno")
            return
        if self.mode == "broken":
            yield delta("Część")
            raise ConnectionError("stream cut")
        yield delta("Odpowiedź po odzyskaniu")

    def Chat(self, messages, **kwargs):
        return NS(choices=[NS(message=NS(content="OK", tool_calls=None))])

    def ChatNoTools(self, messages, **kwargs):
        return NS(choices=[NS(message=NS(content="OK"))])

    def close(self):
        self.closed += 1


def make_api_app(tmp_path):
    config = RuntimeConfig(
        endpoint="http://127.0.0.1:11434/v1",
        model="test-model",
        data_dir=tmp_path / "data",
        workspace=tmp_path,
        max_response_tokens=64,
        response_timeout=0.2,
        stream_idle_timeout=0.05,
        tool_timeout=0.05,
    )
    shared = {}

    def make_provider(config, tools):
        if "provider" not in shared:
            shared["provider"] = ApiProvider(config, tools)
        return shared["provider"]

    def runtime_factory():
        return build_api_runtime(
            config, provider_factory=make_provider, tool_factory=ToolHandle
        )

    return create_app(runtime_factory=runtime_factory), shared


def test_api_timeout_ends_stream_and_second_message_works(tmp_path):
    app, shared = make_api_app(tmp_path)
    with TestClient(app) as client:
        started = time.monotonic()
        first = client.post("/api/chat", json={"message": "Cześć"})
        elapsed = time.monotonic() - started
        events = [json.loads(line) for line in first.text.splitlines()]

        assert elapsed < 2.0
        assert any(event.get("reason") == "idle_timeout" for event in events)
        assert events[-1] == {"type": "done", "reason": "idle_timeout"}
        chat_id = next(e["id"] for e in events if e["type"] == "chat_id")

        shared["provider"].mode = "normal"
        second = client.post(
            "/api/chat", json={"chat_id": chat_id, "message": "Kontynuuj"}
        )
        events = [json.loads(line) for line in second.text.splitlines()]
        assert any(
            event["type"] == "token"
            and event["text"] == "Odpowiedź po odzyskaniu"
            for event in events
        )
        assert events[-1] == {"type": "done"}


def test_api_retry_reuses_user_message_and_removes_stopped_answer(tmp_path):
    app, shared = make_api_app(tmp_path)
    with TestClient(app) as client:
        shared["provider"].mode = "broken"
        first = client.post("/api/chat", json={"message": "Pierwsze pytanie"})
        events = [json.loads(line) for line in first.text.splitlines()]
        chat_id = next(e["id"] for e in events if e["type"] == "chat_id")
        assert events[-1] == {"type": "done", "reason": "broken"}

        stored = app.state.api.store.get(chat_id)["messages"]
        assert stored[0]["role"] == "user"
        assert stored[-1]["role"] == "assistant"
        assert "<stopped/>" in stored[-1]["content"]

        shared["provider"].mode = "normal"
        retried = client.post(
            "/api/chat", json={"chat_id": chat_id, "retry": True}
        )
        events = [json.loads(line) for line in retried.text.splitlines()]
        assert any(
            event["type"] == "token"
            and event["text"] == "Odpowiedź po odzyskaniu"
            for event in events
        )
        assert events[-1] == {"type": "done"}

        stored = app.state.api.store.get(chat_id)["messages"]
        assert [message["role"] for message in stored] == ["user", "assistant"]
        assert stored[0]["content"] == "Pierwsze pytanie"
        assert "<stopped/>" not in stored[-1]["content"]


def test_api_retry_rejects_a_completed_last_answer(tmp_path):
    app, shared = make_api_app(tmp_path)
    with TestClient(app) as client:
        shared["provider"].mode = "normal"
        first = client.post("/api/chat", json={"message": "Pytanie"})
        events = [json.loads(line) for line in first.text.splitlines()]
        chat_id = next(e["id"] for e in events if e["type"] == "chat_id")

        response = client.post(
            "/api/chat", json={"chat_id": chat_id, "retry": True}
        )
        assert response.status_code == 409
        assert response.json()["code"] == "retry_unavailable"


class HangingAgent(AgentBase):
    def reset(self):
        return None

    def load_history(self, messages):
        return None

    def stream(self, user_text, attachments=None):
        time.sleep(5)
        yield {"type": "token", "text": "za późno"}


class RecoveredAgent(AgentBase):
    def reset(self):
        return None

    def load_history(self, messages):
        return None

    def stream(self, user_text, attachments=None):
        yield {"type": "token", "text": "GUI odblokowane"}


def test_webgui_watchdog_unblocks_hung_agent_and_new_session_works(tmp_path):
    config = RuntimeConfig(
        endpoint="http://127.0.0.1:11434/v1",
        model="test-model",
        data_dir=tmp_path / "data",
        workspace=tmp_path,
        stream_idle_timeout=0.05,
        tool_timeout=0.05,
    )
    provider = ApiProvider(config, ToolHandle())
    provider.mode = "normal"
    created = []

    def agent_factory(settings):
        agent = HangingAgent() if not created else RecoveredAgent()
        created.append(agent)
        return agent

    def runtime_factory():
        return build_api_runtime(
            config,
            provider_factory=lambda cfg, tools: provider,
            tool_factory=ToolHandle,
        )

    def runtime_with_agents():
        runtime = runtime_factory()
        # build_api_runtime ma własną fabrykę agentów; podmieniamy ją na czas testu.
        runtime.agent_factory = agent_factory
        return runtime

    app = create_app(runtime_factory=runtime_with_agents)
    with TestClient(app) as client:
        started = time.monotonic()
        first = client.post("/api/chat", json={"message": "Cześć"})
        elapsed = time.monotonic() - started
        events = [json.loads(line) for line in first.text.splitlines()]
        assert elapsed < 2.0
        assert events[-1] == {"type": "done", "reason": "timeout"}

        second = client.post("/api/chat", json={"message": "Następne"})
        events = [json.loads(line) for line in second.text.splitlines()]
        assert any(
            event["type"] == "token" and event["text"] == "GUI odblokowane"
            for event in events
        )
        assert events[-1] == {"type": "done"}


# ------------------------------------------------------------------------ CLI
class TimeoutAgent(AgentBase):
    def __init__(self):
        self.calls = 0

    def reset(self):
        return None

    def load_history(self, messages):
        return None

    def stream(self, user_text, attachments=None):
        self.calls += 1
        if self.calls == 1:
            yield {"type": "token", "text": "Część"}
            yield {"type": "error", "message": "Przekroczono limit czasu."}
            yield {"type": "stream_end", "reason": "timeout"}
            return
        yield {"type": "token", "text": "OK"}


def make_cli_runtime(tmp_path):
    settings_store = SettingsStore(tmp_path / "settings.json")
    chat_store = ChatStore(tmp_path / "chats")
    provider = NS(
        model="test-model",
        base_url="http://127.0.0.1:11434/v1",
        GetModels=lambda: [NS(id="test-model")],
        SetModel=lambda name: True,
    )
    return AppRuntime(
        settings_store=settings_store,
        chat_store=chat_store,
        tool_handle=ToolHandle(),
        provider=provider,
        stt=DisabledSTT(),
        tts=DisabledTTS(),
        agent_factory=lambda _settings: TimeoutAgent(),
        attachment_store=AttachmentStore(tmp_path / "attachments"),
        audio_enabled=False,
        interaction_broker=InteractionBroker(),
    )


def test_cli_timeout_returns_to_prompt_and_persists_stopped(
    tmp_path, monkeypatch, capsys
):
    runtime = make_cli_runtime(tmp_path)

    inputs = iter(["pierwsze", "drugie", "exit"])

    def fake_input(_prompt=""):
        try:
            return next(inputs)
        except StopIteration as exc:
            raise EOFError from exc

    monkeypatch.setattr("builtins.input", fake_input)
    assert run_cli(runtime) == 0

    chats = runtime.chat_store.list()
    messages = runtime.chat_store.get(chats[0]["id"])["messages"]
    assistants = [m for m in messages if m["role"] == "assistant"]
    assert assistants[0]["content"].endswith("<stopped/>")
    assert assistants[-1]["content"] == "OK"


# --------------------------------------------------------------- load_history
def test_load_history_strips_interrupted_marker():
    tools = ToolHandle()
    agent, _ = build_agent(tools)

    agent.load_history(
        [
            {"role": "user", "content": "Pytanie"},
            {"role": "assistant", "content": "Część\n<stopped/>"},
            {"role": "assistant", "content": "<stopped/>"},
        ]
    )

    contents = [
        message["content"] for message in agent.flow.context
        if message.get("role") == "assistant"
    ]
    assert contents == ["Część"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
