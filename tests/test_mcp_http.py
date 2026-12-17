"""Real loopback HTTP transport + scripted model; no remote account/LLM needed."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from unittest.mock import Mock

import httpx
import pytest

from handlers.MCPHandle import MCPConfigError, MCPHandle, load_servers_config
from handlers.MCPRuntime import MCPConnectionError, HTTPServerParameters
from handlers.ToolHandle import ToolHandle

ROOT = Path(__file__).resolve().parents[1]


def write_config(tmp_path, server=None, extra=None):
    servers = {"web": server or {"transport": "http", "url": "http://127.0.0.1:8765/mcp", "tools": {"allow": ["echo", "add"]}}}
    servers.update(extra or {})
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"servers": servers}), encoding="utf-8")
    return path


@pytest.fixture
def http_server(tmp_path):
    processes = []

    def start(*, auth=None, json_response=False, port=None):
        if port is None:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
        env = dict(os.environ, MCP_TEST_COUNTER=str(tmp_path / "counter"))
        env.pop("MCP_DEMO_AUTH", None)
        if auth:
            env["MCP_DEMO_AUTH"] = auth
        command = [sys.executable, str(ROOT / "tests/mcp/mcp_http_server.py"), "--port", str(port)]
        if json_response:
            command.append("--json-response")
        log = (tmp_path / f"server-{len(processes)}.log").open("w")
        process = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        processes.append((process, log))
        url = f"http://127.0.0.1:{port}/mcp"
        deadline = time.monotonic() + 10
        with httpx.Client(trust_env=False, timeout=.3) as client:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail("Local MCP server exited during startup")
                try:
                    client.get(url)
                    return url, process, port
                except httpx.TransportError:
                    time.sleep(.03)
        pytest.fail("Local MCP server startup timed out")

    yield start
    for process, log in processes:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        log.close()


def handle_for(tmp_path, url, *, extra=None, **options):
    config = {"transport": "http", "url": url, "timeout_s": 2, "startup_timeout_s": 4,
              "tools": {"allow": ["echo", "add", "slow", "record_and_disconnect"]}}
    config.update(options)
    tools = ToolHandle()
    handle = MCPHandle(write_config(tmp_path, config, extra), tools)
    tools.configure_security(risk_policies={"external": "allow"})
    handle.start()
    return handle, tools


def execute(tools, name="echo", args=None):
    return json.loads(tools.execute_tool(f"mcp_web_{name}", args if args is not None else {"text": "próba HTTP"}))


@pytest.mark.parametrize("transport", ["http", "streamable-http"])
def test_http_config_does_not_require_command(tmp_path, transport):
    cfg = load_servers_config(write_config(tmp_path, {"transport": transport, "url": "http://localhost:8765/mcp"}))["web"]
    assert cfg.transport == "http"
    assert cfg.command == ""


@pytest.mark.parametrize("url", ["file:///tmp/mcp", "http://user:secret@localhost/mcp", "http://localhost/mcp?token=secret", "http://localhost/mcp#x", "http://localhost:bad/mcp", "http://local host/mcp", None])
def test_invalid_http_url(tmp_path, url):
    with pytest.raises(MCPConfigError):
        load_servers_config(write_config(tmp_path, {"transport": "http", "url": url}))


@pytest.mark.parametrize("field,value", [("timeout_s", float("nan")), ("startup_timeout_s", float("inf")), ("timeout_s", -1), ("transport", "sse")])
def test_invalid_transport_and_timeouts(tmp_path, field, value):
    config = {"transport": "http", "url": "http://localhost/mcp", field: value}
    with pytest.raises(MCPConfigError):
        load_servers_config(write_config(tmp_path, config))


def test_credentials_from_environment_not_repr(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_HTTP_AUTH", "Bearer fake-secret")
    config = {"transport": "http", "url": "https://example.test/mcp", "headers_env": {"Authorization": "TEST_HTTP_AUTH"}}
    cfg = load_servers_config(write_config(tmp_path, config))["web"]
    assert cfg.headers == {"Authorization": "Bearer fake-secret"}
    assert "fake-secret" not in repr(cfg)
    assert "fake-secret" not in repr(HTTPServerParameters(cfg.url, cfg.headers))
    monkeypatch.delenv("TEST_HTTP_AUTH")
    with pytest.raises(MCPConfigError, match="TEST_HTTP_AUTH"):
        load_servers_config(write_config(tmp_path, config))


@pytest.mark.parametrize("mapping", [{"Host": "TEST_HTTP_AUTH"}, {"Bad\nHeader": "TEST_HTTP_AUTH"}, {"Authorization": "bad-variable"}])
def test_invalid_header_mapping(tmp_path, mapping):
    with pytest.raises(MCPConfigError):
        load_servers_config(write_config(tmp_path, {"transport": "http", "url": "http://localhost/mcp", "headers_env": mapping}))


@pytest.mark.parametrize("json_response", [False, True])
def test_real_http_handshake_tools_results_and_cleanup(tmp_path, http_server, json_response):
    url, _, _ = http_server(json_response=json_response)
    handle, tools = handle_for(tmp_path, url)
    try:
        assert handle.status()[0]["connected"]
        assert handle.status()[0]["transport"] == "http"
        result = execute(tools)
        assert result["success"] and "próba HTTP" in json.dumps(result, ensure_ascii=False)
        result = execute(tools, "add", {"a": 19, "b": 23})
        assert result["success"] and "42" in json.dumps(result)
    finally:
        handle.close()
    assert not handle._runtime._thread.is_alive()
    assert not any(t["function"]["name"].startswith("mcp_web_") for t in tools.get_tools_list())


def test_mixed_stdio_http_and_allowlist(tmp_path, http_server):
    url, _, _ = http_server()
    extra = {"local": {"command": sys.executable, "args": [str(ROOT / "tests/mcp/mcp_echo_server.py")], "tools": {"allow": ["echo"]}}}
    handle, tools = handle_for(tmp_path, url, extra=extra, tools={"allow": ["echo"], "deny": ["add"]})
    try:
        assert all(server["connected"] for server in handle.status())
        assert execute(tools)["success"]
        assert not execute(tools, "add", {"a": 1, "b": 2})["success"]
        assert json.loads(tools.execute_tool("mcp_local_echo", {"text": "stdio"}))["success"]
    finally:
        handle.close()


def test_real_authorization_and_rejected_connection(tmp_path, http_server, monkeypatch, capsys):
    secret = "Bearer fake-private-token"
    url, _, _ = http_server(auth=secret)
    monkeypatch.setenv("TEST_HTTP_AUTH", secret)
    handle, tools = handle_for(tmp_path, url, headers_env={"Authorization": "TEST_HTTP_AUTH"})
    try:
        assert execute(tools)["success"]
    finally:
        handle.close()
    bad, tools = handle_for(tmp_path, url)
    try:
        assert not bad.status()[0]["connected"]
        assert not execute(tools)["success"]
    finally:
        bad.close()
    assert secret not in capsys.readouterr().out


def test_timeout_does_not_repeat_and_next_call_works(tmp_path, http_server):
    url, _, _ = http_server()
    handle, tools = handle_for(tmp_path, url, timeout_s=.2)
    try:
        result = execute(tools, "slow", {"seconds": 1})
        assert not result["success"] and "limit czasu" in json.dumps(result)
        assert execute(tools)["success"]
    finally:
        handle.close()


def test_disconnect_after_write_is_not_replayed(tmp_path, http_server):
    url, process, port = http_server()
    handle, tools = handle_for(tmp_path, url)
    try:
        result = execute(tools, "record_and_disconnect", {})
        assert not result["success"]
        process.wait(timeout=5)
        assert (tmp_path / "counter").read_text().splitlines() == ["executed"]
        http_server(port=port)
        result = execute(tools)
        assert result["success"], result  # new request may reconnect
        assert (tmp_path / "counter").read_text().splitlines() == ["executed"]
    finally:
        handle.close()


def test_connection_error_never_retries_current_request(tmp_path):
    handle = MCPHandle(write_config(tmp_path), ToolHandle())
    handle._servers = load_servers_config(handle.config_path)
    handle._runtime = Mock()
    handle._runtime.is_alive.return_value = True
    handle._runtime.call_tool.side_effect = MCPConnectionError("connection lost after write")
    with pytest.raises(MCPConnectionError):
        handle.call_tool("web", "echo", {"text": "x"})
    assert handle._runtime.call_tool.call_count == 1
    handle._runtime.restart.assert_not_called()


@pytest.mark.parametrize("decision,success", [("allow_once", True), ("deny", False)])
def test_agentflow_approval_with_real_http(tmp_path, http_server, decision, success):
    from core.Interactions import InteractionBroker
    from test_agent_approvals import make_agent, delta, fragment, answer

    url, _, _ = http_server()
    handle, tools = handle_for(tmp_path, url)
    tools.configure_security(risk_policies={"external": "ask"})
    broker = InteractionBroker(timeout=5)
    agent = make_agent(tmp_path, tools, [[delta(fragments=[fragment("http1", "mcp_web_echo", {"text": "HTTP przez agenta"})])], answer("Koniec.")], broker)
    try:
        events = []
        for event in agent.stream("Sprawdź HTTP"):
            events.append(event)
            if event["type"] == "approval_required":
                assert broker.resolve_approval(event["id"], decision).ok
        assert sum(e["type"] == "approval_required" for e in events) == 1
        messages = [m for m in agent.flow.context if m.get("role") == "tool"]
        result = json.loads(messages[-1]["content"])
        assert result["success"] is success
    finally:
        broker.close()
        handle.close()


def test_api_runtime_loads_explicit_http_config_and_closes(tmp_path, http_server):
    from core.RuntimeConfig import RuntimeConfig
    from core.main import build_api_runtime
    from test_headless_api import FakeProvider

    url, _, _ = http_server()
    path = write_config(tmp_path, {"transport": "http", "url": url, "tools": {"allow": ["echo"]}})
    config = RuntimeConfig.from_env(environ={"NLP_MCP_CONFIG": str(path), "CHAT_DATA_DIR": str(tmp_path / "data")})
    assert config.mcp_config == path
    runtime = build_api_runtime(config, provider_factory=FakeProvider, tool_factory=ToolHandle)
    try:
        assert len(runtime.mcp_clients) == 1
        runtime.tool_handle.configure_security(risk_policies={"external": "allow"})
        assert execute(runtime.tool_handle)["success"]
    finally:
        runtime.close()
    assert not runtime.mcp_clients
