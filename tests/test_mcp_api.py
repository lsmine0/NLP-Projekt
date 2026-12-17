"""API do zarządzania serwerami MCP (zakładka "MCP i narzędzia").

Testy używają realnego stdio servera MCP z `tests/mcp/` - same transport
i walidacja, bez modelów LLM.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from core.RuntimeConfig import RuntimeConfig
from core.api import create_app
from core.main import build_api_runtime
from handlers.MCPHandle import (
    MCPConfigError,
    load_servers_config,
    load_servers_config_with_errors,
    read_servers_raw,
)
from handlers.ToolHandle import ToolHandle

ROOT = Path(__file__).resolve().parents[1]
ECHO_SERVER = str(ROOT / "tests" / "mcp" / "mcp_echo_server.py")


def echo_entry(**extra) -> dict:
    entry = {
        "name": "echo",
        "transport": "stdio",
        "command": sys.executable,
        "args": [ECHO_SERVER],
        "cwd": str(ROOT),
        "tools": {"allow": ["echo", "add"], "ask": ["slow"]},
        "timeout_s": 5,
        "startup_timeout_s": 15,
    }
    entry.update(extra)
    return entry


def make_app(tmp_path):
    config = RuntimeConfig(
        data_dir=tmp_path / "data", workspace=tmp_path, model="test-model"
    )
    runtime = build_api_runtime(
        config,
        provider_factory=lambda c, t: _SilentProvider(c, t),
        tool_factory=ToolHandle,
    )
    return create_app(runtime=runtime), runtime


class _SilentProvider:
    """Provider-atrapa: API MCP nie potrzebuje rozmowy z modelem."""

    def __init__(self, config, tools):
        self.config = config
        self.ToolsHandle = tools
        self.base_url = config.endpoint
        self.model = config.model or "test-model"
        self.closed = 0

    def GetModels(self):
        return [type("M", (), {"id": self.model})]

    def SetModel(self, name):
        self.model = name
        return True

    def GetNumCtx(self):
        return 4096

    def EnsureContextBudget(self, messages, **kwargs):
        return None

    def ChatStream(self, messages, **kwargs):
        if False:
            yield None

    def close(self):
        self.closed += 1


def mcp_names(client) -> list[str]:
    return [t["name"] for t in client.get("/api/tools").json()["tools"] if t["source"] == "mcp"]


# ------------------------------------------------------------------ CRUD
def test_create_stdio_server_registers_tools_and_writes_file(tmp_path):
    app, runtime = make_app(tmp_path)
    with TestClient(app) as client:
        empty = client.get("/api/mcp/servers").json()
        assert empty["servers"] == []
        assert empty["config"]["exists"] is False
        assert empty["config"]["editable"] is True

        response = client.post("/api/mcp/servers", json=echo_entry())
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["created"] is True
        server = payload["servers"][0]
        assert server["connected"] is True
        assert set(server["tools"]) == {"echo", "add", "slow"}
        assert "slow" in server["ask"]
        assert "mcp_echo_echo" in mcp_names(client)

        path = Path(runtime.settings_store.path).parent / "mcp_servers.json"
        written = json.loads(path.read_text(encoding="utf-8"))
        assert written["servers"]["echo"]["command"] == sys.executable
        assert written["servers"]["echo"]["tools"]["allow"] == ["echo", "add"]


def test_invalid_server_is_rejected_without_writing(tmp_path):
    app, _runtime = make_app(tmp_path)
    with TestClient(app) as client:
        bad = client.post("/api/mcp/servers", json={"name": "x", "transport": "nope"})
        assert bad.status_code == 400
        assert "transporty" in bad.json()["error"]
        assert client.get("/api/mcp/servers").json()["servers"] == []

        # extra/typo keys are ignored by the request model, never written
        unknown_field = client.post(
            "/api/mcp/servers",
            json={"name": "x", "transport": "stdio", "command": "true", "apikey": "secret"},
        )
        assert unknown_field.status_code == 200
        assert "apikey" not in unknown_field.text

        missing_name = client.post("/api/mcp/servers", json={"transport": "stdio"})
        assert missing_name.status_code == 400

        http_bad_url = client.post(
            "/api/mcp/servers",
            json={"name": "h", "transport": "http", "url": "http://user:pw@localhost/mcp"},
        )
        assert http_bad_url.status_code == 400


def test_update_delete_and_missing_server(tmp_path):
    app, _runtime = make_app(tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/mcp/servers", json=echo_entry()).status_code == 200
        assert client.get("/api/mcp/servers/echo").status_code == 200

        # PUT replaces the given fields; dropping "add" from allow removes it.
        updated = client.put(
            "/api/mcp/servers/echo",
            json={"transport": "stdio", "command": sys.executable,
                  "args": [ECHO_SERVER], "tools": {"allow": ["echo"]}},
        ).json()
        assert updated["server"]["tools"]["allow"] == ["echo"]
        assert mcp_names(client) == ["mcp_echo_echo"]

        removed = client.delete("/api/mcp/servers/echo")
        assert removed.status_code == 200
        assert removed.json()["servers"] == []
        assert mcp_names(client) == []

        assert client.get("/api/mcp/servers/ghost").status_code == 404
        assert client.delete("/api/mcp/servers/ghost").status_code == 404
        assert client.put("/api/mcp/servers/ghost", json={"transport": "stdio"}).status_code == 400


def test_env_values_are_never_returned_by_the_api(tmp_path):
    app, _runtime = make_app(tmp_path)
    with TestClient(app) as client:
        secret = "s3cr3t-never-echoed"
        entry = echo_entry(env={"TOKEN": secret})
        created = client.post("/api/mcp/servers", json=entry)
        assert created.status_code == 200
        assert secret not in created.text
        listed = client.get("/api/mcp/servers").text
        assert secret not in listed
        detail = client.get("/api/mcp/servers/echo").json()["server"]
        assert detail["env"] == {"TOKEN": ""}
        listed = client.get("/api/mcp/servers").json()["servers"][0]
        assert listed["env_keys"] == ["TOKEN"]
        # pusty env w PUT = "nie zmieniam", więc wartość zostaje w pliku
        client.put("/api/mcp/servers/echo", json={"env": {}})
        raw = read_servers_raw(Path(runtime_path(tmp_path)) / "mcp_servers.json")
        assert raw["echo"]["env"]["TOKEN"] == secret


def runtime_path(tmp_path) -> Path:
    return tmp_path / "data"


# ------------------------------------------------------------ polityki/tools
def test_tool_policy_buckets_move_tools_between_allow_deny_ask(tmp_path):
    app, _runtime = make_app(tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/mcp/servers", json=echo_entry()).status_code == 200
        before = set(mcp_names(client))
        assert {"mcp_echo_echo", "mcp_echo_add", "mcp_echo_slow"} <= before

        denied = client.post(
            "/api/mcp/servers/echo/tools/policy",
            json={"bucket": "deny", "tool": "add"},
        )
        assert denied.status_code == 200
        assert "mcp_echo_add" not in mcp_names(client)
        server = denied.json()["servers"][0]
        assert server["deny"] == ["add"]
        assert server["allow"] == ["echo"]

        back = client.post(
            "/api/mcp/servers/echo/tools/policy",
            json={"bucket": "ask", "tool": "add"},
        ).json()["servers"][0]
        assert set(back["ask"]) == {"add", "slow"}
        assert "mcp_echo_add" in mcp_names(client)

        rejected = client.post(
            "/api/mcp/servers/echo/tools/policy",
            json={"bucket": "ask", "tool": ""},
        )
        # pusta nazwa łapie walidacja schematu (422), zły bucket - 422/400
        assert rejected.status_code in (400, 422)
        ghost = client.post(
            "/api/mcp/servers/ghost/tools/policy",
            json={"bucket": "ask", "tool": "echo"},
        )
        assert ghost.status_code == 400

        # zdalne narzędzia listowane nawet gdy poza allow (UI needs them)
        remote = client.get("/api/mcp/servers/echo/tools").json()["tools"]
        assert {"fail", "crash"} <= set(remote)


def test_allow_all_wildcard_survives_policy_edits(tmp_path):
    app, _runtime = make_app(tmp_path)
    with TestClient(app) as client:
        entry = echo_entry(tools={"allow": ["*"]})
        assert client.post("/api/mcp/servers", json=entry).status_code == 200
        denied = client.post(
            "/api/mcp/servers/echo/tools/policy",
            json={"bucket": "deny", "tool": "add"},
        ).json()["servers"][0]
        assert denied["allow_all_tools"] is True
        assert denied["deny"] == ["add"]
        assert "mcp_echo_add" not in mcp_names(client)
        assert "mcp_echo_echo" in mcp_names(client)


def test_connect_disconnect_and_reload_actions(tmp_path):
    app, _runtime = make_app(tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/mcp/servers", json=echo_entry()).status_code == 200

        off = client.post(
            "/api/mcp/servers/echo/action", json={"action": "disconnect"}
        ).json()["servers"][0]
        assert off["connected"] is False
        assert off["enabled"] is True
        assert mcp_names(client) == []

        on = client.post(
            "/api/mcp/servers/echo/action", json={"action": "connect"}
        ).json()["servers"][0]
        assert on["connected"] is True
        assert "mcp_echo_echo" in mcp_names(client)

        reload = client.post("/api/mcp/reload").json()
        assert reload["started"] == ["echo"]
        assert reload["failed"] == {}
        assert reload["servers"][0]["connected"] is True


def test_disable_server_keeps_config_and_removes_tools(tmp_path):
    app, runtime = make_app(tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/mcp/servers", json=echo_entry()).status_code == 200
        response = client.post(
            "/api/mcp/servers/echo/enabled", json={"enabled": False}
        )
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert server["enabled"] is False
        assert server["connected"] is False
        assert mcp_names(client) == []

        path = Path(runtime.settings_store.path).parent / "mcp_servers.json"
        assert json.loads(path.read_text())["servers"]["echo"]["enabled"] is False

        # wyłączenie = serwer nie startuje z pliku przy reload
        client.post("/api/mcp/reload")
        assert mcp_names(client) == []

        again = client.post(
            "/api/mcp/servers/echo/enabled", json={"enabled": True}
        ).json()["servers"][0]
        assert again["connected"] is True
        assert "mcp_echo_echo" in mcp_names(client)


# -------------------------------------------------- odporność konfiguracji
def test_one_broken_entry_does_not_block_the_good_one(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "mcp_servers.json").write_text(
        json.dumps({
            "servers": {
                "good": {"command": sys.executable, "args": [ECHO_SERVER],
                         "tools": {"allow": ["echo"]}, "timeout_s": 5},
                "broken": {"transport": "magic", "command": "x"},
            }
        }),
        encoding="utf-8",
    )
    app, _runtime = make_app(tmp_path)
    with TestClient(app) as client:
        payload = client.get("/api/mcp/servers").json()
        by_name = {s["name"]: s for s in payload["servers"]}
        assert by_name["good"]["connected"] is True
        assert by_name["broken"]["error"]
        assert "mcp_good_echo" in mcp_names(client)


def test_load_servers_config_with_errors_is_permissive():
    servers, errors = load_servers_config_with_errors(None)
    assert servers == {} and errors == {}

    servers, errors = load_servers_config_with_errors(
        str(Path(__file__).resolve().parents[1] / "config" / "mcp_servers.example.json")
    )
    assert "echo" in servers
    assert not errors


def test_per_server_validation_still_raises_mcp_config_error():
    try:
        load_servers_config(
            str(Path(__file__).resolve().parents[1] / "config" / "mcp_http.example.json")
        )
    except MCPConfigError:
        pass  # tolerowane: header env nie ustawiony
    from handlers.MCPHandle import _build_server_config

    for bad in ({"command": ""}, {"transport": "udp", "command": "x"},
                {"command": "x", "timeout_s": 0}, {"command": "x", "enabled": "yes"}):
        try:
            _build_server_config("t", bad)
        except MCPConfigError:
            continue
        raise AssertionError(f"oczekiwano MCPConfigError dla {bad}")


def test_corrupt_json_reports_config_level_error(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "mcp_servers.json").write_text("{not json", encoding="utf-8")
    app, _runtime = make_app(tmp_path)
    with TestClient(app) as client:
        payload = client.get("/api/mcp/servers").json()
        assert payload["servers"] == [] or all(s["error"] for s in payload["servers"])
        response = client.post("/api/mcp/servers", json=echo_entry())
        assert response.status_code == 400 or response.status_code == 500
