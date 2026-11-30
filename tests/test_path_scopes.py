"""Odczyt poza workspace i zarządzanie katalogami zapisu."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.RuntimeConfig import RuntimeConfig
from core.api import create_app
from core.main import build_api_runtime
from tools.ToolBuilder import build_tools


def make_tools(tmp_path, *, policy="ask", extra=()):
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return build_tools(
        math=False,
        web=False,
        code=False,
        images=False,
        interactions=False,
        meta=False,
        workspace_dir=workspace,
        allowed_dirs=[workspace, *extra],
        outside_read_policy=policy,
    ), workspace


def test_read_outside_workspace_requires_approval(tmp_path):
    tools, workspace = make_tools(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "notatka.txt"
    target.write_text("tajna notatka", encoding="utf-8")

    prepared = tools.prepare_tool_call("read_file", {"path": str(target)})

    assert prepared.denial is None
    assert prepared.policy == "ask"
    assert prepared.requires_approval is True
    result = tools.execute_prepared(prepared)
    assert "tajna notatka" in result


def test_read_outside_workspace_can_be_allowed_or_denied(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "notatka.txt"
    target.write_text("x", encoding="utf-8")

    allowed, _ = make_tools(tmp_path / "allowed", policy="allow")
    prepared = allowed.prepare_tool_call("read_file", {"path": str(target)})
    assert prepared.denial is None
    assert prepared.requires_approval is False
    assert prepared.policy == "allow"

    denied, _ = make_tools(tmp_path / "denied", policy="deny")
    prepared = denied.prepare_tool_call("read_file", {"path": str(target)})
    assert prepared.denial["code"] == "outside_read_denied"


def test_write_outside_allowed_directories_is_denied(tmp_path):
    tools, workspace = make_tools(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()

    prepared = tools.prepare_tool_call(
        "write_file", {"path": str(outside / "x.txt"), "content": "x"}
    )
    assert prepared.denial["code"] == "path_outside_allowed"

    extra = tmp_path / "extra"
    extra.mkdir()
    allowed, _ = make_tools(tmp_path / "with-extra", extra=[extra])
    prepared = allowed.prepare_tool_call(
        "write_file", {"path": str(extra / "x.txt"), "content": "x"}
    )
    assert prepared.denial is None


def test_edit_file_can_write_in_added_directory(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    extra = tmp_path / "extra"
    extra.mkdir()
    tools = build_tools(
        files=False,
        math=False,
        web=False,
        images=False,
        interactions=False,
        meta=False,
        workspace_dir=workspace,
        allowed_dirs=[workspace, extra],
        outside_read_policy="ask",
    )

    prepared = tools.prepare_tool_call(
        "edit_file", {"path": str(extra / "script.py"), "replacement": "X = 1\n"}
    )
    assert prepared.denial is None
    result = json.loads(tools.execute_prepared(prepared))
    assert result["success"] is True
    assert (extra / "script.py").read_text(encoding="utf-8") == "X = 1\n"


def test_move_file_can_read_source_outside_but_writes_only_inside(tmp_path):
    tools, workspace = make_tools(tmp_path, policy="deny")
    outside = tmp_path / "outside"
    outside.mkdir()
    source = outside / "source.txt"
    source.write_text("x", encoding="utf-8")

    prepared = tools.prepare_tool_call(
        "move_file",
        {"source": str(source), "destination": str(workspace / "moved.txt")},
    )
    assert prepared.denial["code"] == "outside_read_denied"

    ask_tools, ask_workspace = make_tools(tmp_path / "ask", policy="ask")
    prepared = ask_tools.prepare_tool_call(
        "move_file",
        {"source": str(source), "destination": str(ask_workspace / "moved.txt")},
    )
    assert prepared.denial is None
    assert prepared.requires_approval is True


def test_protected_app_data_cannot_be_read_even_when_outside_reads_allowed(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    protected = workspace / "settings.json"
    protected.write_text("secret", encoding="utf-8")
    tools = build_tools(
        math=False,
        web=False,
        code=False,
        images=False,
        interactions=False,
        meta=False,
        workspace_dir=workspace,
        allowed_dirs=[workspace],
        protected_paths=[protected],
        outside_read_policy="allow",
    )

    prepared = tools.prepare_tool_call("read_file", {"path": str(protected)})
    assert prepared.denial["code"] == "protected_path"


def test_runtime_config_merges_allowed_directories_and_read_policy(tmp_path):
    extra = tmp_path / "extra"
    extra.mkdir()
    settings = {
        "allowed_directories": [str(extra)],
        "outside_read_policy": "allow",
    }
    config = RuntimeConfig.from_env(
        settings=settings,
        environ={
            "NLP_ENDPOINT": "http://127.0.0.1:11434/v1",
            "NLP_WORKSPACE": str(tmp_path),
            "CHAT_DATA_DIR": str(tmp_path / "data"),
        },
    )
    assert extra.resolve() in config.allowed_directories
    assert config.outside_read_policy == "allow"

    config = RuntimeConfig.from_env(
        settings=settings,
        environ={
            "NLP_ENDPOINT": "http://127.0.0.1:11434/v1",
            "NLP_WORKSPACE": str(tmp_path),
            "NLP_ALLOWED_DIRS": str(tmp_path / "env-extra"),
            "NLP_OUTSIDE_READ_POLICY": "deny",
            "CHAT_DATA_DIR": str(tmp_path / "data"),
        },
    )
    assert (tmp_path / "env-extra").resolve() in config.allowed_directories
    assert extra.resolve() not in config.allowed_directories
    assert config.outside_read_policy == "deny"


def test_settings_update_applies_directories_to_live_tool_handle(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    extra = tmp_path / "extra"
    extra.mkdir()
    config = RuntimeConfig(
        endpoint="http://127.0.0.1:11434/v1",
        model="test-model",
        data_dir=tmp_path / "data",
        workspace=workspace,
        outside_read_policy="deny",
    )

    class Provider:
        def __init__(self):
            self.model = "test-model"
            self.ToolsHandle = None

        def close(self):
            return None

    def tool_factory():
        return build_tools(
            math=False,
            web=False,
            code=False,
            images=False,
            interactions=False,
            meta=False,
            workspace_dir=workspace,
            allowed_dirs=[workspace],
            outside_read_policy="deny",
        )

    app = create_app(
        runtime_factory=lambda: build_api_runtime(
            config,
            provider_factory=lambda cfg, tools: Provider(),
            tool_factory=tool_factory,
        )
    )
    with TestClient(app) as client:
        response = client.put(
            "/api/settings",
            json={
                "allowed_directories": [str(extra)],
                "outside_read_policy": "allow",
            },
        )
        assert response.status_code == 200, response.text
        tools = app.state.api.runtime.tool_handle
        assert extra.resolve() in tools.allowed_directories
        assert tools.outside_read_policy == "allow"

        data = client.get("/api/tools").json()
        assert str(extra.resolve()) in data["allowed_directories"]
        assert data["outside_read_policy"] == "allow"

        prepared = tools.prepare_tool_call(
            "write_file", {"path": str(extra / "x.txt"), "content": "x"}
        )
        assert prepared.denial is None


def test_settings_reject_directory_changes_when_env_owns_the_list(tmp_path, monkeypatch):
    monkeypatch.setenv("NLP_ALLOWED_DIRS", str(tmp_path))
    extra = tmp_path / "extra"
    extra.mkdir()
    config = RuntimeConfig(
        endpoint="http://127.0.0.1:11434/v1",
        model="test-model",
        data_dir=tmp_path / "data",
        workspace=tmp_path,
    )

    class Provider:
        model = "test-model"

        def close(self):
            return None

    app = create_app(
        runtime_factory=lambda: build_api_runtime(
            config,
            provider_factory=lambda cfg, tools: Provider(),
            tool_factory=lambda: build_tools(
                math=False, web=False, code=False, images=False,
                interactions=False, meta=False, workspace_dir=tmp_path,
                allowed_dirs=[tmp_path], outside_read_policy="ask",
            ),
        )
    )
    with TestClient(app) as client:
        response = client.put(
            "/api/settings", json={"allowed_directories": [str(extra)]}
        )
        assert response.status_code == 400
        assert "NLP_ALLOWED_DIRS" in response.json()["error"]
