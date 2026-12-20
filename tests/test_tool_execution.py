import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
import requests

from core.AgentFlow import AgentFlow
from tools.ToolBuilder import build_tools

ALLOW_RISK = {
    "read": "allow",
    "write": "allow",
    "destructive": "allow",
    "external": "allow",
}


def execute(tools, name, **arguments):
    result = json.loads(tools.execute_tool(name, arguments))
    assert result.keys() == {"success", "error", "result"}
    assert result["success"], result["error"]
    assert result["error"] is None
    return result["result"]


def test_file_tools(tmp_path):
    tools = build_tools(math=False, web=False, risk_policies=ALLOW_RISK)
    source = str(tmp_path / "notatka.txt")
    destination = str(tmp_path / "przeniesiona.txt")
    directory = str(tmp_path)

    assert execute(tools, "create_file", path=source, content="pierwsza treść")["path"] == source
    assert execute(tools, "read_file", path=source)["content"] == "pierwsza treść"
    execute(tools, "write_file", path=source, content="druga treść")
    assert execute(tools, "search_in_files", path=directory, text="druga")["matches"][0]["line"] == "druga treść"
    assert execute(tools, "list_directory", path=directory)["entries"][0]["name"] == "notatka.txt"
    assert execute(tools, "get_file_info", path=source)["is_file"]
    assert execute(tools, "find_files", path=directory)["files"][0]["name"] == "notatka.txt"
    execute(tools, "move_file", source=source, destination=destination)
    assert Path(destination).read_text(encoding="utf-8") == "druga treść"
    execute(tools, "delete_file", path=destination)
    assert not Path(destination).exists()

    failure = json.loads(tools.execute_tool("read_file", {"path": destination}))
    assert failure["success"] is False
    assert "not found" in failure["error"]
    assert failure["result"] is None


def test_search_in_files_defaults_to_workspace_and_respects_protected_paths(tmp_path):
    workspace = tmp_path / "NLP-Projekt"
    tests_dir = workspace / "tests"
    tests_dir.mkdir(parents=True)
    match_file = tests_dir / "test_search.py"
    match_file.write_text("needle in the project\n", encoding="utf-8")
    chat_history = workspace / "data" / "chats" / "session.json"
    chat_history.parent.mkdir(parents=True)
    chat_history.write_text("needle in an old conversation\n", encoding="utf-8")
    protected_file = workspace / "private.json"
    protected_file.write_text("needle in protected data\n", encoding="utf-8")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "outside.txt").write_text(
        "needle outside the project\n",
        encoding="utf-8",
    )

    tools = build_tools(
        math=False,
        web=False,
        code=False,
        images=False,
        interactions=False,
        peripherals=False,
        workspace_dir=workspace,
        protected_paths=[protected_file],
        risk_policies=ALLOW_RISK,
        outside_read_policy="allow",
    )

    result = execute(tools, "search_in_files", text="needle")
    assert [match["path"] for match in result["matches"]] == [
        str(match_file.resolve())
    ]

    scoped_result = execute(
        tools,
        "search_in_files",
        path="tests",
        text="needle",
    )
    assert [match["path"] for match in scoped_result["matches"]] == [
        str(match_file.resolve())
    ]

    failure = json.loads(tools.execute_tool(
        "search_in_files",
        {"path": str(outside_dir), "text": "needle"},
    ))
    assert failure["success"] is False
    assert "zgody" in failure["error"]


def test_outside_search_respects_deny_and_protected_subdirectories(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    visible = outside / "visible.txt"
    visible.write_text("needle visible", encoding="utf-8")
    protected = outside / "private"
    protected.mkdir()
    (protected / "secret.txt").write_text("needle secret", encoding="utf-8")
    options = dict(
        workspace_dir=workspace, protected_paths=[protected],
        math=False, web=False, code=False, images=False,
        interactions=False, peripherals=False,
    )
    args = {"path": str(outside), "text": "needle"}
    denied = build_tools(outside_read_policy="deny", **options)
    assert denied.prepare_tool_call("search_in_files", args).denial["code"] == "outside_read_denied"
    tool_denied = build_tools(
        outside_read_policy="allow", policy_overrides={"search_in_files": "deny"}, **options
    )
    assert tool_denied.prepare_tool_call("search_in_files", args).denial["code"] == "policy_denied"
    tools = build_tools(outside_read_policy="allow", **options)
    prepared = tools.prepare_tool_call("search_in_files", args)
    assert prepared.requires_approval and prepared.approval_once_only
    result = json.loads(tools.execute_prepared(prepared))
    assert [match["path"] for match in result["result"]["matches"]] == [str(visible.resolve())]
    assert result["result"]["skipped_files_count"] >= 1


@pytest.mark.parametrize(("name", "arguments", "field", "expected"), [
    ("calculate_expression", {"expression": "2 + 3"}, "result", "5"),
    ("solve_equation", {"equation": "x = 2"}, "solutions", ["2"]),
    ("differentiate_expression", {"expression": "x**2"}, "result", "2*x"),
    ("integrate_expression", {"expression": "2*x"}, "result", "x**2"),
    ("calculate_limit", {"expression": "sin(x)/x"}, "result", "1"),
])
def test_math_tools(name, arguments, field, expected):
    tools = build_tools(files=False, web=False)
    assert execute(tools, name, **arguments)[field] == expected


def test_web_tools():
    tools = build_tools(files=False, math=False, risk_policies=ALLOW_RISK)
    url = "https://example.com"
    with patch("tools.WebSearchTools.DDGS") as search:
        search.return_value.text.return_value = [{"title": "Przykład", "href": url}]
        assert url in execute(tools, "search_web", query="przykład")

    response = MagicMock()
    response.__enter__.return_value = response
    response.headers = {"Content-Type": "text/html; charset=utf-8"}
    response.encoding = "utf-8"
    response.iter_content.return_value = [b"<article><p>Przykladowa tresc</p></article>"]
    with patch("tools.WebSearchTools.requests.get", return_value=response):
        assert "Przykladowa tresc" in execute(tools, "fetch_webpage_content", url=url)
    with patch("tools.WebSearchTools.requests.get", side_effect=requests.exceptions.Timeout):
        failure = json.loads(tools.execute_tool("fetch_webpage_content", {"url": url}))
    assert failure["success"] is False
    assert "timeout" in failure["error"]
    assert failure["result"] is None


def test_builder_and_shared_registry():
    # Rejestr bez grup narzędzi: zostaje tylko meta-narzędzie list_tools.
    introspection_only = build_tools(
        files=False, math=False, web=False, code=False,
        images=False, interactions=False, peripherals=False,
    )
    assert [t["function"]["name"] for t in introspection_only.get_tools_list()] == [
        "list_tools"
    ]
    assert build_tools(
        files=False, math=False, web=False, code=False,
        images=False, interactions=False, meta=False, peripherals=False,
    ).get_tools_list() == []
    # 19 bazowych + 2 obrazowe (#51) + ask_user + list_tools (introspekcja).
    assert len(build_tools().get_tools_list()) == 34
    tools = build_tools(files=False, web=False)
    flow = AgentFlow(tool_handle=tools)
    assert flow.ollama.ToolsHandle is flow.tools is tools
    for name, arguments in [
        ("read_file", {"path": "notatka.txt"}),
        ("calculate_expression", {}),
        ("calculate_expression", {"expression": "invalid()"}),
    ]:
        failure = json.loads(tools.execute_tool(name, arguments))
        assert failure.keys() == {"success", "error", "result"}
        assert failure["success"] is False
        assert failure["error"]
        assert failure["result"] is None or failure["result"].get("denied") is True


@pytest.mark.skipif(not os.environ.get("OLLAMA_TEST_MODEL"), reason="Ustaw OLLAMA_TEST_MODEL.")
@pytest.mark.parametrize("stream", [False, True])
def test_ollama_reads_notatka(tmp_path, monkeypatch, stream):
    monkeypatch.chdir(tmp_path)
    marker = f"NLP-{uuid4().hex}"
    Path("notatka.txt").write_text(marker, encoding="utf-8")
    tools = build_tools(math=False, web=False)
    for schema in tools.get_tools_list():
        if schema["function"]["name"] != "read_file":
            tools.delete_tool(schema["function"]["name"])

    flow = AgentFlow(
        base_url=os.environ.get("OLLAMA_TEST_ENDPOINT", "http://localhost:11434/v1"),
        tool_handle=tools,
        max_iterations=4,
        system_prompt="Czytaj wskazany plik narzędziem i przytocz jego dokładną treść.",
    )
    flow.ollama.client = flow.ollama.client.with_options(timeout=90, max_retries=0)
    assert flow.ollama.SetModel(os.environ["OLLAMA_TEST_MODEL"])

    with patch.object(tools, "execute_prepared", wraps=tools.execute_prepared) as executed:
        prompt = "odczytaj notatka.txt"
        if stream:
            events = flow.RunStream(prompt, as_events=True)
            answer = "".join(
                event["text"]
                for event in events
                if isinstance(event, dict) and event.get("type") == "token"
            )
        else:
            answer = flow.Run(prompt)

    assert any(
        prepared.name == "read_file"
        and Path(prepared.arguments["path"]).resolve() == tmp_path / "notatka.txt"
        for prepared in (call.args[0] for call in executed.call_args_list)
    )
    outputs = [json.loads(msg["content"]) for msg in flow.context if msg["role"] == "tool"]
    assert any(result["success"] and result["result"]["content"] == marker for result in outputs)
    assert marker in answer
