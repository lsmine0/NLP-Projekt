import json
import os
import sqlite3
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
import requests

from core.AgentFlow import AgentFlow
from tools.ToolBuilder import build_tools
from tools.FileTools import TextSearchIndex, search_in_files
import time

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


def test_text_index_search_and_file_changes(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    unchanged = root / "unchanged.txt"
    unchanged.write_text("unrelated content", encoding="utf-8")
    changed = root / "changed.txt"
    changed.write_text("old content", encoding="utf-8")
    protected = root / "private.txt"
    protected.write_text("secret needle", encoding="utf-8")
    tools = build_tools(
        workspace_dir=root, protected_paths=[protected], risk_policies=ALLOW_RISK,
        math=False, web=False, code=False, images=False, interactions=False,
        peripherals=False,
    )
    index = TextSearchIndex(root, tmp_path / "index" / "index.sqlite3", (protected,))
    tools.text_search_index = index

    def wait_ready():
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = index.status()
            assert status["state"] != "error", status
            if status["state"] == "ready":
                return
            time.sleep(0.01)
        pytest.fail(f"Index did not finish: {index.status()}")

    try:
        assert index.status()["state"] == "not_indexed"
        index.start()
        wait_ready()
        assert index.status()["state"] == "ready"
        assert index.status()["indexed_files"] == 2
        assert index.status()["processed"] == index.status()["total"]

        changed.write_text("Straße NEEDLE\n", encoding="utf-8")
        added = root / "added.txt"
        added.write_text("another needle\n", encoding="utf-8")
        original_open = Path.open
        opened = []

        def tracked_open(path, *args, **kwargs):
            opened.append(path)
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", tracked_open):
            result = execute(tools, "search_in_files", text="needle")
        assert {item["path"] for item in result["matches"]} == {
            str(changed.resolve()), str(added.resolve()),
        }
        assert unchanged.resolve() not in opened
        assert protected.resolve() not in opened
        assert execute(tools, "search_in_files", text="STRASSE")["matches"][0]["path"] == str(changed)
        assert execute(tools, "search_in_files", text="NEEDLE", case_sensitive=True)["matches_count"] == 1
        assert execute(tools, "search_in_files", text="le")["matches_count"] == 2
    finally:
        index.close()

    restarted = TextSearchIndex(root, tmp_path / "index" / "index.sqlite3", (protected,))
    original_open = Path.open
    opened = []

    def tracked_open(path, *args, **kwargs):
        opened.append(path)
        return original_open(path, *args, **kwargs)

    try:
        with patch.object(Path, "open", tracked_open):
            restarted.start()
            deadline = time.monotonic() + 10
            while restarted.status()["state"] == "indexing" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert restarted.status()["state"] == "ready", restarted.status()
        assert unchanged.resolve() not in opened
        assert changed.resolve() not in opened
        assert added.resolve() not in opened
        assert restarted.status()["indexed_files"] == 2
        result = search_in_files(str(root), "needle", _index=restarted, _protected_paths=(protected,))
        assert {item["path"] for item in result["matches"]} == {str(changed), str(added)}
    finally:
        restarted.close()


def test_indexed_search_matches_literal_search(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "text.txt").write_text('Straße  "quoted"\na\tb !!!\n', encoding="utf-8")
    (root / "nul.txt").write_text("before\0needle", encoding="utf-8")
    index = TextSearchIndex(root, tmp_path / "index" / "index.sqlite3", ())
    try:
        index.start()
        deadline = time.monotonic() + 10
        while index.status()["state"] == "indexing" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert index.status()["state"] == "ready", index.status()
        for query in ("STRASSE", '"quoted"', "a\tb", "!!!", "needle", "not present", "ß"):
            plain = search_in_files(str(root), query)
            indexed = search_in_files(str(root), query, _index=index)
            assert indexed["matches"] == plain["matches"]
    finally:
        index.close()


def wait_for_index(index, predicate):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = index.status()
        assert status["state"] != "error", status
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail(f"Index did not reach expected state: {index.status()}")


def indexed_text(index, path):
    with index._lock:
        row = index._connection.execute(
            "SELECT contents.text FROM files JOIN contents ON files.id = contents.rowid WHERE files.path = ?",
            (str(path),),
        ).fetchone()
    return row[0] if row else None


def test_index_updates_only_changes_from_path_based_tools(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    index = TextSearchIndex(root, tmp_path / "index" / "index.sqlite3", ())
    tools = build_tools(
        workspace_dir=root, risk_policies=ALLOW_RISK, outside_read_policy="allow",
        math=False, web=False, code=True, images=False, interactions=False, peripherals=False,
    )
    tools.text_search_index = index
    path = root / "note.txt"
    moved = root / "moved.txt"
    try:
        index.start()
        wait_for_index(index, lambda: index.status()["state"] == "ready")
        scan_dates = index.status()["last_indexed_at"]
        execute(tools, "create_file", path=str(path), content="first")
        wait_for_index(index, lambda: indexed_text(index, path) == "first")
        execute(tools, "write_file", path=str(path), content="second")
        wait_for_index(index, lambda: indexed_text(index, path) == "second")
        execute(tools, "edit_file", path=str(path), target="second", replacement="third")
        wait_for_index(index, lambda: indexed_text(index, path) == "third")
        execute(tools, "run_python", code="from pathlib import Path; Path('note.txt').write_text('external')")
        assert indexed_text(index, path) == "third"
        assert search_in_files(str(root), "external", _index=index)["matches_count"] == 1
        execute(tools, "move_file", source=str(path), destination=str(moved))
        wait_for_index(index, lambda: indexed_text(index, path) is None and indexed_text(index, moved) == "external")
        execute(tools, "delete_file", path=str(moved))
        wait_for_index(index, lambda: indexed_text(index, moved) is None)
        assert index.status()["last_indexed_at"] == scan_dates
    finally:
        index.close()


def test_index_queue_failure_reports_successful_file_operation(tmp_path):
    tools = build_tools(
        workspace_dir=tmp_path, risk_policies=ALLOW_RISK, math=False, web=False,
        code=False, images=False, interactions=False, peripherals=False,
    )
    index = MagicMock()
    index.queue_changes.side_effect = RuntimeError("index unavailable")
    tools.text_search_index = index
    result = execute(tools, "create_file", path=str(tmp_path / "note.txt"), content="data")
    assert "index unavailable" in result["index_warning"]
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "data"


def test_index_change_queue_respects_file_filters(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    protected = root / "private.txt"
    ignored = root / "vendor" / "note.txt"
    ignored.parent.mkdir()
    index = TextSearchIndex(root, tmp_path / "index" / "index.sqlite3", (protected,))
    try:
        index.start()
        wait_for_index(index, lambda: index.status()["state"] == "ready")
        for path in (protected, ignored, root / "binary.exe", root / "large.txt"):
            path.write_text("x" * (2 * 1024 * 1024 + 1) if path.name == "large.txt" else "data",
                            encoding="utf-8")
        paths = [protected, ignored, root / "binary.exe", root / "large.txt"]
        processed = []
        done = threading.Event()
        update = index._update_path

        def track(path, revision):
            update(path, revision)
            processed.append(path)
            if len(processed) == len(paths):
                done.set()

        with patch.object(index, "_update_path", side_effect=track):
            index.queue_changes(paths)
            assert done.wait(10)
        assert all(indexed_text(index, path) is None for path in paths)
    finally:
        index.close()


def test_adding_drive_scans_only_new_drive(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "one.txt").write_text("one", encoding="utf-8")
    (second / "two.txt").write_text("two", encoding="utf-8")
    index = TextSearchIndex(first, tmp_path / "index" / "index.sqlite3", ())
    try:
        index.start()
        wait_for_index(index, lambda: index.status()["state"] == "ready")
        with patch("tools.FileTools.search_in_files", wraps=search_in_files) as search:
            index.configure([first, second])
            wait_for_index(index, lambda: index.status()["state"] == "ready")
        assert [call.args[0] for call in search.call_args_list] == [str(second)]
        assert index.status()["indexed_files"] == 2
    finally:
        index.close()


@pytest.mark.parametrize("trust", [True, False])
def test_legacy_index_requires_explicit_choice_across_restart(tmp_path, trust):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "note.txt").write_text("first", encoding="utf-8")
    database = tmp_path / "index" / "index.sqlite3"
    index = TextSearchIndex(root, database, ())
    try:
        index.start()
        wait_for_index(index, lambda: index.status()["state"] == "ready")
    finally:
        index.close()
    with sqlite3.connect(database) as db:
        db.execute("DROP TABLE index_roots")
        db.execute("DROP TABLE index_metadata")

    for _ in range(2):
        index = TextSearchIndex(root, database, ())
        try:
            with patch("tools.FileTools.search_in_files", wraps=search_in_files) as search:
                index.start()
                wait_for_index(index, lambda: index.status()["state"] == "legacy_confirmation")
                assert not index.covers(root)
                search.assert_not_called()
        finally:
            index.close()

    index = TextSearchIndex(root, database, ())
    try:
        with patch("tools.FileTools.search_in_files", wraps=search_in_files) as search:
            index.start()
            wait_for_index(index, lambda: index.status()["state"] == "legacy_confirmation")
            index.resolve_legacy(trust)
            wait_for_index(index, lambda: index.status()["state"] == "ready")
            assert search.called is (not trust)
            assert index.covers(root)
    finally:
        index.close()


def test_indexed_search_outside_workspace_respects_policies(tmp_path):
    root = tmp_path / "drive"
    workspace = root / "workspace"
    outside = root / "outside"
    workspace.mkdir(parents=True)
    outside.mkdir()
    (outside / "note.txt").write_text("needle", encoding="utf-8")
    protected = outside / "private.txt"
    protected.write_text("needle", encoding="utf-8")
    index = TextSearchIndex(root, tmp_path / "index" / "index.sqlite3", (protected,))
    options = dict(
        workspace_dir=workspace, protected_paths=[protected], risk_policies=ALLOW_RISK,
        math=False, web=False, code=False, images=False, interactions=False, peripherals=False,
    )
    args = {"path": str(outside), "text": "needle"}
    try:
        tools = build_tools(outside_read_policy="ask", **options)
        tools.text_search_index = index
        assert tools.prepare_tool_call("search_in_files", args).requires_approval
        index.start()
        wait_for_index(index, lambda: index.status()["state"] == "ready")
        prepared = tools.prepare_tool_call("search_in_files", args)
        assert not prepared.requires_approval and prepared.indexed_search
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        assert tools.prepare_tool_call(
            "search_in_files", {"path": str(elsewhere), "text": "needle"}
        ).requires_approval
        result = json.loads(tools.execute_prepared(prepared))
        assert [item["path"] for item in result["result"]["matches"]] == [str(outside / "note.txt")]
        assert tools.prepare_tool_call("search_in_files", {"path": str(protected), "text": "needle"}).denial["code"] == "protected_path"
        tools.configure_security(outside_read_policy="allow")
        assert not tools.prepare_tool_call("search_in_files", args).requires_approval
        tools.configure_security(outside_read_policy="deny")
        assert tools.prepare_tool_call("search_in_files", args).denial["code"] == "outside_read_denied"
        assert json.loads(tools.execute_prepared(prepared))["result"]["code"] == "indexed_scope_changed"
        tools.configure_security(outside_read_policy="ask", policy_overrides={"search_in_files": "ask"})
        assert tools.prepare_tool_call("search_in_files", args).requires_approval
        tools.configure_security(policy_overrides={"search_in_files": "deny"})
        assert tools.prepare_tool_call("search_in_files", args).denial["code"] == "policy_denied"
        tools.configure_security(policy_overrides={})
        prepared = tools.prepare_tool_call("search_in_files", args)
        index.configure([])
        assert json.loads(tools.execute_prepared(prepared))["result"]["code"] == "indexed_scope_changed"
    finally:
        index.close()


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
    # 19 bazowych + 2 obrazowe (#51) + ask_user + list_tools (introspekcja)
    # + 18 peryferyjnych.
    assert len(build_tools().get_tools_list()) == 42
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
