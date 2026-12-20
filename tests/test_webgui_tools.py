import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from core.WebGui import create_app
from core.main import build_api_runtime
from core.RuntimeConfig import RuntimeConfig
from tools.FileTools import TextSearchIndex, search_in_files


@pytest.fixture(autouse=True)
def isolate_text_index_root(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.FileTools.available_text_index_roots", lambda: [str(tmp_path)])
    monkeypatch.setattr("tools.FileTools.valid_text_index_root", lambda root: root == str(tmp_path))


class FakeProvider:
    def __init__(self, config, tools):
        self.config = config
        self.ToolsHandle = tools
        self.base_url = config.endpoint
        self.model = "test-model"
        self.closed = 0

    def GetModels(self):
        return [NS(id="test-model")]

    def SetModel(self, name):
        self.model = name
        return True

    def GetNumCtx(self):
        return 4096

    def EnsureContextBudget(self, messages, **kwargs):
        return None

    def ChatStream(self, messages, **kwargs):
        yield NS(choices=[NS(delta=NS(content="ok", tool_calls=None, reasoning_content=None))])

    def close(self):
        self.closed += 1


def stream_delta(content=None, tool_calls=None):
    return NS(choices=[NS(delta=NS(
        content=content,
        tool_calls=tool_calls,
        reasoning_content=None,
        reasoning=None,
    ))])


def stream_fragment(name, arguments):
    return NS(
        id="call-1",
        index=0,
        function=NS(name=name, arguments=json.dumps(arguments)),
    )


class ScriptedProvider(FakeProvider):
    def __init__(self, config, tools, scripts):
        super().__init__(config, tools)
        self.scripts = list(scripts)

    def ChatStream(self, messages, **kwargs):
        yield from self.scripts.pop(0)


class ToolAgent:
    def __init__(self):
        self.calls = []

    def load_history(self, messages):
        pass

    def stream(self, text, attachments=None):
        self.calls.append(text)
        yield {
            "type": "tool_start",
            "tool": "read_file",
            "source": "builtin",
            "server": None,
            "risk": ["read"],
        }
        yield {
            "type": "tool_result",
            "tool": "read_file",
            "source": "builtin",
            "server": None,
            "risk": ["read"],
            "status": "ok",
        }
        yield {"type": "token", "text": "odpowiedź"}


class ResetAnswerAgent(ToolAgent):
    def stream(self, text, attachments=None):
        self.calls.append(text)
        yield {"type": "token", "text": "zła odpowiedź"}
        yield {"type": "answer_reset", "reason": "tool_json"}
        yield {"type": "token", "text": "dobra odpowiedź"}


class DeniedToolAgent(ToolAgent):
    def stream(self, text, attachments=None):
        self.calls.append(text)
        yield {
            "type": "tool_result",
            "tool": "search_web",
            "source": "builtin",
            "server": None,
            "risk": ["read", "external"],
            "status": "denied",
            "code": "invalid_arguments",
        }
        yield {"type": "token", "text": "nie udało się"}


def setup(tmp_path):
    config = RuntimeConfig(
        data_dir=tmp_path / "data",
        workspace=tmp_path,
        model="test-model",
        api_key="private-secret",
    )
    runtime = build_api_runtime(config, provider_factory=FakeProvider)
    app = create_app(runtime=runtime)
    return app, runtime


def test_tools_endpoint_exposes_risk_and_policy(tmp_path):
    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            response = client.get("/api/tools")
            assert response.status_code == 200
            data = response.json()
            assert str(tmp_path) in " ".join(data["allowed_directories"])
            tools = {item["name"]: item for item in data["tools"]}
            assert tools["read_file"]["risk"] == ["read"]
            assert tools["read_file"]["policy"] == "allow"
            assert "destructive" in tools["delete_file"]["risk"]
            assert tools["delete_file"]["policy"] == "ask"
            assert tools["ask_user"]["kind"] == "user_question"
    finally:
        runtime.close()


def test_text_index_status_endpoint(tmp_path):
    (tmp_path / "note.txt").write_text("needle", encoding="utf-8")
    (tmp_path / "other.txt").write_text("other", encoding="utf-8")
    paused = threading.Event()
    resume = threading.Event()
    runtime = None
    update_progress = TextSearchIndex.progress
    before_scan = datetime.now(timezone.utc).replace(microsecond=0)

    def pause_progress(index, processed, total, started):
        update_progress(index, processed, total, started)
        if processed == 1:
            paused.set()
            resume.wait(10)

    try:
        with patch.object(TextSearchIndex, "progress", new=pause_progress):
            app, runtime = setup(tmp_path)
            index = runtime.tool_handle.text_search_index
            with TestClient(app) as client:
                assert client.get("/api/text-search/index-status").json()["state"] == "not_configured"
                assert not (tmp_path / "data" / "text-index").exists()
                assert client.put("/api/text-search/drives", json={"roots": [str(tmp_path)]}).status_code == 200
                assert paused.wait(10)
                status = client.get("/api/text-search/index-status").json()
                assert status["state"] == "indexing"
                assert status["last_indexed_at"] == {}
                assert status["processed"] == 1
                assert status["total"] >= 2
                assert status["eta_seconds"] >= 0
                resume.set()
                deadline = time.monotonic() + 10
                while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                    time.sleep(0.01)
                status = client.get("/api/text-search/index-status").json()
                assert status["state"] == "ready"
                assert status["indexed_files"] >= 1
                assert status["size_bytes"] >= index.database.stat().st_size > 0
                assert status["processed"] == status["total"]
                assert status["eta_seconds"] == 0
                completed_at = datetime.fromisoformat(status["last_indexed_at"][str(tmp_path)])
                assert before_scan <= completed_at <= datetime.now(timezone.utc)
                assert client.post("/api/text-search/legacy", json={"trust": True}).status_code == 409
    finally:
        resume.set()
        if runtime is not None:
            runtime.close()


def test_text_index_runs_without_semantic_search(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("needle", encoding="utf-8")
    semantic_db = tmp_path / "data" / "text-index" / "semantic.sqlite3"
    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            assert client.put("/api/text-search/drives", json={"roots": [str(tmp_path)]}).status_code == 200
            index = runtime.tool_handle.text_search_index
            deadline = time.monotonic() + 10
            while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                time.sleep(0.01)
            status = client.get("/api/text-search/index-status").json()
            assert status["state"] == "ready"
            assert "semantic" not in status
            assert client.post("/api/text-search/semantic/retry").status_code == 404
            assert client.post("/api/text-search/semantic/rebuild").status_code == 404
            result = search_in_files(str(note), "needle", _index=index)
            assert result["matches_count"] == 1
            assert result["matches"][0]["line"] == "needle"
            assert not semantic_db.exists()
    finally:
        runtime.close()


def test_existing_text_index_has_unknown_scan_date_without_reindexing(tmp_path):
    (tmp_path / "note.txt").write_text("needle", encoding="utf-8")
    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            assert client.put("/api/text-search/drives", json={"roots": [str(tmp_path)]}).status_code == 200
            index = runtime.tool_handle.text_search_index
            deadline = time.monotonic() + 10
            while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert index.status()["state"] == "ready"
            database = index.database
    finally:
        runtime.close()

    with sqlite3.connect(database) as db:
        db.execute("ALTER TABLE index_roots RENAME TO old_index_roots")
        db.execute("CREATE TABLE index_roots (root TEXT PRIMARY KEY)")
        db.execute("INSERT INTO index_roots(root) SELECT root FROM old_index_roots")
        db.execute("DROP TABLE old_index_roots")

    with patch("tools.FileTools.search_in_files", wraps=search_in_files) as search:
        app, runtime = setup(tmp_path)
        try:
            with TestClient(app) as client:
                deadline = time.monotonic() + 10
                status = client.get("/api/text-search/index-status").json()
                while status["state"] == "indexing" and time.monotonic() < deadline:
                    time.sleep(0.01)
                    status = client.get("/api/text-search/index-status").json()
                assert status["state"] == "ready"
                assert status["last_indexed_at"] == {str(tmp_path): None}
                search.assert_not_called()
        finally:
            runtime.close()


def test_text_index_drive_selection_persists_and_can_be_changed(tmp_path, monkeypatch):
    first = tmp_path / "drive-a"
    second = tmp_path / "drive-b"
    first.mkdir()
    second.mkdir()
    (first / "one.txt").write_text("first", encoding="utf-8")
    (second / "two.txt").write_text("second", encoding="utf-8")
    drives = [str(first), str(second)]
    monkeypatch.setattr("tools.FileTools.available_text_index_roots", lambda: drives)
    monkeypatch.setattr("tools.FileTools.valid_text_index_root", lambda root: root in drives)

    def wait_ready(index):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = index.status()
            assert status["state"] != "error", status
            if status["state"] == "ready":
                return status
            time.sleep(0.01)
        pytest.fail(f"Index did not finish: {index.status()}")

    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            assert client.get("/api/text-search/drives").json() == {
                "available": drives, "selected": [], "configured": False,
            }
            assert client.put("/api/text-search/drives", json={"roots": [str(tmp_path)]}).status_code == 400
            assert client.put("/api/settings", json={"text_index_roots": drives}).status_code == 400
            assert client.put("/api/text-search/drives", json={"roots": drives}).status_code == 200
            index = runtime.tool_handle.text_search_index
            initial = wait_ready(index)
            assert initial["indexed_files"] == 2
            assert set(initial["last_indexed_at"]) == set(drives)
            second_completed_at = initial["last_indexed_at"][str(second)]
            assert client.put("/api/text-search/drives", json={"roots": [str(second)]}).status_code == 200
            status = wait_ready(index)
            assert status["roots"] == [str(second)]
            assert status["indexed_files"] == 1
            assert status["last_indexed_at"] == {str(second): second_completed_at}
    finally:
        runtime.close()

    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            assert client.get("/api/text-search/drives").json()["selected"] == [str(second)]
            status = wait_ready(runtime.tool_handle.text_search_index)
            assert status["indexed_files"] == 1
            assert status["last_indexed_at"] == {str(second): second_completed_at}
            assert client.put("/api/text-search/drives", json={"roots": []}).status_code == 200
            assert client.get("/api/text-search/index-status").json()["state"] == "disabled"
    finally:
        runtime.close()

    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            assert client.get("/api/text-search/drives").json()["configured"] is True
            assert client.get("/api/text-search/index-status").json()["state"] == "disabled"
            assert runtime.tool_handle.text_search_index._thread is None
    finally:
        runtime.close()


def test_rebuild_reindexes_unchanged_files(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("needle", encoding="utf-8")
    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            assert client.put("/api/text-search/drives", json={"roots": [str(tmp_path)]}).status_code == 200
            index = runtime.tool_handle.text_search_index
            deadline = time.monotonic() + 10
            while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert index.status()["state"] == "ready"
            with index._lock:
                index._connection.execute(
                    "UPDATE contents SET text = 'outdated' WHERE rowid = "
                    "(SELECT id FROM files WHERE path = ?)", (str(note),)
                )
                index._connection.commit()
            assert search_in_files(str(note), "needle", _index=index)["matches_count"] == 0

            response = client.put(
                "/api/text-search/drives", json={"roots": [str(tmp_path)], "rebuild": True}
            )
            assert response.status_code == 200
            deadline = time.monotonic() + 10
            while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert index.status()["state"] == "ready"
            assert search_in_files(str(note), "needle", _index=index)["matches_count"] == 1
            assert index.status()["last_indexed_at"][str(tmp_path)] is not None
    finally:
        runtime.close()


def test_stopped_rebuild_remains_unready_across_restart(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("needle", encoding="utf-8")
    app, runtime = setup(tmp_path)
    entered, resume = threading.Event(), threading.Event()
    original_progress = TextSearchIndex.progress

    def pause_progress(index, processed, total, started):
        original_progress(index, processed, total, started)
        if processed == 1 and not entered.is_set():
            entered.set()
            resume.wait(10)

    try:
        with TestClient(app) as client:
            assert client.put("/api/text-search/drives", json={"roots": [str(tmp_path)]}).status_code == 200
            index = runtime.tool_handle.text_search_index
            deadline = time.monotonic() + 10
            while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert index.status()["state"] == "ready"
            assert client.post("/api/text-search/stop").status_code == 409
            previous_date = "2001-02-03T04:05:06+00:00"
            with index._lock:
                index._connection.execute(
                    "UPDATE index_roots SET completed_at = ? WHERE root = ?", (previous_date, str(tmp_path))
                )
                index._connection.commit()
                index._completed_at[str(tmp_path)] = previous_date

            with patch.object(TextSearchIndex, "progress", new=pause_progress):
                assert client.put(
                    "/api/text-search/drives", json={"roots": [str(tmp_path)], "rebuild": True}
                ).status_code == 200
                assert entered.wait(10)
                assert client.post("/api/text-search/stop").status_code == 200
                assert index.status()["state"] == "stopping"
                assert not index.covers(tmp_path)
                with index._lock:
                    assert index._connection.execute(
                        "SELECT value FROM index_metadata WHERE key = 'stopped'"
                    ).fetchone() == ("1",)
                resume.set()
                deadline = time.monotonic() + 10
                while index.status()["state"] == "stopping" and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert index.status()["state"] == "stopped"
                assert index.status()["last_indexed_at"] == {str(tmp_path): previous_date}
    finally:
        resume.set()
        runtime.close()

    with patch("tools.FileTools.search_in_files", wraps=search_in_files) as search:
        app, runtime = setup(tmp_path)
        try:
            with TestClient(app) as client:
                index = runtime.tool_handle.text_search_index
                deadline = time.monotonic() + 10
                while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert index.status()["state"] == "stopped"
                assert index.status()["last_indexed_at"] == {str(tmp_path): previous_date}
                assert not index.covers(tmp_path)
                search.assert_not_called()
                assert client.put(
                    "/api/text-search/drives", json={"roots": [str(tmp_path)], "rebuild": True}
                ).status_code == 200
                deadline = time.monotonic() + 10
                while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert index.status()["state"] == "ready"
                assert index.status()["last_indexed_at"][str(tmp_path)] != previous_date
                assert index.covers(tmp_path)
        finally:
            runtime.close()


def test_text_index_legacy_confirmation_endpoint(tmp_path):
    (tmp_path / "note.txt").write_text("content", encoding="utf-8")
    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            assert client.put("/api/text-search/drives", json={"roots": [str(tmp_path)]}).status_code == 200
            index = runtime.tool_handle.text_search_index
            deadline = time.monotonic() + 10
            while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert index.status()["state"] == "ready"
            database = index.database
    finally:
        runtime.close()
    with sqlite3.connect(database) as db:
        db.execute("DROP TABLE index_roots")
        db.execute("DROP TABLE index_metadata")

    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            deadline = time.monotonic() + 10
            while client.get("/api/text-search/index-status").json()["state"] == "indexing" and time.monotonic() < deadline:
                time.sleep(0.01)
            assert client.get("/api/text-search/index-status").json()["state"] == "legacy_confirmation"
            assert client.post("/api/text-search/legacy", json={"trust": True}).status_code == 200
            deadline = time.monotonic() + 10
            while client.get("/api/text-search/index-status").json()["state"] == "indexing" and time.monotonic() < deadline:
                time.sleep(0.01)
            status = client.get("/api/text-search/index-status").json()
            assert status["state"] == "ready"
            assert status["last_indexed_at"] == {str(tmp_path): None}
    finally:
        runtime.close()


def test_text_index_changes_selection_during_scan(tmp_path, monkeypatch):
    first = tmp_path / "drive-a"
    second = tmp_path / "drive-b"
    first.mkdir()
    second.mkdir()
    (first / "one.txt").write_text("first", encoding="utf-8")
    (second / "two.txt").write_text("second", encoding="utf-8")
    drives = [str(first), str(second)]
    monkeypatch.setattr("tools.FileTools.available_text_index_roots", lambda: drives)
    monkeypatch.setattr("tools.FileTools.valid_text_index_root", lambda root: root in drives)
    paused = threading.Event()
    resume = threading.Event()
    original_progress = TextSearchIndex.progress
    runtime = None

    def pause_first(index, processed, total, started):
        original_progress(index, processed, total, started)
        if index.status()["path"] == str(first) and processed == 0:
            paused.set()
            resume.wait(10)

    try:
        with patch.object(TextSearchIndex, "progress", new=pause_first):
            app, runtime = setup(tmp_path)
            with TestClient(app) as client:
                assert client.put("/api/text-search/drives", json={"roots": [str(first)]}).status_code == 200
                assert paused.wait(10)
                assert client.put("/api/text-search/drives", json={"roots": [str(second)]}).status_code == 200
                resume.set()
                index = runtime.tool_handle.text_search_index
                deadline = time.monotonic() + 10
                while index.status()["state"] == "indexing" and time.monotonic() < deadline:
                    time.sleep(0.01)
                status = index.status()
                assert status["state"] == "ready", status
                assert status["roots"] == [str(second)]
                assert status["indexed_files"] == 1
    finally:
        resume.set()
        if runtime is not None:
            runtime.close()


def test_policy_endpoint_validates_and_applies(tmp_path):
    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            invalid = client.put("/api/tools/policies", json={
                "policies": {"no_such_tool": "deny"},
            })
            assert invalid.status_code == 400

            updated = client.put("/api/tools/policies", json={
                "policies": {"delete_file": "allow"},
                "risk_policies": {"external": "deny"},
            })
            assert updated.status_code == 200
            assert runtime.tool_handle.get_policy("delete_file") == "allow"
            assert runtime.tool_handle.get_policy("search_web") == "deny"

            tools = {item["name"]: item for item in client.get("/api/tools").json()["tools"]}
            assert tools["delete_file"]["policy"] == "allow"
            assert tools["search_web"]["policy"] == "deny"

            assert client.put("/api/settings", json={"tool_policies": {"read_file": "deny"}}).status_code == 400
    finally:
        runtime.close()


def test_approval_endpoint_status_codes(tmp_path):
    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            broker = runtime.interaction_broker
            pending = broker.register_approval(
                tool="delete_file", risk=("write", "destructive"),
                arguments={"path": "a.txt"}, chat_id="chat", run_id="run",
            )
            assert client.post(f"/api/approvals/{pending.id}", json={"decision": "allow_once"}).status_code == 200
            assert client.post(f"/api/approvals/{pending.id}", json={"decision": "allow_once"}).status_code == 409
            assert client.post("/api/approvals/apr_missing", json={"decision": "deny"}).status_code == 404

            invalid = broker.register_approval(
                tool="x", risk=("write",), arguments={}, chat_id="chat", run_id="r2",
            )
            assert client.post(f"/api/approvals/{invalid.id}", json={"decision": "maybe"}).status_code == 400

            once_only = broker.register_approval(
                tool="search_in_files", risk=("read",), arguments={},
                chat_id="chat", run_id="outside", allow_session=False,
            )
            assert client.post(f"/api/approvals/{once_only.id}", json={"decision": "allow_session"}).status_code == 400
            assert client.post(f"/api/approvals/{once_only.id}", json={"decision": "allow_once"}).status_code == 200
            assert not broker.session_allowed("chat", "search_in_files")

            expired = broker.register_approval(
                tool="x", risk=("write",), arguments={}, chat_id="chat", run_id="r3",
                expires_in=0.01,
            )
            time.sleep(0.03)
            assert client.post(f"/api/approvals/{expired.id}", json={"decision": "deny"}).status_code == 410
    finally:
        runtime.close()


def test_question_endpoint_option_and_custom_answer(tmp_path):
    app, runtime = setup(tmp_path)
    try:
        with TestClient(app) as client:
            broker = runtime.interaction_broker
            first = broker.register_question(
                question="Wariant?", options=["A", "B"], chat_id="chat", run_id="run",
            )
            response = client.post(f"/api/questions/{first.id}", json={
                "answer": "B", "option_index": 1,
            })
            assert response.status_code == 200
            assert broker.poll(first) == {"answer": "B", "option": "B"}

            second = broker.register_question(
                question="Wariant?", options=["A", "B"], chat_id="chat", run_id="run2",
            )
            response = client.post(f"/api/questions/{second.id}", json={"answer": "własna"})
            assert response.status_code == 200
            assert broker.poll(second) == {"answer": "własna"}

            third = broker.register_question(
                question="Wariant?", options=["A", "B"], chat_id="chat", run_id="run3",
            )
            assert client.post(f"/api/questions/{third.id}", json={"cancelled": True}).status_code == 200
            assert broker.poll(third) == {"cancelled": True}
    finally:
        runtime.close()


def test_webgui_streams_search_web_approval_and_drops_extra_args(tmp_path, monkeypatch):
    config = RuntimeConfig(
        data_dir=tmp_path / "data", workspace=tmp_path,
        model="test-model", api_key="private-secret",
    )
    scripts = [
        [stream_delta(tool_calls=[stream_fragment(
            "search_web", {"query": "kurs dolara", "region": "pl"}
        )])],
        [stream_delta(content="Nie mam zgody na wyszukiwanie.")],
    ]
    made = []

    def make(config, tools):
        provider = ScriptedProvider(config, tools, scripts)
        made.append(provider)
        return provider

    runtime = build_api_runtime(config, provider_factory=make)
    app = create_app(runtime=runtime)

    # TestClient (Starlette) uruchamia aplikację do końca, zanim odda odpowiedź,
    # więc zdarzenia approval_required nie da się odczytać w trakcie strumienia.
    # Odmowę wysyłamy z osobnego wątku tuż po rejestracji zgody - tak jak zrobiłby
    # to użytkownik w GUI, podczas gdy agent czeka na decyzję.
    broker = runtime.interaction_broker
    register_approval = broker.register_approval
    resolved = []

    def register_and_deny(**kwargs):
        pending = register_approval(**kwargs)
        threading.Timer(
            0.2, lambda: resolved.append(broker.resolve_approval(pending.id, "deny"))
        ).start()
        return pending

    monkeypatch.setattr(broker, "register_approval", register_and_deny)
    try:
        with TestClient(app) as client:
            started = time.monotonic()
            response = client.post("/api/chat", json={"message": "aktualna cena dolara"})
            assert response.status_code == 200
            events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
        assert time.monotonic() - started < 30, "agent czekał na zgodę aż do timeoutu"
        assert len(resolved) == 1 and resolved[0].ok
        approval = next(e for e in events if e["type"] == "approval_required")
        assert approval["tool"] == "search_web"
        assert approval["arguments"]["query"] == "kurs dolara"
        assert "region" not in approval["arguments"]
        denied = next(e for e in events if e["type"] == "tool_result")
        assert denied["status"] == "denied" and denied["code"] == "user_denied"
        assert any(e["type"] == "token" and "Nie mam zgody" in e["text"] for e in events)
        assert events[-1]["type"] == "done"
    finally:
        runtime.close()


def test_chat_answer_reset_discards_draft(tmp_path):
    app, runtime = setup(tmp_path)
    runtime.agent_factory = lambda settings: ResetAnswerAgent()
    try:
        with TestClient(app) as client:
            response = client.post("/api/chat", json={"message": "zrób"})
            assert response.status_code == 200
            events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
            assert any(event["type"] == "answer_reset" for event in events)
            chat_id = next(event["id"] for event in events if event["type"] == "chat_id")
            stored = client.get(f"/api/chats/{chat_id}").json()["messages"][-1]
            assert stored["content"] == "dobra odpowiedź"
    finally:
        runtime.close()


def test_chat_persists_tool_error_code(tmp_path):
    app, runtime = setup(tmp_path)
    runtime.agent_factory = lambda settings: DeniedToolAgent()
    try:
        with TestClient(app) as client:
            response = client.post("/api/chat", json={"message": "kurs dolara"})
            assert response.status_code == 200
            events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
            chat_id = next(event["id"] for event in events if event["type"] == "chat_id")
            stored = client.get(f"/api/chats/{chat_id}").json()["messages"][-1]
            assert stored["tools"][0]["code"] == "invalid_arguments"
            assert stored["tools"][0]["status"] == "denied"
    finally:
        runtime.close()


def test_chat_persists_tool_badges_and_streams_events(tmp_path):
    app, runtime = setup(tmp_path)
    runtime.agent_factory = lambda settings: ToolAgent()
    try:
        with TestClient(app) as client:
            response = client.post("/api/chat", json={"message": "hej"})
            assert response.status_code == 200
            events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
            assert any(event["type"] == "tool_start" for event in events)
            assert any(event["type"] == "tool_result" for event in events)
            chat_id = next(event["id"] for event in events if event["type"] == "chat_id")
            stored = client.get(f"/api/chats/{chat_id}").json()["messages"][-1]
            assert stored["tools"] == [{
                "name": "read_file",
                "source": "builtin",
                "server": None,
                "risk": ["read"],
                "status": "ok",
            }]
            assert "arguments" not in json.dumps(stored)
    finally:
        runtime.close()
