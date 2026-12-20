"""Wiele czatów naraz: znaczniki generacji, nieprzeczytane, zgoda w tle.

Pokrywa `generated_at`/`read_at` w ChatStore, flagi `generating`/`pending`
w GET /api/chats oraz endpointy /api/chats/{id}/read i /api/chats/{id}/pending.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from core.RuntimeConfig import RuntimeConfig
from core.api import create_app
from core.main import build_api_runtime
from core.ChatStore import ChatStore
from core.Interactions import InteractionBroker
from handlers.ToolHandle import ToolHandle


class GateProvider:
    """Provider-atrapa z sygnalizatorem, który trzyma run "w generowaniu"."""

    def __init__(self, config, tools):
        self.config = config
        self.ToolsHandle = tools
        self.base_url = config.endpoint
        self.model = config.model or "test-model"
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = 0
        self.turns = 0

    def GetModels(self):
        return [NS(id=self.model)]

    def SetModel(self, name):
        self.model = name
        return True

    def GetNumCtx(self):
        return 4096

    def EnsureContextBudget(self, messages, **kwargs):
        return None

    def ChatStream(self, messages, **kwargs):
        self.turns += 1
        self.entered.set()
        # Trzymaj strumień otwarty, aż test go zwolni - imituje długa generacja.
        self.release.wait(timeout=15)
        yield NS(choices=[NS(delta=NS(content="Odpowiedź", tool_calls=None,
                                     reasoning_content=None))])

    def close(self):
        self.closed += 1


def make_app(tmp_path, provider=None):
    config = RuntimeConfig(
        data_dir=tmp_path / "data", workspace=tmp_path, model="test-model",
        stream_idle_timeout=5, response_timeout=20,
    )
    shared = {"provider": provider}

    def make_provider(cfg, tools):
        if shared["provider"] is None:
            shared["provider"] = GateProvider(cfg, tools)
        return shared["provider"]

    runtime = build_api_runtime(
        config, provider_factory=make_provider, tool_factory=ToolHandle
    )
    return create_app(runtime=runtime), runtime, shared["provider"]


def events(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ------------------------------------------------------------- ChatStore flags
def test_created_chat_carries_generated_and_read_timestamps(tmp_path):
    store = ChatStore(directory=tmp_path / "chats")
    chat = store.create()
    assert chat["generated_at"] == chat["updated_at"] == chat["read_at"]
    assert store.get(chat["id"])["generated_at"]


def test_assistant_append_bumps_generated_at_but_user_does_not(tmp_path):
    store = ChatStore(directory=tmp_path / "chats")
    chat = store.create()
    store.append(chat["id"], "user", "pytanie")
    after_user = store.get(chat["id"])
    assert after_user["generated_at"] == chat["generated_at"]
    time.sleep(0.001)
    store.append(chat["id"], "assistant", "odpowiedź")
    after_answer = store.get(chat["id"])
    assert after_answer["generated_at"] > after_user["generated_at"]
    assert after_answer["read_at"] == chat["read_at"]  # answer is still unread


def test_mark_read_catches_up_to_generation_and_is_monotonic(tmp_path):
    store = ChatStore(directory=tmp_path / "chats")
    chat = store.create()
    store.append(chat["id"], "assistant", "odpowiedź")
    updated = store.get(chat["id"])
    assert updated["generated_at"] > updated["read_at"]

    read = store.mark_read(chat["id"])
    assert read["read_at"] == read["generated_at"]

    # starszy ts nie cofa read_at
    chat2 = store.create()
    store.mark_read(chat2["id"])
    forward = store.get(chat2["id"])
    assert store.mark_read(chat2["id"])["read_at"] == forward["read_at"]


def test_mermaid_repair_does_not_create_unread_response(tmp_path):
    store = ChatStore(directory=tmp_path / "chats")
    chat = store.create()
    store.append(
        chat["id"], "assistant",
        "```mermaid\nflowchart TD\n  A --> B\n```",
    )
    store.mark_read(chat["id"])
    snapshot = store.get(chat["id"])
    assert snapshot["read_at"] == snapshot["generated_at"]

    store.replace_last_mermaid_source(
        chat["id"], "flowchart TD\n  A --> B\n", "flowchart LR\n  A --> B\n"
    )
    repaired = store.get(chat["id"])
    assert repaired["updated_at"] >= snapshot["updated_at"]
    assert repaired["read_at"] == snapshot["read_at"]  # still read
    assert repaired["generated_at"] == snapshot["generated_at"]


def test_rewind_for_retry_resets_generation_stamp(tmp_path):
    store = ChatStore(directory=tmp_path / "chats")
    chat = store.create()
    store.append(chat["id"], "user", "prompt")
    store.append(chat["id"], "assistant", "part\n<stopped/>")
    before = store.get(chat["id"])
    store.rewind_for_retry(chat["id"])
    after = store.get(chat["id"])
    assert after["messages"][-1]["role"] == "user"
    assert after["generated_at"] >= before["generated_at"]


# --------------------------------------------------- GET /api/chats decorations
def test_chat_list_reports_generating_and_pending_flags(tmp_path):
    app, runtime, provider = make_app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/chats").json() == []

        thread = threading.Thread(
            target=lambda: client.post("/api/chat", json={"message": "dluga"})
        )
        thread.start()
        assert provider.entered.wait(timeout=5), "run nie startował"

        chats = client.get("/api/chats").json()
        assert len(chats) == 1
        assert chats[0]["generating"] is True
        assert chats[0]["pending"] is None

        broker = runtime.interaction_broker
        pending = broker.register_approval(
            tool="write_file", risk=("write",), arguments={"path": "a.txt"},
            chat_id=chats[0]["id"], run_id="run-x",
        )
        flagged = client.get("/api/chats").json()
        assert flagged[0]["pending"] == "approval"
        assert flagged[0]["generating"] is True

        question = broker.register_question(
            question="Który wariant?", options=["A", "B"],
            chat_id="other-chat", run_id="run-y",
        )
        # czat "other-chat" nie istnieje w store - flaga tylko dla realnych czatów
        assert all(c["id"] != "other-chat" for c in client.get("/api/chats").json())

        broker.resolve_approval(pending.id, "allow_once")
        broker.resolve_question(question.id, {"answer": "A"})

        provider.release.set()
        thread.join(timeout=10)
        final = client.get("/api/chats").json()
        assert final[0]["generating"] is False
        assert final[0]["pending"] is None
        assert final[0]["generated_at"] > final[0]["read_at"]  # unseen answer


def test_pending_overview_only_exposes_live_interactions(tmp_path):
    broker = InteractionBroker(timeout=30)
    approval = broker.register_approval(
        tool="delete_file", risk=("destructive",), arguments={},
        chat_id="c1", run_id="r1",
    )
    question = broker.register_question(
        question="Wariant?", options=["A", "B"], chat_id="c2", run_id="r2",
    )
    no_chat = broker.register_approval(
        tool="x", risk=("read",), arguments={}, chat_id=None, run_id="r3",
    )
    overview = broker.pending_overview()
    assert overview["c1"]["kind"] == "approval"
    assert overview["c2"]["kind"] == "question"
    assert no_chat.id not in [v["id"] for v in overview.values()]
    assert "created_at" not in overview["c1"]

    broker.resolve_approval(approval.id, "deny")
    assert "c1" not in broker.pending_overview()

    events = broker.pending_events_for_chat("c2")
    assert events[0]["type"] == "user_input_required"
    assert events[0]["id"] == question.id
    assert broker.pending_events_for_chat("c1") == []


def test_chat_read_and_pending_endpoints(tmp_path):
    app, runtime, provider = make_app(tmp_path)
    provider.release.set()
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": "siema"})
        chat_id = events(response.text)[0]["id"]

        assert client.get(f"/api/chats/{chat_id}/pending").json() == {"pending": []}
        assert client.post(f"/api/chats/{chat_id}/read").json()["ok"] is True
        assert client.get(f"/api/chats/{chat_id}").json()["read_at"] >= \
               client.get(f"/api/chats/{chat_id}").json()["generated_at"]

        missing = client.post("/api/chats/zzz/read")
        assert missing.status_code == 404
        assert client.get("/api/chats/zzz/pending").status_code == 404

        broker = runtime.interaction_broker
        pending = broker.register_approval(
            tool="run_python", risk=("write",), arguments={"code": "print(1)"},
            chat_id=chat_id, run_id="r",
        )
        payload = client.get(f"/api/chats/{chat_id}/pending").json()["pending"]
        assert payload[0]["id"] == pending.id
        assert payload[0]["tool"] == "run_python"
        # modal wraca z pełnym payloadem (arguments/allow_session/expires_in)
        assert "arguments" in payload[0] and "expires_in" in payload[0]


def test_two_chats_generate_independently(tmp_path):
    """Runy trackowane per-czat: dwa active chaty generują równolegle."""
    app, runtime, provider = make_app(tmp_path)
    with TestClient(app) as client:
        threads = []
        for message in ("Pierwszy", "Drugi"):
            thread = threading.Thread(
                target=lambda m=message: client.post("/api/chat", json={"message": m})
            )
            threads.append(thread)
            thread.start()
        # Odczekaj, aż oba strumienia wejdą w generowanie (dwa gate'ów w kolejności).
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            generating = [c for c in client.get("/api/chats").json() if c["generating"]]
            if len(generating) == 2:
                break
            time.sleep(0.1)
        provider.release.set()
        for thread in threads:
            thread.join(timeout=10)

        summaries = client.get("/api/chats").json()
        assert len(summaries) == 2
        assert not any(c["generating"] for c in summaries)
        assert all(c["generated_at"] > c["read_at"] for c in summaries)
        assert all(
            client.get(f"/api/chats/{c['id']}").json()["messages"][-1]["content"]
            == "Odpowiedź"
            for c in summaries
        )


# ---------------------------------------------------------------- frontend
def test_frontend_contains_multichat_and_mcp_markup() -> None:
    html = (Path(__file__).resolve().parents[1] / "frontend" / "index.html").read_text(
        encoding="utf-8"
    )
    for marker in (
        # nawigacja: osobna zakłada MCP/Tools oboc Ustawień
        'id="mcp-nav"',
        'id="mcp-panel"',
        'id="mcp-server-list"',
        'id="mcp-form"',
        'id="mcp-config-path"',
        'mcpNav.addEventListener("click", () => activateView("mcp"))',
        # wiele czatów: panes, spinner, nieprzeczytane/pending dotki, toast
        "const panes = new Map();",
        "function chatRunFlags(chat)",
        "function setActiveChat(chatId)",
        "function setPaneGenerating(",
        'spin.className = "row-spin"',
        'dot.className = "row-dot unread"',
        'dot.className = "row-dot pending"',
        'banner.className = "pane-banner"',
        "async function restorePendingInteraction(",
        "Zakończono odpowiedź w czacie",
        "/api/chats/${encodeURIComponent(key)}/read",
        # API MCP z frontu
        'await api("/api/mcp/servers")',
        "/tools/policy",
        "/enabled`, {",
        'action: server?.connected ? "disconnect" : "connect"',
    ):
        assert marker in html, f"brak fragmentu GUI: {marker}"
