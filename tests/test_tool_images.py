"""Tests #70: obraz utworzony przez narzędzie (crop/resize) w zdarzeniu, historii i GUI API."""
import io
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.AgentFlow import AgentFlow
from core.Attachments import AttachmentStore
from core.RuntimeConfig import RuntimeConfig
from core.WebGui import create_app
from core.main import build_api_runtime
from tests.test_webgui_tools import ScriptedProvider, stream_delta, stream_fragment

CHAT = "a" * 32
OTHER = "b" * 32


def png_bytes(size=(40, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, format="PNG")
    return buffer.getvalue()


# ------------------------------------------------ AgentFlow._CreatedAttachments
def created(store, raw, source="builtin", chat_id=CHAT):
    flow = NS(session_scope={"chat_id": chat_id, "attachment_store": store})
    prepared = NS(spec=NS(source=source))
    return AgentFlow._CreatedAttachments(flow, prepared, raw)


def raw_result(ids):
    return json.dumps({"success": True, "error": None, "result": {"created_attachment_ids": ids}})


def test_created_attachments_returns_metadata_without_paths(tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    attachment = store.save(png_bytes((12, 9)), name="kot-12x9.png", chat_id=CHAT)
    result = created(store, raw_result([attachment.id]))
    assert result == [{
        "id": attachment.id, "name": "kot-12x9.png", "mime_type": "image/png",
        "width": 12, "height": 9,
    }]
    assert str(store.directory) not in json.dumps(result)


def test_created_attachments_ignores_untrusted_and_unknown(tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    mine = store.save(png_bytes(), chat_id=CHAT)
    foreign = store.save(png_bytes(), chat_id=OTHER)
    # MCP nie może podsunąć ID załącznika do wyświetlenia
    assert created(store, raw_result([mine.id]), source="mcp") == []
    # obcy czat, śmieciowe ID i ścieżki są pomijane
    assert created(store, raw_result([foreign.id, "../../x", 5, mine.id]))[0]["id"] == mine.id
    assert len(created(store, raw_result([foreign.id, "../../x", 5, mine.id]))) == 1
    assert created(store, "nie json") == []
    assert created(store, json.dumps({"success": True, "result": "tekst"})) == []
    assert created(store, raw_result([mine.id]), chat_id=None) == []


# ------------------------------------------------ pełny przepływ przez /api/chat
def run_chat(tmp_path, monkeypatch, decision):
    """Model wywołuje resize_image na wysłanym obrazie; użytkownik podejmuje `decision`."""
    config = RuntimeConfig(
        data_dir=tmp_path / "data", workspace=tmp_path,
        model="test-model", api_key="private-secret",
    )
    scripts: list = []
    runtime = build_api_runtime(
        config, provider_factory=lambda config, tools: ScriptedProvider(config, tools, scripts)
    )
    app = create_app(runtime=runtime)

    # TestClient (Starlette) oddaje odpowiedź dopiero po zakończeniu strumienia, więc
    # decyzję wysyłamy z osobnego wątku tuż po rejestracji zgody - jak użytkownik w GUI.
    broker = runtime.interaction_broker
    register_approval = broker.register_approval
    resolved = []

    def register_and_decide(**kwargs):
        pending = register_approval(**kwargs)
        threading.Timer(
            0.2, lambda: resolved.append(broker.resolve_approval(pending.id, decision))
        ).start()
        return pending

    monkeypatch.setattr(broker, "register_approval", register_and_decide)
    client = TestClient(app)
    client.__enter__()
    upload = client.post("/api/attachments", files={"file": ("kot.png", png_bytes(), "image/png")})
    source_id = upload.json()["id"]
    scripts.extend([
        [stream_delta(tool_calls=[stream_fragment(
            "resize_image", {"attachment_id": source_id, "width": 20, "height": 15}
        )])],
        [stream_delta(content="Gotowe.")],
    ])
    started = time.monotonic()
    response = client.post(
        "/api/chat", json={"message": "zmniejsz o połowę", "attachments": [source_id]}
    )
    assert response.status_code == 200
    assert time.monotonic() - started < 30, "zgoda nie została rozstrzygnięta w trakcie"
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert any(e["type"] == "approval_required" and e["tool"] == "resize_image" for e in events)
    assert resolved and resolved[0].ok
    chat_id = next(event["id"] for event in events if event["type"] == "chat_id")
    return client, runtime, events, chat_id, source_id


def test_resize_result_is_streamed_stored_and_served(tmp_path, monkeypatch):
    client, runtime, events, chat_id, source_id = run_chat(tmp_path, monkeypatch, "allow_once")
    try:
        result = next(e for e in events if e["type"] == "tool_result" and e["tool"] == "resize_image")
        assert result["status"] == "ok"
        [image] = result["attachments"]
        assert image["id"] != source_id
        assert (image["width"], image["height"], image["mime_type"]) == (20, 15, "image/png")

        # historia: referencja przetrwa ponowne otwarcie czatu
        stored = client.get(f"/api/chats/{chat_id}").json()["messages"][-1]
        assert stored["tools"][0]["attachments"] == [image]
        assert "arguments" not in json.dumps(stored)

        # GUI pobiera obraz przez kontrolowany endpoint; oryginał bez zmian
        served = client.get(f"/api/chats/{chat_id}/attachments/{image['id']}")
        assert served.status_code == 200 and served.headers["content-type"] == "image/png"
        assert Image.open(io.BytesIO(served.content)).size == (20, 15)
        original = client.get(f"/api/chats/{chat_id}/attachments/{source_id}")
        assert Image.open(io.BytesIO(original.content)).size == (40, 30)
        # obraz wyniku nie jest dostępny z innego czatu
        assert client.get(f"/api/chats/{OTHER}/attachments/{image['id']}").status_code == 404
    finally:
        client.__exit__(None, None, None)
        runtime.close()


def test_denied_resize_creates_no_file_and_no_image(tmp_path, monkeypatch):
    client, runtime, events, chat_id, source_id = run_chat(tmp_path, monkeypatch, "deny")
    try:
        result = next(e for e in events if e["type"] == "tool_result" and e["tool"] == "resize_image")
        assert result["status"] == "denied" and "attachments" not in result
        stored = client.get(f"/api/chats/{chat_id}").json()["messages"][-1]
        assert "attachments" not in stored["tools"][0]
        assert [a.id for a in runtime.attachment_store.list_for_chat(chat_id)] == [source_id]
    finally:
        client.__exit__(None, None, None)
        runtime.close()
