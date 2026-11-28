"""Tests #51 (slices F+G): tools/ImageTools.py - inspekcja po ID, scope sesji, zero ścieżek."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from PIL import Image
import io

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.Attachments import AttachmentStore
from handlers.ToolHandle import ToolHandle, use_tool_session
from tools.ImageTools import (
    crop_image,
    inspect_image,
    list_attachments,
    register_tools,
    resize_image,
)

CHAT = "a" * 32
OTHER = "b" * 32


def png_bytes(size=(8, 6)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def store(tmp_path):
    return AttachmentStore(tmp_path / "attachments")


@pytest.fixture
def tools():
    handle = ToolHandle()
    register_tools(handle)
    return handle


def scope(store, chat_id, ids=()):
    return {"chat_id": chat_id, "attachment_store": store, "attachment_ids": list(ids)}


# --------------------------------------------------------------- inspect_image
def test_inspect_image_returns_metadata_without_paths(store):
    attachment = store.save(png_bytes((12, 9)), name="kot.png", chat_id=CHAT)
    with use_tool_session(scope(store, CHAT, [attachment.id])):
        result = inspect_image()
    assert result["success"] is True
    assert result["id"] == attachment.id
    assert (result["name"], result["mime_type"], result["width"], result["height"]) == (
        "kot.png", "image/png", 12, 9)
    assert result["aspect_ratio"] == round(12 / 9, 3)
    dumped = json.dumps(result)
    assert str(store.directory) not in dumped


def test_inspect_image_by_explicit_id_and_index(store):
    one = store.save(png_bytes((6, 4)), name="one.png", chat_id=CHAT)
    two = store.save(png_bytes((8, 6)), name="two.png", chat_id=CHAT)
    with use_tool_session(scope(store, CHAT, [two.id, one.id])):
        assert inspect_image(index=1)["id"] == two.id      # kolejność z bieżącej message
        assert inspect_image(attachment_id=one.id)["id"] == one.id


def test_inspect_image_out_of_range_and_bad_index(store):
    attachment = store.save(png_bytes(), chat_id=CHAT)
    with use_tool_session(scope(store, CHAT, [attachment.id])):
        out_of_range = inspect_image(index=5)
        assert out_of_range["success"] is False and "poza zakresem" in out_of_range["error"]
        bad = inspect_image(index="two")
        assert bad["success"] is False and "liczbą" in bad["error"]


def test_inspect_image_rejects_attachment_of_another_chat(store):
    foreign = store.save(png_bytes(), chat_id=OTHER)
    with use_tool_session(scope(store, CHAT)):
        result = inspect_image(attachment_id=foreign.id)
    assert result["success"] is False and "czacie" in result["error"]
    assert str(store.directory) not in json.dumps(result)


def test_inspect_image_without_session_scope(tools):
    with use_tool_session({}):
        result = inspect_image()
    assert result["success"] is False and "sesj" in result["error"]


# --------------------------------------------------------------- list_attachments
def test_list_attachments_is_scoped_to_the_chat(store):
    mine = store.save(png_bytes(), name="mine.png", chat_id=CHAT)
    theirs = store.save(png_bytes(), name="theirs.png", chat_id=OTHER)
    with use_tool_session(scope(store, CHAT, [mine.id])):
        result = list_attachments()
    assert result["success"] is True and result["count"] == 1
    assert [item["id"] for item in result["attachments"]] == [mine.id]
    assert theirs.id not in json.dumps(result)
    assert result["current_attachment_ids"] == [mine.id]


def test_list_attachments_empty_chat(store):
    with use_tool_session(scope(store, CHAT)):
        result = list_attachments()
    assert result["success"] is True and result["count"] == 0


# ------------------------------------------------- ToolHandle envelope + scope
def test_registration_and_envelope_shape(tools, store):
    names = {tool["function"]["name"] for tool in tools.get_tools_list()}
    assert names == {"inspect_image", "list_attachments", "resize_image", "crop_image"}
    with use_tool_session(scope(store, CHAT)):
        raw = tools.execute_tool("list_attachments", {})
    payload = json.loads(raw)
    assert payload["success"] is True and payload["result"]["count"] == 0
    assert payload["error"] is None


def test_session_scope_is_visible_inside_tool_thread(store):
    """AgentFlow executes tools w wątku ThreadPoolExecutor - scope musi być widoczny."""
    attachment = store.save(png_bytes(), name="kot.png", chat_id=CHAT)

    class ToolCallingProvider:
        def __init__(self, tools):
            self.ToolsHandle = tools
            self.base_url = "http://fake/v1"
            self.model = "vision-model"

        def GetModels(self):
            return [NS(id=self.model)]

        def SetModel(self, name):
            self.model = name
            return True

        def GetNumCtx(self):
            return 16384

        def EnsureContextBudget(self, messages, **kwargs):
            return None

        def supports_vision(self):
            return True

        def ChatStream(self, messages, **kwargs):
            ran_tools = any(message.get("role") == "tool" for message in messages)
            if not ran_tools:
                call = NS(id="call-1", function=NS(name="inspect_image", arguments='{"index": 1}'))
                yield NS(choices=[NS(delta=NS(content=None, tool_calls=[call],
                                            reasoning_content=None))])
                return
            yield NS(choices=[NS(delta=NS(content="Kot.", tool_calls=None,
                                        reasoning_content=None))])

        def close(self):
            pass

    from core.AgentAdapter import OllamaAgent

    tools = ToolHandle()
    register_tools(tools)
    provider = ToolCallingProvider(tools)
    agent = OllamaAgent("http://fake/v1", "", system_prompt="SYS", tool_handle=tools,
                        provider=provider, attachment_store=store, chat_id=CHAT)
    list(agent.stream("Opisz", [attachment]))

    tool_messages = [message for message in agent.flow.context if message.get("role") == "tool"]
    assert tool_messages, "narzędzie nie zostało wywołane"
    payload = json.loads(tool_messages[0]["content"])
    assert payload["success"] is True
    assert payload["result"]["id"] == attachment.id
    assert str(store.directory) not in tool_messages[0]["content"]


# =============================================== #70: resize_image / crop_image
def quadrant_png(size=(4, 4)):
    """Obraz z czterema kolorowymi ćwiartkami - pozwala sprawdzić piksele po cropie."""
    width, height = size
    image = Image.new("RGB", size)
    colors = {(0, 0): (255, 0, 0), (1, 0): (0, 255, 0), (0, 1): (0, 0, 255), (1, 1): (255, 255, 0)}
    for x in range(width):
        for y in range(height):
            image.putpixel((x, y), colors[(x * 2 // width, y * 2 // height)])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def open_result(store, result):
    return Image.open(io.BytesIO(store.read_bytes(CHAT, result["id"])))


def test_resize_creates_new_attachment_with_exact_size(store):
    source = store.save(png_bytes((40, 30)), name="kot.png", chat_id=CHAT)
    original = store.read_bytes(CHAT, source.id)
    with use_tool_session(scope(store, CHAT, [source.id])):
        result = resize_image(source.id, 20, 15)
    assert result["success"] is True
    assert result["id"] != source.id and result["source_attachment_id"] == source.id
    assert (result["width"], result["height"], result["mime_type"]) == (20, 15, "image/png")
    assert result["operation"] == "resize" and result["name"] == "kot-20x15.png"
    assert open_result(store, result).size == (20, 15)
    # oryginał nietknięty, wynik jest osobnym załącznikiem tego samego czatu
    assert store.read_bytes(CHAT, source.id) == original
    assert {item.id for item in store.list_for_chat(CHAT)} == {source.id, result["id"]}
    assert str(store.directory) not in json.dumps(result)


def test_crop_returns_expected_pixels(store):
    source = store.save(quadrant_png((4, 4)), name="cwiartki.png", chat_id=CHAT)
    with use_tool_session(scope(store, CHAT)):
        result = crop_image(source.id, 2, 0, 4, 2)  # prawa górna ćwiartka; right/bottom wyłączne
    assert result["success"] is True
    assert (result["width"], result["height"]) == (2, 2)
    image = open_result(store, result).convert("RGB")
    assert {image.getpixel((x, y)) for x in range(2) for y in range(2)} == {(0, 255, 0)}


def test_jpeg_stays_jpeg_and_gif_becomes_png(store):
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), "blue").save(buffer, format="JPEG")
    jpeg = store.save(buffer.getvalue(), name="a.jpg", chat_id=CHAT)
    buffer = io.BytesIO()
    Image.new("P", (10, 10)).save(buffer, format="GIF")
    gif = store.save(buffer.getvalue(), name="b.gif", chat_id=CHAT)
    with use_tool_session(scope(store, CHAT)):
        jpeg_result = resize_image(jpeg.id, 5, 5)
        gif_result = crop_image(gif.id, 0, 0, 5, 5)
    assert jpeg_result["mime_type"] == "image/jpeg" and jpeg_result["name"] == "a-5x5.jpg"
    assert gif_result["mime_type"] == "image/png" and "PNG" in gif_result["note"]


@pytest.mark.parametrize("width,height,fragment", [
    (0, 10, "width"),
    (10, -3, "height"),
    (10.5, 10, "width"),
    (True, 10, "width"),
    ("abc", 10, "width"),
    (None, 10, "width"),
])
def test_resize_rejects_bad_dimensions(store, width, height, fragment):
    source = store.save(png_bytes(), chat_id=CHAT)
    with use_tool_session(scope(store, CHAT)):
        result = resize_image(source.id, width, height)
    assert result["success"] is False and fragment in result["error"]
    assert len(store.list_for_chat(CHAT)) == 1


def test_resize_accepts_integral_float_and_numeric_string(store):
    source = store.save(png_bytes((8, 6)), chat_id=CHAT)
    with use_tool_session(scope(store, CHAT)):
        result = resize_image(source.id, 4.0, "3")
    assert result["success"] is True and (result["width"], result["height"]) == (4, 3)


@pytest.mark.parametrize("box,fragment", [
    ((0, 0, 9, 6), "poza obraz"),      # right > width - bez cichego przycinania do granic
    ((0, 0, 8, 7), "poza obraz"),
    ((4, 0, 4, 6), "left < right"),
    ((0, 5, 8, 2), "top < bottom"),
    ((-1, 0, 4, 4), "left"),
])
def test_crop_rejects_bad_rectangle(store, box, fragment):
    source = store.save(png_bytes((8, 6)), chat_id=CHAT)
    with use_tool_session(scope(store, CHAT)):
        result = crop_image(source.id, *box)
    assert result["success"] is False and fragment in result["error"]
    assert len(store.list_for_chat(CHAT)) == 1


def test_resize_respects_pixel_limit(store, monkeypatch):
    import tools.ImageTools as image_tools

    monkeypatch.setattr(image_tools, "MAX_PIXELS", 100)
    source = store.save(png_bytes(), chat_id=CHAT)
    with use_tool_session(scope(store, CHAT)):
        result = resize_image(source.id, 11, 10)
    assert result["success"] is False and "limit" in result["error"]
    assert len(store.list_for_chat(CHAT)) == 1


def test_byte_limit_from_attachments_is_reported(store, monkeypatch):
    import core.Attachments as attachments

    source = store.save(png_bytes((2, 2)), chat_id=CHAT)
    monkeypatch.setattr(attachments, "MAX_BYTES", 200)  # szum 64x64 nie zmieści się w 200 B
    noise = Image.effect_noise((64, 64), 100).convert("RGB")
    monkeypatch.setattr(Image.Image, "resize", lambda self, *args, **kwargs: noise)
    with use_tool_session(scope(store, CHAT)):
        result = resize_image(source.id, 64, 64)
    assert result["success"] is False and "Nie zapisano" in result["error"]
    assert str(store.directory) not in result["error"]
    assert len(store.list_for_chat(CHAT)) == 1


def test_edit_tools_reject_attachment_of_another_chat(store):
    foreign = store.save(png_bytes(), chat_id=OTHER)
    with use_tool_session(scope(store, CHAT)):
        resized = resize_image(foreign.id, 4, 4)
        cropped = crop_image(foreign.id, 0, 0, 2, 2)
    for result in (resized, cropped):
        assert result["success"] is False and "czacie" in result["error"]
    assert store.list_for_chat(CHAT) == []
    assert len(store.list_for_chat(OTHER)) == 1


def test_edit_tools_reject_missing_id_paths_and_no_session(store):
    with use_tool_session(scope(store, CHAT)):
        assert "attachment_id" in resize_image("", 4, 4)["error"]
        traversal = crop_image("../../etc/passwd", 0, 0, 1, 1)
        assert traversal["success"] is False and "Nie znaleziono" in traversal["error"]
    with use_tool_session({}):
        assert "sesj" in resize_image("a" * 32, 4, 4)["error"]


EDIT_CALLS = (
    ("resize_image", {"width": 4, "height": 4}),
    ("crop_image", {"left": 0, "top": 0, "right": 2, "bottom": 2}),
)


def test_edit_tools_are_write_risk_and_need_approval(tools, store):
    """Polityka zgód (#53): bez zgody funkcja nie jest wywoływana, plik nie powstaje."""
    source = store.save(png_bytes(), chat_id=CHAT)
    with use_tool_session(scope(store, CHAT)):
        for name, args in EDIT_CALLS:
            args = {"attachment_id": source.id, **args}
            prepared = tools.prepare_tool_call(name, args)
            assert "write" in prepared.risk and prepared.requires_approval
            payload = json.loads(tools.execute_tool(name, args))
            assert payload["success"] is False
            assert payload["result"]["code"] == "approval_required"
    assert [item.id for item in store.list_for_chat(CHAT)] == [source.id]


@pytest.mark.parametrize("name,args", EDIT_CALLS)
def test_denied_policy_creates_no_file(store, name, args):
    handle = ToolHandle(policy_overrides={name: "deny"})
    register_tools(handle)
    source = store.save(png_bytes(), chat_id=CHAT)
    with use_tool_session(scope(store, CHAT)):
        payload = json.loads(handle.execute_tool(name, {"attachment_id": source.id, **args}))
    assert payload["success"] is False and payload["result"]["denied"] is True
    assert [item.id for item in store.list_for_chat(CHAT)] == [source.id]


def test_approved_call_returns_standard_envelope(store):
    handle = ToolHandle(policy_overrides={"resize_image": "allow"})
    register_tools(handle)
    source = store.save(png_bytes((8, 6)), chat_id=CHAT)
    with use_tool_session(scope(store, CHAT)):
        payload = json.loads(handle.execute_tool(
            "resize_image", {"attachment_id": source.id, "width": 4, "height": 3}))
    assert payload["success"] is True and payload["error"] is None
    result = payload["result"]
    assert (result["width"], result["height"], result["mime_type"]) == (4, 3, "image/png")
    assert store.get(CHAT, result["id"]).chat_id == CHAT
