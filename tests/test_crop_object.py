"""Testy #98: crop_image(object=...) - ramkę ustala osobne zapytanie do modelu."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import CropBenchmark as bench
from core.AgentFlow import _ParseBox
from core.Attachments import AttachmentStore
from core.PromptBuilder import CROP_RULE, LocateFormatError
from handlers.OllamaHandle import OllamaHandler
from handlers.ToolHandle import ToolHandle, use_tool_session
from tests.test_crop_benchmark import FakeProvider, image_bytes
from tools.ImageTools import crop_image, register_tools

CHAT = "a" * 32
FOUND = '```json\n{"bbox_2d": [250, 250, 500, 750]}\n```'


@pytest.mark.parametrize("text,expected", [
    (FOUND, (0.25, 0.25, 0.5, 0.75)),
    ('[{"bbox_2d": [100.5, 0, 1000, 1000], "label": "pies"}]', (0.1005, 0, 1, 1)),
    ('{"bbox_2d": null}', None),
    ("Nie widzę psa.", None),
    ('{"bbox_2d": [null, null, null, null]}', None),  # tak qwen3.5 zgłaszał brak psa (C14)
    ("[1500, 250, 1800, 750] albo [250, 250, 500, 750]", (0.25, 0.25, 0.5, 0.75)),  # pierwsza poprawna
    ("", None),
    (None, None),
])
def test_parse_box(text, expected):
    assert _ParseBox(text) == expected


@pytest.mark.parametrize("text", [
    "[500, 250, 250, 750]",                  # odwrócona ramka
    "[250, 250, 1500, 750]",                 # piksele zamiast skali 0-1000 (qwen2.5vl)
    "\n [0.39, 0.13, 0.87, 0.87]",           # ułamki 0-1 (moondream) - dawniej wycinek na kilka pikseli
    '{"bbox_2d": [0, 0, 1, 1]}',
    '{"bbox_2d": [500, 500, 503, 900]}',     # bok 0,3% obrazu
])
def test_parse_box_rejects_other_formats(text):
    """#108: ramka jest, ale nie w skali 0-1000 - błąd zamiast „nie ma” albo śmieciowego wycinka."""
    with pytest.raises(LocateFormatError):
        _ParseBox(text)


def test_crop_reports_unsupported_box_format(tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    source = store.save(image_bytes(), chat_id=CHAT)

    def locate(*_):
        raise LocateFormatError("[0.39, 0.13, 0.87, 0.87]")

    with use_tool_session({"attachment_store": store, "chat_id": CHAT, "locate_object": locate}):
        result = crop_image(source.id, object="pies")
    assert result["success"] is False and "nieobsługiwanym formacie" in result["error"]
    assert [a.id for a in store.list_for_chat(CHAT)] == [source.id]  # nic nie zapisano


class ObjectProvider(FakeProvider):
    """Model prosi o wycięcie obiektu; na osobne pytanie o ramkę odpowiada `located`."""

    def __init__(self, source, located=FOUND, arguments=None, reject_extra=False):
        super().__init__()
        self.arguments = {"attachment_id": source, "object": "pies", **(arguments or {})}
        self.located, self.reject_extra = located, reject_extra
        self.requests, self.locate_requests = [], []

    def ChatNoTools(self, messages, **kwargs):
        if self.reject_extra and "extra_body" in kwargs:
            raise ValueError("unknown field: think")
        self.locate_requests.append(messages)
        if isinstance(self.located, Exception):
            raise self.located
        return NS(choices=[NS(message=NS(content=self.located))])

    def ChatStream(self, messages, **kwargs):
        self.requests.append(messages)
        content = calls = None
        if messages[-1]["role"] == "tool":
            content = "Gotowe."
        else:
            calls = [NS(id="call-1", index=0, function=NS(
                name="crop_image", arguments=json.dumps(self.arguments)))]
        yield NS(choices=[NS(delta=NS(content=content, tool_calls=calls, reasoning_content=None))])


@pytest.fixture
def run(tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    source = store.save(image_bytes(), name="zdjecie.jpg", chat_id=CHAT)  # 800x400
    agents = []

    def _run(with_image=True, **provider_options):
        provider = ObjectProvider(source.id, **provider_options)
        agent = bench.build_agent("fake", "http://fake/v1", tmp_path, 30, provider.bind)
        agents.append(agent)
        agent.bind_attachments(store, CHAT)
        events = list(agent.stream("Wytnij psa.", [source] if with_image else None))
        assert not [e for e in events if e["type"] == "error"], events
        [tool] = [m for m in agent.flow.context if m["role"] == "tool"]
        payload = json.loads(tool["content"])  # koperta ToolHandle: success/error na zewnątrz
        result = {**(payload["result"] or {}), "success": payload["success"], "error": payload["error"]}
        return provider, result, agent.flow.context

    yield _run
    for agent in agents:
        agent.handler.close()


def test_object_is_located_by_separate_request(run):
    provider, result, context = run()
    assert result["success"] is True and result["box_px"] == [200, 100, 400, 300]
    assert (result["width"], result["height"]) == (200, 200)
    # Osobne zapytanie: jeden obraz i opis obiektu, bez prompta agenta i historii.
    [[message]] = provider.locate_requests
    assert [part["type"] for part in message["content"]] == ["image_url", "text"]
    assert "pies" in message["content"][1]["text"]
    assert "bbox_2d" not in json.dumps(context)


def test_provider_without_thinking_switch_is_retried(run):
    provider, result, _ = run(reject_extra=True)
    assert result["success"] is True and len(provider.locate_requests) == 1


def test_object_wins_over_guessed_coordinates(run):
    _, result, _ = run(arguments={"left": 0, "top": 0, "right": 10, "bottom": 10})
    assert result["box_px"] == [200, 100, 400, 300]


@pytest.mark.parametrize("located,fragment", [
    ('{"bbox_2d": null}', "Nie znaleziono"),
    (ConnectionError("http://sekret:11434"), "błąd modelu"),
])
def test_missing_object_or_model_error_creates_no_file(run, tmp_path, located, fragment):
    _, result, _ = run(located=located)
    assert result["success"] is False and fragment in result["error"]
    assert "sekret" not in result["error"]
    assert len(AttachmentStore(tmp_path / "attachments").list_for_chat(CHAT)) == 1


def test_crop_rule_is_sent_only_with_images_and_not_stored(run):
    provider, _, context = run()
    assert CROP_RULE in provider.requests[0][0]["content"]
    assert CROP_RULE not in context[0]["content"]
    provider, _, _ = run(with_image=False)
    assert CROP_RULE not in provider.requests[0][0]["content"]


def test_crop_without_object_and_box_or_without_model(tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    source = store.save(image_bytes(), chat_id=CHAT)
    with use_tool_session({"attachment_store": store, "chat_id": CHAT}):
        assert "object" in crop_image(source.id)["error"]
        assert "nie jest dostępne" in crop_image(source.id, object="pies")["error"]


def test_object_parameter_reaches_the_model():
    """Model widzi tylko początek opisu narzędzia, więc `object` musi się w nim zmieścić."""
    handle = ToolHandle()
    register_tools(handle)
    sent = {t["function"]["name"]: t["function"] for t in OllamaHandler._CompactTools(handle.get_tools_list())}
    assert "object=what to cut" in sent["crop_image"]["description"]
    assert sent["crop_image"]["parameters"]["required"] == ["attachment_id"]


@pytest.mark.parametrize("lost_id", ["", "f" * 32, "zdjecie.jpg"])
def test_lost_id_falls_back_to_the_only_image(run, lost_id):
    _, result, _ = run(arguments={"attachment_id": lost_id})
    assert result["success"] is True and result["box_px"] == [200, 100, 400, 300]


def test_lost_id_is_not_guessed_between_images_or_chats(tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    foreign = store.save(image_bytes(), chat_id="b" * 32)
    scope = {"attachment_store": store, "chat_id": CHAT, "locate_object": lambda *_: (0.25, 0.25, 0.5, 0.75)}
    with use_tool_session(scope):
        assert crop_image(foreign.id, object="pies")["success"] is False  # w tym czacie nic nie ma
    first = store.save(image_bytes(), chat_id=CHAT)
    with use_tool_session(scope):
        assert crop_image(foreign.id, object="pies")["source_attachment_id"] == first.id
        assert crop_image("", 0, 0, 10, 10)["success"] is False  # piksele: ID nadal wymagane
        # Wycinek jest drugim obrazem w czacie, więc nie wiadomo już, o który chodzi.
        assert "wymagane" in crop_image("", object="pies")["error"]
        assert crop_image(first.id, object="pies")["source_attachment_id"] == first.id
    with use_tool_session({**scope, "attachment_ids": [first.id]}):  # zdjęcie z bieżącej wiadomości
        assert crop_image("", object="pies")["source_attachment_id"] == first.id
