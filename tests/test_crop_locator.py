"""Testy #108: wybór lokalizatora ramki (detektor albo model) przy crop_image(object=...)."""
import io
import json
from types import SimpleNamespace as NS
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import CropBenchmark as bench
import core.AgentFlow as flow_module
import handlers.DetectorHandle as detector_module
from core.AgentAdapter import create_agent
from core.AgentFlow import AgentFlow, _ParseDetectorQuery
from core.Attachments import AttachmentStore
from core.ChatStore import SettingsStore
from handlers.ToolHandle import ToolHandle
from handlers.DetectorHandle import LocatorUnavailableError, ObjectDetector, _query, candidates, pick_box
from tests.test_crop_benchmark import image_bytes
from tests.test_crop_object import CHAT, ObjectProvider


class QueryProvider(ObjectProvider):
    """Jak ObjectProvider, ale na pytanie bez obrazu (nazwa dla detektora) odpowiada `query`."""

    def __init__(self, source, query='{"object": "dog", "position": null}', **options):
        super().__init__(source, **options)
        self.query, self.query_requests = query, []

    def ChatNoTools(self, messages, **kwargs):
        if isinstance(messages[0]["content"], str):  # zapytanie tekstowe = nazwa dla detektora
            self.query_requests.append(messages[0]["content"])
            return NS(choices=[NS(message=NS(content=self.query))])
        return super().ChatNoTools(messages, **kwargs)


class FakeDetector:
    def __init__(self, found=(0.5, 0.5, 0.75, 1.0), error=None):
        self.found, self.error = found, error
        self.calls, self.preloads = [], 0

    def preload(self):
        self.preloads += 1

    def locate(self, image_bytes, description, position=None):
        self.calls.append((Image.open(io.BytesIO(image_bytes)).size, description, position))
        if self.error:
            raise self.error
        return self.found


@pytest.fixture
def run(tmp_path, monkeypatch):
    store = AttachmentStore(tmp_path / "attachments")
    source = store.save(image_bytes(), name="zdjecie.jpg", chat_id=CHAT)  # 800x400
    agents = []

    def _run(locator, detector=None, installed=True, **provider_options):
        monkeypatch.setattr(flow_module, "missing_dependencies", lambda: () if installed else ("torch",))
        provider = QueryProvider(source.id, **provider_options)
        agent = bench.build_agent("fake", "http://fake/v1", tmp_path, 30, provider.bind, locator=locator)
        agents.append(agent)
        agent.flow.detector = detector
        agent.bind_attachments(store, CHAT)
        list(agent.stream("Wytnij psa.", [source]))
        [tool] = [m for m in agent.flow.context if m["role"] == "tool"]
        payload = json.loads(tool["content"])
        result = {**(payload["result"] or {}), "success": payload["success"], "error": payload["error"]}
        return provider, result

    yield _run
    for agent in agents:
        agent.handler.close()


@pytest.mark.parametrize("locator", ["detector", "auto"])
def test_detector_finds_the_box_instead_of_the_model(run, locator):
    detector = FakeDetector()
    provider, result = run(locator, detector)
    assert result["success"] is True and result["box_px"] == [400, 200, 600, 400]
    assert detector.calls == [((800, 400), "dog", None)]
    assert provider.locate_requests == []  # model czatu nie dostał pytania o ramkę
    [query] = provider.query_requests      # tylko o angielską nazwę, bez obrazu
    assert "pies" in query
    assert detector.preloads >= 1          # wczytanie w tle przy wiadomości ze zdjęciem


def test_model_locator_ignores_detector(run):
    detector = FakeDetector()
    provider, result = run("model", detector)
    assert result["box_px"] == [200, 100, 400, 300]  # ramka z odpowiedzi modelu (FOUND)
    assert detector.calls == [] and detector.preloads == 0 and len(provider.locate_requests) == 1


def test_auto_without_packages_asks_the_model(run):
    detector = FakeDetector()
    provider, result = run("auto", detector, installed=False)
    assert result["box_px"] == [200, 100, 400, 300] and detector.calls == []


def test_auto_falls_back_to_model_when_detector_fails(run):
    detector = FakeDetector(error=LocatorUnavailableError("brak internetu"))
    provider, result = run("auto", detector)
    assert result["success"] is True and result["box_px"] == [200, 100, 400, 300]
    assert len(detector.calls) == 1 and len(provider.locate_requests) == 1


def test_detector_mode_reports_unavailable_detector(run, monkeypatch):
    monkeypatch.setattr(detector_module, "missing_dependencies", lambda: ("torch", "transformers"))
    provider, result = run("detector", ObjectDetector())
    assert result["success"] is False
    assert "torch, transformers" in result["error"] and "Nic nie wycięto" in result["error"]
    assert provider.locate_requests == []  # wybrano detektor - bez cichego przejścia na model


def test_detector_not_finding_object_creates_no_file(run, tmp_path):
    _, result = run("detector", FakeDetector(found=None))
    assert result["success"] is False and "Nie znaleziono" in result["error"]
    assert len(AttachmentStore(tmp_path / "attachments").list_for_chat(CHAT)) == 1


def test_position_reaches_detector(run):
    detector = FakeDetector()
    run("detector", detector, query='```json\n{"object": "face", "position": "left"}\n```',
        arguments={"object": "twarz osoby po lewej"})
    assert detector.calls == [((800, 400), "face", "left")]


def test_unreadable_query_answer_sends_description_unchanged(run):
    detector = FakeDetector()
    run("detector", detector, query="Nie wiem.")
    assert detector.calls == [((800, 400), "pies", None)]


@pytest.mark.parametrize("text,expected", [
    ('{"object": "red mug", "position": null}', ("red mug", None)),
    ('```json\n{"object": " face ", "position": "Left"}\n```', ("face", "left")),
    ('{"object": "dog", "position": "behind"}', ("dog", None)),  # nieznane położenie pomijamy
    ('{"object": ""}', None),
    ("dog", None),
    (None, None),
])
def test_parse_detector_query(text, expected):
    assert _ParseDetectorQuery(text) == expected


def test_unknown_locator_is_rejected():
    with pytest.raises(ValueError):
        AgentFlow(crop_locator="yolo", provider=ObjectProvider("x").bind(None))


def test_settings_default_and_create_agent(tmp_path):
    settings = SettingsStore(tmp_path / "settings.json").get()
    assert settings["crop_locator"] == "auto"
    tools = ToolHandle()
    agent = create_agent({**settings, "ollama_endpoint": "http://fake/v1", "ollama_model": "fake",
                          "crop_locator": "detector"}, tool_handle=tools, provider=ObjectProvider("x").bind(tools))
    assert agent.flow.crop_locator == "detector"


def test_candidates_are_clipped_fractions():
    found = candidates([0.4, 0.5, 0.9], [[0, 0, 10, 10], [-5, -5, 120, 60], [50, 10, 50, 40]], 100, 50)
    assert found == [(0.4, (0, 0, 0.1, 0.2)), (0.5, (0, 0, 1, 1))]  # zerowa szerokość odpada


# Trzy twarze jak w C05/C15 (kolejność wyników detektora inna niż od lewej do prawej).
FACES = [(0.57, (0.62, 0.2, 0.68, 0.4)), (0.55, (0.47, 0.2, 0.53, 0.4)), (0.47, (0.3, 0.25, 0.37, 0.45))]


@pytest.mark.parametrize("position,expected", [
    (None, FACES[0][1]), ("left", FACES[2][1]), ("right", FACES[0][1]), ("top", FACES[0][1]),
    ("bottom", FACES[2][1]), ("center", FACES[1][1]), ("largest", FACES[2][1]),
])
def test_pick_box(position, expected):
    assert pick_box(FACES, position) == expected


def test_pick_box_without_candidates():
    assert pick_box([], "left") is None


def test_query_format():
    assert _query("  Face of the  Person ") == "face of the person."
    assert _query("dog.") == "dog."
