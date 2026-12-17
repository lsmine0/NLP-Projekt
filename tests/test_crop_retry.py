"""Testy #98: jedno ponowienie, gdy model tylko zapowiedział wycięcie."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import CropBenchmark as bench
from core.AgentFlow import _CROP_RETRY_NUDGE
from core.Attachments import AttachmentStore
from tests.test_crop_benchmark import FakeProvider, image_bytes

CHAT = "b" * 32
ANNOUNCED = "Oczywiście, już się tym zajmuję. Wykadruję psa ze zdjęcia."
CROP = object()  # w scenariuszu: wywołaj crop_image


class Message(NS):
    def model_dump(self, **_):
        return {"role": "assistant", "content": self.content, "tool_calls": [
            {"id": c.id, "type": "function",
             "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in self.tool_calls or ()]}


class ScriptedProvider(FakeProvider):
    """Kolejne odpowiedzi modelu według scenariusza; ostatnia się powtarza."""

    def __init__(self, *script, located='{"bbox_2d": [250, 250, 500, 750]}'):
        super().__init__()
        self.script, self.located, self.requests = script, located, []

    def ChatNoTools(self, messages, **kwargs):
        return NS(choices=[NS(message=NS(content=self.located))])

    def _next(self, messages):
        self.requests.append(messages)
        step = self.script[min(len(self.requests), len(self.script)) - 1]
        if step is not CROP:
            return step, None
        arguments = json.dumps({"attachment_id": self.source, "object": "pies"})
        return None, [NS(id=f"call-{len(self.requests)}", index=0,
                         function=NS(name="crop_image", arguments=arguments))]

    def Chat(self, messages, **kwargs):
        content, calls = self._next(messages)
        return NS(choices=[NS(message=Message(content=content, tool_calls=calls))], usage=None)

    def ChatStream(self, messages, **kwargs):
        content, calls = self._next(messages)
        yield NS(choices=[NS(delta=NS(content=content, tool_calls=calls, reasoning_content=None))])

    @property
    def nudges(self):
        return sum(m["content"] == _CROP_RETRY_NUDGE for r in self.requests for m in r)


@pytest.fixture(params=["stream", "run"])
def ask(request, tmp_path):
    """Obie pętle agenta: strumieniowa (GUI, CLI) i zwykła."""
    agents = []

    def _ask(provider, prompt="Wytnij psa.", with_image=True):
        store = AttachmentStore(tmp_path / "attachments")
        source = store.save(image_bytes(), name="zdjecie.jpg", chat_id=CHAT)
        provider.source = source.id
        agent = bench.build_agent("fake", "http://fake/v1", tmp_path, 30, provider.bind)
        agents.append(agent)
        agent.bind_attachments(store, CHAT)
        attachments = [source] if with_image else None
        if request.param == "stream":
            events = list(agent.stream(prompt, attachments))
            assert not [e for e in events if e["type"] == "error"], events
            answer = "".join(e["text"] for e in events if e["type"] == "token")
        else:
            answer = agent.flow.Run(agent._build_user_content(prompt, attachments))
        crops = sum(m["role"] == "tool" for m in agent.flow.context)
        return answer, crops, agent.flow.context

    yield _ask
    for agent in agents:
        agent.handler.close()


def test_announcement_is_retried_and_crop_is_made(ask):
    provider = ScriptedProvider(ANNOUNCED, CROP, "Gotowe.")
    answer, crops, context = ask(provider)
    assert crops == 1 and len(provider.requests) == 3
    assert answer in (f"{ANNOUNCED}\n\nGotowe.", "Gotowe.")
    assert provider.requests[1][-1] == {"role": "user", "content": _CROP_RETRY_NUDGE}
    assert _CROP_RETRY_NUDGE not in json.dumps(context, ensure_ascii=False)


def test_retry_happens_only_once(ask):
    provider = ScriptedProvider(ANNOUNCED)
    _, crops, _ = ask(provider)
    assert crops == 0 and len(provider.requests) == 2


@pytest.mark.parametrize("script,options", [
    (("Na zdjęciu nie ma psa.",), {}),
    (("Którego psa mam wyciąć?",), {}),
    (("Otwórz program graficzny i zaznacz obiekt. " * 10,), {"prompt": "Jak wykadrować zdjęcie w GIMP?"}),
    (("Widzę psa na trawie.",), {"prompt": "Opisz zdjęcie."}),
    ((ANNOUNCED,), {"with_image": False}),
    ((CROP, "Wykadrowałem psa."), {}),
])
def test_no_retry_when_not_needed(ask, script, options):
    provider = ScriptedProvider(*script)
    ask(provider, **options)
    assert provider.nudges == 0 and len(provider.requests) == len(script)


def test_failed_crop_is_not_forced_again(ask):
    """Po nieudanym (albo odrzuconym) crop_image nie naciskamy na model."""
    provider = ScriptedProvider(CROP, ANNOUNCED, located='{"bbox_2d": null}')
    _, crops, _ = ask(provider)
    assert crops == 1 and provider.nudges == 0
