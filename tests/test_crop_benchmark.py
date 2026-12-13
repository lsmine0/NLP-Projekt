"""Testy samego harnessu #85 (geometria, odczyt wywołań), bez prawdziwego modelu."""
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import CropBenchmark as bench

CASE = {"id": "X", "image": "x.png", "size": [800, 400], "prompt": "Wytnij psa.", "box": [200, 100, 400, 300]}


def image_bytes(size=(800, 400)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, format="JPEG")
    return buffer.getvalue()


def crop(source, box, created="c1", success=True):
    return {"name": "crop_image", "arguments": dict(zip(bench.CROP_ARGS, box), attachment_id=source),
            "success": success, "error": None, "created_id": created if success else None}


def test_iou_and_coverage():
    assert bench.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert bench.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert bench.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert bench.coverage((0, 0, 100, 100), (10, 10, 20, 20)) == 1


@pytest.mark.parametrize("box,status", [
    ([200, 100, 400, 300], "hit"),
    ([200, 100, 400, 250], "partial"),
    ([0, 0, 100, 100], "miss"),
])
def test_statuses(box, status):
    assert bench.evaluate(CASE, [crop("s", box)], "s", (800, 400))["status"] == status


def test_no_crop_and_absent_object():
    assert bench.evaluate(CASE, [], "s", (800, 400))["status"] == "no_crop"
    absent = {**CASE, "box": None}
    assert bench.evaluate(absent, [], "s", (800, 400))["status"] == "absent_no_crop"
    assert bench.evaluate(absent, [crop("s", [0, 0, 9, 9])], "s", (800, 400))["status"] == "false_crop"


def test_object_not_found_by_tool_is_not_a_false_crop():
    """Narzędzie samo zgłosiło brak obiektu (#98) - to poprawny wynik, nie fałszywy wycinek."""
    absent = {**CASE, "box": None}
    call = {"name": "crop_image", "arguments": {"attachment_id": "s", "object": "pies"},
            "success": False, "error": "Nie znaleziono", "created_id": None}
    assert bench.evaluate(absent, [call], "s", (800, 400))["status"] == "absent_no_crop"
    found = {**call, "success": True, "created_id": "c", "box_px": [0, 0, 9, 9]}
    assert bench.evaluate(absent, [found], "s", (800, 400))["status"] == "false_crop"


def test_failed_normalized_crop_is_diagnosed():
    """Model podał skalę 0-1000; narzędzie odrzuciło, ale diagnostyka to wykrywa."""
    result = bench.evaluate(CASE, [crop("s", [250, 250, 500, 750], success=False)], "s", (800, 400))
    assert result["status"] == "no_crop" and result["failed_crop_attempts"] == 1
    assert result["first_attempt_iou_by_scale"]["normalized_1000"] == 1
    assert result["first_attempt_iou_by_scale"]["pixels"] < 0.5


def test_chained_resize_and_crop_map_to_original():
    resize = {"name": "resize_image", "arguments": {"attachment_id": "s", "width": 400, "height": 200},
              "success": True, "error": None, "created_id": "r"}
    calls = [resize, crop("r", [50, 0, 250, 200], "c1"), crop("c1", [50, 50, 150, 150], "c2")]
    assert bench.final_crop(calls, "s", CASE["size"]) == ("c2", [200, 100, 400, 300])


def test_square_variant_scales_image_and_box():
    case, data = bench.to_square(CASE, image_bytes(), 1000)  # 800x400 -> 1000x500, margines 250 px
    assert case["size"] == [1000, 1000] and case["box"] == [250, 375, 500, 625]
    with Image.open(io.BytesIO(data)) as image:
        assert image.size == (1000, 1000)
        assert image.getpixel((500, 500))[0] > 200 and abs(image.getpixel((500, 50))[0] - 128) < 5
    assert bench.to_square({**CASE, "box": None}, image_bytes(), 1000)[0]["box"] is None


def test_shipped_cases_have_valid_boxes():
    for case in json.loads(bench.CASES.read_text(encoding="utf-8"))["test_cases"]:
        if case["box"]:
            x0, y0, x1, y1 = case["box"]
            assert 0 <= x0 < x1 <= case["size"][0] and 0 <= y0 < y1 <= case["size"][1]


class FakeProvider:
    """Wywołuje crop_image z ID wziętym z manifestu wiadomości, potem odpowiada."""
    base_url, model, ToolsHandle = "http://fake/v1", "fake", None

    def bind(self, tools):
        self.ToolsHandle = tools
        return self

    def __init__(self, fail=False):
        self.fail, self.prompt = fail, ""

    def GetModels(self): return [NS(id="fake")]
    def SetModel(self, name): return True
    def GetNumCtx(self): return 16384
    def EnsureContextBudget(self, messages, **kwargs): return None
    def supports_vision(self): return True
    def close(self): pass

    def ChatStream(self, messages, **kwargs):
        if self.fail:
            raise ConnectionError("brak serwera")
        if any(m.get("role") == "tool" for m in messages):
            yield NS(choices=[NS(delta=NS(content="Gotowe.", tool_calls=None, reasoning_content=None))])
            return
        self.prompt = json.dumps(messages[-1]["content"], ensure_ascii=False)
        identifier = self.prompt.split("id=")[1][:32]
        arguments = json.dumps(dict(zip(bench.CROP_ARGS, CASE["box"]), attachment_id=identifier))
        call = NS(id="call-1", index=0, function=NS(name="crop_image", arguments=arguments))
        yield NS(choices=[NS(delta=NS(content=None, tool_calls=[call], reasoning_content=None))])


def run(provider, artifacts=None):
    return bench.run_case(CASE, image_bytes(),
                          lambda workspace: bench.build_agent("fake", "http://fake/v1", workspace, 30, provider.bind),
                          artifacts, "_1")


def test_full_run_through_real_agent_and_tools(tmp_path):
    provider = FakeProvider()
    result = run(provider, tmp_path)
    assert result["status"] == "hit" and result["iou"] == 1, result
    assert result["response"] == "Gotowe."
    assert "x.png" not in provider.prompt  # nazwa pliku nie podpowiada obiektu
    with Image.open(tmp_path / "X_1_wycinek.jpg") as saved:
        assert saved.size == (200, 200)
    assert (tmp_path / "X_1_ramki.jpg").exists()


def test_connection_error_is_not_reported_as_no_crop():
    result = run(FakeProvider(fail=True))
    assert result["status"] == "error"
    assert bench.summarize([result])["hit_rate"] is None


def test_crop_with_lost_id_counts_for_the_image_chosen_by_the_tool():
    call = {"name": "crop_image", "arguments": {"object": "pies"}, "success": True, "error": None,
            "created_id": "c", "source_id": "a", "box_px": [200, 100, 400, 300]}
    assert bench.final_crop([call], "a", (800, 400)) == ("c", [200, 100, 400, 300])
