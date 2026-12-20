"""Testy #108: benchmarks/locate_benchmark.py bez prawdziwego modelu i detektora."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import locate_benchmark as bench  # noqa: E402
from tests.test_crop_benchmark import image_bytes  # noqa: E402

CASE = {"id": "T1", "size": [800, 400], "object": "pies", "box": [200, 100, 400, 300]}


class FakeChat:
    def __init__(self, *answers):
        self.answers, self.questions = list(answers), []

    def ask(self, content, max_tokens):
        self.questions.append(content)
        return self.answers.pop(0)


class FakeDetector:
    def locate(self, image_bytes, query, position=None):
        self.args = (query, position)
        return (0.25, 0.25, 0.5, 0.75)


@pytest.mark.parametrize("box,expected", [
    ([200, 100, 400, 300], "hit"), ([0, 0, 50, 50], "miss"), (None, "not_found"),
])
def test_status_with_object(box, expected):
    assert bench.status(CASE, box) == expected


def test_status_without_object():
    absent = {**CASE, "box": None}
    assert bench.status(absent, None) == "absent_ok"
    assert bench.status(absent, [0, 0, 10, 10]) == "false_box"
    assert bench.status(absent, None, format_error=True) == "format_error"


def test_model_box_in_our_scale():
    row = bench.run_model(CASE, image_bytes(), FakeChat('{"bbox_2d": [250, 250, 500, 750]}'))
    assert row["box"] == [200, 100, 400, 300] and row["format_error"] is False
    assert row["iou_by_hypothesis"]["norm1000_xyxy"] == 1.0


def test_model_box_in_fractions_is_a_format_error():
    row = bench.run_model(CASE, image_bytes(), FakeChat("[0.25, 0.25, 0.5, 0.75]"))
    assert row["box"] is None and row["format_error"] is True
    assert row["iou_by_hypothesis"]["norm1_xyxy"] == 1.0  # diagnostyka pokazuje właściwy układ


def test_detector_gets_english_query_and_position():
    detector = FakeDetector()
    chat = FakeChat('{"object": "dog", "position": "left"}')
    row = bench.run_detector(CASE, image_bytes(), chat, detector)
    assert detector.args == ("dog", "left") and row["box"] == [200, 100, 400, 300]
    assert "pies" in chat.questions[0]
