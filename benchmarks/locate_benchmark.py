"""Pomiar samego szukania ramki przy wycinaniu (#108), bez agenta i narzędzi.

Do każdego zdjęcia z crop_cases.json idzie opis obiektu (pole object), a wynik porównujemy
z ramką wzorcową (IoU). Dwa lokalizatory, tak jak w aplikacji:

- model:    zdjęcie + LOCATE_PROMPT do modelu wizyjnego (AgentFlow._LocateWithModel), ramka
            czytana przez _ParseBox. Dodatkowo diagnostyka: ta sama czwórka liczb odczytana
            w innych układach (piksele, ułamki 0-1, najpierw y), żeby zobaczyć format modelu.
- detector: model czatu zamienia opis na angielską nazwę i położenie (DETECTOR_QUERY_PROMPT,
            bez obrazu), ramkę znajduje Grounding DINO (handlers/DetectorHandle.py).

Pełny przebieg przez agenta mierzy CropBenchmark.py (--locator detector).

Przykład:
    python benchmarks/locate_benchmark.py --images ../test_zdjecia --locator model --model qwen3.5:9b --model gemma3:12b
    python benchmarks/locate_benchmark.py --images ../test_zdjecia --locator detector --model qwen3.5:9b
"""
import argparse
import base64
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from CropBenchmark import CASES, IOU_HIT, iou, load_cases  # noqa: E402
from core.AgentFlow import _ParseBox, _ParseDetectorQuery  # noqa: E402
from core.Attachments import prepare_image  # noqa: E402
from core.PromptBuilder import DETECTOR_QUERY_PROMPT, LOCATE_PROMPT, LocateFormatError  # noqa: E402

_QUAD = re.compile(r"\[\s*" + r"\s*,\s*".join([r"(-?\d+(?:\.\d+)?)"] * 4) + r"\s*\]")
NO_THINKING = {"think": False, "reasoning_effort": "none"}


def hypotheses(quad, size, sent):
    """Ta sama czwórka liczb w różnych układach współrzędnych, w pikselach oryginału."""
    (w, h), (sw, sh), (a, b, c, d) = size, sent, quad
    return {
        "norm1000_xyxy": [a * w / 1000, b * h / 1000, c * w / 1000, d * h / 1000],
        "norm1000_yxyx": [b * w / 1000, a * h / 1000, d * w / 1000, c * h / 1000],
        "pixels_sent": [a * w / sw, b * h / sh, c * w / sw, d * h / sh],
        "norm1_xyxy": [a * w, b * h, c * w, d * h],
    }


def to_pixels(fractions, size):
    return [fractions[0] * size[0], fractions[1] * size[1], fractions[2] * size[0], fractions[3] * size[1]]


def status(case, box, format_error=False):
    """hit / miss / not_found (obiekt jest), absent_ok / false_box (obiektu nie ma) albo
    format_error: ramka była, ale nie w skali 0-1000 (narzędzie nic nie wytnie)."""
    if format_error:
        return "format_error"
    if case["box"] is None:
        return "false_box" if box else "absent_ok"
    if box is None:
        return "not_found"
    return "hit" if iou(box, case["box"]) >= IOU_HIT else "miss"


class Chat:
    def __init__(self, endpoint, model, timeout):
        from openai import OpenAI
        self.client, self.model = OpenAI(base_url=endpoint, api_key="ollama", timeout=timeout), model

    def ask(self, content, max_tokens):
        base = {"model": self.model, "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0}
        try:
            response = self.client.chat.completions.create(**base, extra_body=NO_THINKING)
        except Exception:  # serwer nie zna wyłączania thinkingu - jak AgentFlow._AskNoTools
            response = self.client.chat.completions.create(**base)
        return response.choices[0].message.content or ""


def run_model(case, data, chat):
    payload, mime, sw, sh = prepare_image(data)
    url = f"data:{mime};base64,{base64.b64encode(payload).decode()}"
    raw = chat.ask([{"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": LOCATE_PROMPT.format(description=case["object"])}], 300)
    row = {"raw": raw, "format_error": False, "box": None}
    try:
        found = _ParseBox(raw)
        row["box"] = found and to_pixels(found, case["size"])
    except LocateFormatError:
        row["format_error"] = True
    quad = _QUAD.search(raw)
    if quad and case["box"] is not None:
        row["iou_by_hypothesis"] = {name: round(iou(box, case["box"]), 3) for name, box in
                                    hypotheses([float(v) for v in quad.groups()], case["size"], (sw, sh)).items()}
    return row


def run_detector(case, data, chat, detector):
    query_raw = chat.ask(DETECTOR_QUERY_PROMPT.format(description=case["object"]), 100)
    query, position = _ParseDetectorQuery(query_raw) or (case["object"], None)
    payload, _, _, _ = prepare_image(data)
    found = detector.locate(payload, query, position)
    return {"raw": query_raw, "query": query, "position": position, "format_error": False,
            "box": found and to_pixels(found, case["size"])}


def summarize(rows):
    present = [r for r in rows if r["expected"] is not None]
    absent = [r for r in rows if r["expected"] is None]
    statuses = [r["status"] for r in rows]
    scales = [r["iou_by_hypothesis"] for r in present if r.get("iou_by_hypothesis")]
    return {
        "hits": f"{statuses.count('hit')}/{len(present)}",
        "mean_iou": round(statistics.mean(r["iou"] for r in present), 3) if present else None,
        "not_found": statuses.count("not_found"),
        "format_errors": statuses.count("format_error"),
        "absent_ok": f"{statuses.count('absent_ok')}/{len(absent)}",
        "mean_seconds": round(statistics.mean(r["seconds"] for r in rows), 2),
        "hits_by_hypothesis": {name: sum(s[name] >= IOU_HIT for s in scales) for name in scales[0]}
        if scales else None,
    }


def markdown(report):
    lines = [f"# Pomiar lokalizatora (#108): {report['locator']}", "",
             f"Wygenerowano: {report['generated_at']}. Jedna próba, temperatura 0, "
             f"trafienie = IoU >= {IOU_HIT}.", "",
             "| Model | Trafienia | Średnie IoU | Nie znaleziono | Błąd formatu | Brak obiektu OK | Czas [s] | Trafienia wg układu |",
             "|---|---|---|---|---|---|---|---|"]
    for model, summary in report["summary"].items():
        lines.append(f"| {model} | {summary['hits']} | {summary['mean_iou']} | {summary['not_found']} "
                     f"| {summary['format_errors']} | {summary['absent_ok']} | {summary['mean_seconds']} "
                     f"| {summary['hits_by_hypothesis'] or '-'} |")
    lines += ["", "| Model | Test | Opis | Status | IoU | Odpowiedź |", "|---|---|---|---|---|---|"]
    for r in report["results"]:
        answer = " ".join(str(r["raw"]).split())[:80].replace("|", "\\|")
        lines.append(f"| {r['model']} | {r['id']} | {r['object']} | {r['status']} | {r['iou']} | `{answer}` |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True, help="Katalog ze zdjęciami (poza repo).")
    parser.add_argument("--locator", choices=("model", "detector"), required=True)
    parser.add_argument("--model", action="append", required=True,
                        help="Model wizyjny (locator=model) albo model czatu do tłumaczenia opisu (detector).")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--report", type=Path, help="Ścieżka raportu bez rozszerzenia (domyślnie reports/locate_108_<locator>).")
    args = parser.parse_args()
    cases = load_cases(args.cases, args.images)
    detector = None
    if args.locator == "detector":
        from handlers.DetectorHandle import ObjectDetector
        detector = ObjectDetector()
        detector.load()

    report = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "locator": args.locator, "results": [], "summary": {}}
    for model in args.model:
        chat = Chat(args.endpoint, model, args.timeout)
        rows = []
        for case, data in cases:
            started = time.perf_counter()
            row = run_detector(case, data, chat, detector) if detector else run_model(case, data, chat)
            row.update(model=model, id=case["id"], object=case["object"], expected=case["box"],
                       seconds=round(time.perf_counter() - started, 2), status=status(case, row["box"], row["format_error"]))
            row["iou"] = round(iou(row["box"], case["box"]), 3) if row["box"] and case["box"] else (
                0.0 if case["box"] else None)
            rows.append(row)
            print(model, case["id"], row["status"], row["iou"], row["seconds"], flush=True)
        report["results"] += rows
        report["summary"][model] = summarize(rows)

    target = args.report or ROOT / "reports" / f"locate_108_{args.locator}"
    target.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    target.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(f"Raport: {target.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
