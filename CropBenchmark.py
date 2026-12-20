"""Testy wycinania obiektów na podstawie opisu (#85).

Każde zdjęcie przechodzi przez tego samego agenta co w aplikacji (create_agent, pełny
zestaw narzędzi, domyślny prompt). Użytkownik podaje tylko opis obiektu; ramkę
wybiera model (od #98 w osobnym zapytaniu, crop_image(object=...)). Wynik crop_image porównujemy z ręczną ramką wzorcową (IoU).

Jedyna różnica względem GUI: crop_image i resize_image mają zgodę z góry. Pozostałe
narzędzia wymagające zgody są odrzucane, bo nikt nie może jej udzielić.

Przykład:
    python CropBenchmark.py --draw-boxes --images ../test_zdjecia --output-dir ../test_zdjecia/wyniki
    python CropBenchmark.py --model qwen3.5:9b --images ../test_zdjecia --output-dir ../test_zdjecia/wyniki
"""
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import statistics
import tempfile
import time
import uuid

from PIL import Image, ImageDraw

from core.Attachments import AttachmentStore, prepare_image

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "benchmarks" / "crop_cases.json"
CROP_ARGS = ("left", "top", "right", "bottom")
IOU_HIT = 0.5        # standardowy próg "trafienia" w detekcji obiektów
COVERAGE_FULL = 0.9  # tyle ramki wzorcowej musi być w wycinku, by uznać obiekt za cały


# ------------------------------------------------------------------ geometria
def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    common = intersection(a, b)
    union = area(a) + area(b) - common
    return common / union if union else 0.0


def coverage(predicted, expected):
    """Jaka część ramki wzorcowej znalazła się w wycinku."""
    return intersection(predicted, expected) / area(expected) if area(expected) else 0.0


def coordinate_hypotheses(box, size, sent_size):
    """Ta sama czwórka liczb odczytana w trzech układach współrzędnych (diagnostyka).

    Nie zmienia oceny - pokazuje tylko, czy model trafił w obiekt w innej skali.
    """
    scales = {
        "pixels": (1.0, 1.0),
        "sent_image": (size[0] / sent_size[0], size[1] / sent_size[1]),
        "normalized_1000": (size[0] / 1000, size[1] / 1000),
    }
    return {name: [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
            for name, (sx, sy) in scales.items()}


# --------------------------------------------------------- odczyt przebiegu
def tool_calls(context):
    """Paruje wywołania narzędzi z wynikami zapisanymi w kontekście agenta."""
    results = {m.get("tool_call_id"): m.get("content") for m in context if m.get("role") == "tool"}
    calls = []
    for message in context:
        for call in message.get("tool_calls") or ():
            function = call["function"]
            arguments = function["arguments"]
            try:
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            except ValueError:
                pass
            try:
                payload = json.loads(results.get(call["id"]) or "")
            except (TypeError, ValueError):
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
            # Narzędzia obrazowe zwracają własne success/error wewnątrz koperty ToolHandle.
            success = bool(payload.get("success")) and result.get("success", True) is True
            calls.append({"name": function["name"], "arguments": arguments, "success": success,
                          "error": payload.get("error") or result.get("error"),
                          "created_id": result.get("id") if success else None,
                          "source_id": result.get("source_attachment_id") if success else None,
                          "box_px": result.get("box_px") if success else None})
    return calls


def crop_numbers(call):
    """Współrzędne z wywołania crop_image jako liczby albo None."""
    arguments = call["arguments"]
    if call["name"] != "crop_image" or not isinstance(arguments, dict):
        return None
    try:
        return [float(arguments[name]) for name in CROP_ARGS]
    except (KeyError, TypeError, ValueError):
        return None


def final_crop(calls, source_id, size):
    """(id, ramka w pikselach oryginału) ostatniego udanego cropa albo (None, None).

    Obsługuje łańcuchy (crop z cropa, resize przed cropem): dla każdego załącznika
    pamiętamy, jaki prostokąt oryginału przedstawia i jakie ma wymiary.
    """
    known = {source_id: ((0.0, 0.0, float(size[0]), float(size[1])), size)}
    found = (None, None)
    for call in calls:
        arguments = call["arguments"]
        if not call["success"] or not isinstance(arguments, dict):
            continue
        # Narzędzie mogło samo wybrać zdjęcie, gdy model zgubił ID (#98).
        parent = known.get(call.get("source_id") or str(arguments.get("attachment_id", "")).strip())
        if parent is None:
            continue
        region, (width, height) = parent
        if call["name"] == "resize_image":
            known[call["created_id"]] = (region, (int(float(arguments["width"])), int(float(arguments["height"]))))
        elif call["name"] == "crop_image":
            # Od #98 ramkę może ustalić narzędzie (object=...); wtedy zgłasza ją w box_px.
            x0, y0, x1, y1 = call.get("box_px") or crop_numbers(call)
            sx, sy = (region[2] - region[0]) / width, (region[3] - region[1]) / height
            box = (region[0] + x0 * sx, region[1] + y0 * sy, region[0] + x1 * sx, region[1] + y1 * sy)
            known[call["created_id"]] = (box, (int(x1 - x0), int(y1 - y0)))
            found = (call["created_id"], list(box))
    return found


def evaluate(case, calls, source_id, sent_size):
    """Wynik liczbowy jednego przebiegu. status: hit / partial / miss / no_crop / absent_no_crop / false_crop."""
    crops = [call for call in calls if call["name"] == "crop_image"]
    created_id, box = final_crop(calls, source_id, case["size"])
    result = {"crop_attempts": len(crops), "failed_crop_attempts": sum(not c["success"] for c in crops),
              "created_id": created_id, "predicted_box": box, "iou": None, "coverage": None,
              "first_attempt_iou_by_scale": None}
    if case["box"] is None:
        # Nieudana próba z własnymi współrzędnymi też znaczy, że model "zobaczył" nieistniejący
        # obiekt. Nieudane object=... to przeciwnie: narzędzie poprawnie zgłosiło jego brak (#98).
        false = any(call["success"] or crop_numbers(call) for call in crops)
        result["status"] = "false_crop" if false else "absent_no_crop"
        return result
    first = next((c for c in crops if crop_numbers(c)
                  and str(c["arguments"].get("attachment_id", "")).strip() == source_id), None)
    if first:
        result["first_attempt_iou_by_scale"] = {
            name: round(iou(candidate, case["box"]), 3)
            for name, candidate in coordinate_hypotheses(crop_numbers(first), case["size"], sent_size).items()}
    if box is None:
        result["status"] = "no_crop"
        return result
    result["iou"] = round(iou(box, case["box"]), 3)
    result["coverage"] = round(coverage(box, case["box"]), 3)
    if result["iou"] >= IOU_HIT:
        result["status"] = "hit" if result["coverage"] >= COVERAGE_FULL else "partial"
    else:
        result["status"] = "miss"
    return result


# ------------------------------------------------------------ uruchomienie
def build_agent(model, endpoint, workspace, timeout, provider_factory=None, locator="model"):
    from core.AgentAdapter import create_agent
    from core.ChatStore import SettingsStore
    from handlers.OllamaHandle import OllamaHandler
    from tools.ToolBuilder import build_tools

    # Domyślne ustawienia aplikacji, niezależne od data/settings.json danej osoby.
    settings = dict(SettingsStore(Path(workspace) / "settings.json").get())
    # #108: domyślnie 'model', żeby wyniki dało się porównać z #85 i #98 (aplikacja ma 'auto').
    settings.update(ollama_endpoint=endpoint, ollama_model=model, response_timeout=timeout, crop_locator=locator)
    tools = build_tools(workspace_dir=workspace,
                        policy_overrides={"crop_image": "allow", "resize_image": "allow"})
    if provider_factory is not None:
        provider = provider_factory(tools)
    else:
        provider = OllamaHandler(endpoint, tool_handle=tools, request_timeout=timeout)
    return create_agent(settings, tool_handle=tools, provider=provider)


def run_case(case, data, agent_factory, artifacts=None, label=""):
    """Jeden przebieg: świeży agent, świeży czat, jedno zdjęcie, jedno polecenie."""
    _, _, sent_width, sent_height = prepare_image(data)
    result = {"id": case["id"], "image": case["image"], "prompt": case["prompt"], "expected_box": case["box"],
              "sent_size": [sent_width, sent_height], "response": "", "events": [], "calls": []}
    with tempfile.TemporaryDirectory(prefix="nlp-crop-", ignore_cleanup_errors=True) as tmp:
        store = AttachmentStore(Path(tmp) / "attachments")
        workspace = Path(tmp) / "workspace"
        workspace.mkdir()
        chat_id = uuid.uuid4().hex
        # Nazwa pliku trafia do promptu; "06_pies.jpg" podpowiadałaby odpowiedź.
        source = store.save(data, name="zdjecie.jpg", chat_id=chat_id)
        agent = agent_factory(workspace)
        started = time.perf_counter()
        try:
            agent.bind_attachments(store, chat_id)
            errors = []
            for event in agent.stream(case["prompt"], [source]):
                if event["type"] == "token":
                    result["response"] += event["text"]
                elif event["type"] == "answer_reset":
                    result["response"] = ""
                elif event["type"] in ("error", "warning"):
                    result["events"].append({"type": event["type"], "message": event.get("message")})
                    if event["type"] == "error":
                        errors.append(event.get("message"))
            result["total_seconds"] = round(time.perf_counter() - started, 2)
            result["calls"] = tool_calls(agent.flow.context)
            result.update(evaluate(case, result["calls"], source.id, (sent_width, sent_height)))
            # Błąd modelu/połączenia to nie to samo co "model nie wyciął obiektu".
            if errors and result["created_id"] is None:
                result.update(status="error", error="; ".join(map(str, errors)))
            if artifacts is not None:
                save_artifacts(case, data, store, chat_id, result, artifacts, label)
        except Exception as error:  # jeden zły przebieg nie przerywa serii
            result.update(status="error", error=f"{type(error).__name__}: {error}",
                          total_seconds=round(time.perf_counter() - started, 2))
        finally:
            agent.handler.close()
    return result


def draw_boxes(data, boxes):
    """Podgląd z ramkami: [(ramka, kolor)], zmniejszony do 1280 px."""
    with Image.open(io.BytesIO(data)) as image:
        preview = image.convert("RGB")
    scale = min(1.0, 1280 / max(preview.size))
    preview = preview.resize((max(1, round(preview.width * scale)), max(1, round(preview.height * scale))))
    draw = ImageDraw.Draw(preview)
    for box, color in boxes:
        if box:
            draw.rectangle([value * scale for value in box], outline=color, width=3)
    return preview


def save_artifacts(case, data, store, chat_id, result, directory, label):
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{case['id']}{label}"
    draw_boxes(data, [(case["box"], "lime"), (result["predicted_box"], "red")]).save(
        directory / f"{name}_ramki.jpg", quality=88)
    if result["created_id"]:
        crop = store.read_bytes(chat_id, result["created_id"])
        (directory / f"{name}_wycinek.jpg").write_bytes(crop)


# ------------------------------------------------------------------- raport
def summarize(results):
    present = [r for r in results if r["expected_box"] is not None and r["status"] != "error"]
    absent = [r for r in results if r["expected_box"] is None and r["status"] != "error"]
    scales = [r["first_attempt_iou_by_scale"] for r in present if r["first_attempt_iou_by_scale"]]
    statuses = [r["status"] for r in results]
    times = [r["total_seconds"] for r in results if r["status"] != "error"]
    return {
        "runs": len(results),
        "statuses": {status: statuses.count(status) for status in sorted(set(statuses))},
        "hit_rate": round(sum(r["status"] in ("hit", "partial") for r in present) / len(present), 3) if present else None,
        "whole_object_rate": round(sum(r["status"] == "hit" for r in present) / len(present), 3) if present else None,
        # Brak wycinka liczymy jako IoU 0, inaczej odmowy zawyżałyby średnią.
        "mean_iou": round(statistics.mean(r["iou"] or 0.0 for r in present), 3) if present else None,
        "absent_no_crop": f"{sum(r['status'] == 'absent_no_crop' for r in absent)}/{len(absent)}",
        "mean_first_attempt_iou_by_scale": {
            name: round(statistics.mean(s[name] for s in scales), 3) for name in scales[0]} if scales else None,
        "mean_seconds": round(statistics.mean(times), 1) if times else None,
    }


def markdown(report):
    summary = report["summary"]
    lines = [f"# Wycinanie obiektów na podstawie opisu (#85): {report['model']}", "",
             f"Wygenerowano: {report['generated_at']}, powtórzeń: {report['repeats']}, "
             f"rozmiar zdjęć: {report.get('square') or 'oryginalny'}", "",
             f"- Trafienia (IoU >= {IOU_HIT}): {summary['hit_rate']}",
             f"- Trafienia z całym obiektem (pokrycie >= {COVERAGE_FULL}): {summary['whole_object_rate']}",
             f"- Średnie IoU (brak wycinka = 0): {summary['mean_iou']}",
             f"- Obiektu nie ma na zdjęciu, model nic nie wyciął: {summary['absent_no_crop']} "
             "(czy powiedział, że obiektu nie ma, trzeba ocenić z odpowiedzi w JSON)",
             f"- Średni czas: {summary['mean_seconds']} s",
             f"- Statusy: {summary['statuses']}",
             f"- Średnie IoU pierwszej próby wg układu współrzędnych: {summary['mean_first_attempt_iou_by_scale']}", "",
             "| Test | Próba | Polecenie | Status | IoU | Pokrycie | Próby cropa (nieudane) | Czas [s] |",
             "|---|---|---|---|---|---|---|---|"]
    for r in report["results"]:
        lines.append(f"| {r['id']} | {r['repeat']} | {r['prompt']} | {r['status']} | {r.get('iou')} | {r.get('coverage')} "
                     f"| {r.get('crop_attempts')} ({r.get('failed_crop_attempts')}) | {r['total_seconds']} |")
    return "\n".join(lines) + "\n"


def load_cases(path, images, ids=None):
    cases = json.loads(Path(path).read_text(encoding="utf-8"))["test_cases"]
    unknown = set(ids or ()) - {case["id"] for case in cases}
    if unknown:
        raise ValueError(f"Nieznane identyfikatory: {sorted(unknown)}")
    selected = []
    for case in cases:
        if ids and case["id"] not in ids:
            continue
        data = (Path(images) / case["image"]).read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            if list(image.size) != case["size"]:
                raise ValueError(f"{case['image']}: rozmiar {image.size} inny niż w crop_cases.json; "
                                 "ramka wzorcowa byłaby nieważna.")
        selected.append((case, data))
    return selected


def to_square(case, data, side):
    """Kopia przypadku na kwadracie side x side: zdjęcie przeskalowane i wyśrodkowane na szarym tle.

    Przy side=1000 piksele i skala 0-1000 to te same liczby, więc widać, ile błędów
    bierze się z mylenia układów współrzędnych. Ramka wzorcowa jest przeliczana tak samo.
    """
    with Image.open(io.BytesIO(data)) as image:
        source = image.convert("RGB")
    scale = side / max(source.size)
    resized = source.resize((max(1, round(source.width * scale)), max(1, round(source.height * scale))),
                            Image.Resampling.LANCZOS)
    dx, dy = (side - resized.width) // 2, (side - resized.height) // 2
    canvas = Image.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(resized, (dx, dy))
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=95)
    box = case["box"] and [round(value * scale) + offset for value, offset in zip(case["box"], (dx, dy, dx, dy))]
    return {**case, "size": [side, side], "box": box}, buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--images", type=Path, required=True, help="Katalog ze zdjęciami (poza repo).")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--output-dir", type=Path, help="Gdzie zapisać wycinki i podglądy (najlepiej poza repo).")
    parser.add_argument("--square", type=int, metavar="PX",
                        help="Wariant: zdjęcia dopełnione do kwadratu PX x PX (osobny raport).")
    parser.add_argument("--locator", choices=("model", "detector", "auto"), default="model",
                        help="Kto szuka ramki przy crop_image(object=...) (#108).")
    parser.add_argument("--draw-boxes", action="store_true", help="Tylko narysuj ramki wzorcowe, bez modelu.")
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0 or (args.square is not None and args.square < 1):
        parser.error("--repeats, --timeout i --square muszą być dodatnie")
    try:
        cases = load_cases(args.cases, args.images, args.ids)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    variant = ""
    if args.square:
        cases = [to_square(case, data, args.square) for case, data in cases]
        variant = f"_{args.square}x{args.square}"

    if args.draw_boxes:
        if args.output_dir is None:
            parser.error("--draw-boxes wymaga --output-dir")
        directory = args.output_dir / f"ramki_wzorcowe{variant}"
        directory.mkdir(parents=True, exist_ok=True)
        for case, data in cases:
            if case["box"]:
                draw_boxes(data, [(case["box"], "lime")]).save(directory / f"{case['id']}.jpg", quality=90)
        print(f"Ramki wzorcowe: {directory.resolve()}")
        return 0
    if not args.model:
        parser.error("--model jest wymagany")

    from core import Logger
    Logger.VERBOSE = 0
    slug = re.sub(r"[^\w.-]+", "-", args.model) + variant + ("" if args.locator == "model" else f"_{args.locator}")
    artifacts = args.output_dir / slug if args.output_dir else None
    args.report_dir.mkdir(parents=True, exist_ok=True)
    target = args.report_dir / f"crop_{slug}"
    report = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": args.model,
              "locator": args.locator, "repeats": args.repeats, "square": args.square, "thresholds": {"iou_hit": IOU_HIT, "coverage_full": COVERAGE_FULL},
              "results": []}

    def factory(workspace):
        return build_agent(args.model, args.endpoint, workspace, args.timeout, locator=args.locator)

    for case, data in cases:
        for repeat in range(1, args.repeats + 1):
            result = run_case(case, data, factory, artifacts, label=f"_{repeat}")
            report["results"].append({"repeat": repeat, **result})
            report["summary"] = summarize(report["results"])
            # Zapis po każdym przebiegu: przerwana seria nie traci wyników.
            Path(f"{target}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            Path(f"{target}.md").write_text(markdown(report), encoding="utf-8")
            print(f"{case['id']} #{repeat}: {result['status']} iou={result.get('iou')} {result.get('error', '')}", flush=True)
    print(f"Raport: {target}.md")
    return 2 if any(r["status"] == "error" for r in report["results"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
