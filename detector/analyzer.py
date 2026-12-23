from detector.text import DOCUMENT_MODEL, SENTENCE_MODEL, LinearTextDetector, combine_scores, get_text_fusion_detector
from functools import lru_cache
import json
import argparse
from pathlib import Path
from dataclasses import asdict
from detector.parser import collect_eml_evidence, parse_eml, compare_mime_parts, segment_email
from detector.image import ImageDetector
from collections import Counter
from time import perf_counter


FUSION_REPORT = (
    Path(__file__).resolve().parent.parent
    / "artifacts"
    / "fusion_threshold_metrics.json"
)

@lru_cache(maxsize=1)
def load_combined_threshold() -> float:
    report = json.loads(FUSION_REPORT.read_text(encoding="utf-8"))
    return float(report["methods"]["text_and_image"]["threshold"])

IMAGE_WEIGHT = 0.20

def combine_email_signals(text_score: float | None, images: list[dict]) -> dict:
    scored = [
        (index, image)
        for index, image in enumerate(images, start=1)
        if image.get("score") is not None
    ]

    if not scored:
        return {
            "score": text_score,
            "method": "text_only" if text_score is not None else "unscored",
            "image": None,
        }

    index, image = max(scored, key=lambda pair: pair[1]["score"])
    image_score = float(image["score"])
    image_signal = {
        "index": index,
        "filename": image.get("filename"),
        "score": image_score,
    }

    if text_score is None:
        return {
            "score": image_score,
            "method": "image_only",
            "image": image_signal,
        }

    combined = (1 - IMAGE_WEIGHT) * text_score + IMAGE_WEIGHT * image_score
    threshold = load_combined_threshold()
    verdict = "AI-Generated" if combined >= threshold else "Human-Written"

    return {
        "score": combined,
        "method": "text_and_max_image",
        "threshold": threshold,
        "verdict": verdict,
        "text_weight": 1 - IMAGE_WEIGHT,
        "image_weight": IMAGE_WEIGHT,
        "image": image_signal,
        "change_from_text_score": combined - text_score,
    }


DECISION_MODES = ("weighted", "separate")

DEFAULT_DECISION_MODE = "weighted"

def select_email_decision(
    result: dict, mode: str = DEFAULT_DECISION_MODE
) -> dict:
    if mode not in DECISION_MODES:
        raise ValueError(f"Неизвестный режим анализа: {mode}")

    separate = result.get("separate_assessment") or {}
    combined = result.get("combined_assessment") or {}

    if mode == "separate" and separate.get("applicable"):
        return {
            "requested_mode": mode,
            "method": "separate_thresholds",
            "verdict": separate["verdict"],
            "score": None,
            "threshold": None,
            "text": separate["text"],
            "image": separate["image"],
        }

    if mode == "weighted" and combined.get("method") == "text_and_max_image":
        return {
            "requested_mode": mode,
            "method": "text_and_max_image",
            "verdict": combined["verdict"],
            "score": combined["score"],
            "threshold": combined["threshold"],
        }

    if result["document_score"] is None:
        return {
            "requested_mode": mode,
            "method": "unscored",
            "verdict": None,
            "score": None,
            "threshold": None,
        }

    return {
        "requested_mode": mode,
        "method": "text_only",
        "verdict": result["verdict"],
        "score": result["document_score"],
        "threshold": result["document_threshold"],
    }


TEXT_THRESHOLD = 0.728365040461904

IMAGE_THRESHOLD = 0.7636280553132905

def compare_separate_signals(
    text_score: float | None,
    images: list[dict],
    current_verdict: str | None,
) -> dict:
    scored_images = [
        (index, float(image["score"]))
        for index, image in enumerate(images, start=1)
        if image.get("score") is not None
    ]

    if text_score is None or not scored_images:
        return {
            "applicable": False,
            "verdict": current_verdict,
            "changed": False,
        }

    image_index, image_score = max(scored_images, key=lambda item: item[1])
    text_triggered = text_score >= TEXT_THRESHOLD
    image_triggered = image_score >= IMAGE_THRESHOLD
    verdict = "AI-Generated" if text_triggered or image_triggered else "Human-Written"

    return {
        "applicable": True,
        "method": "separate_thresholds",
        "verdict": verdict,
        "previous_verdict": current_verdict,
        "changed": verdict != current_verdict,
        "text": {
            "score": text_score,
            "threshold": TEXT_THRESHOLD,
            "triggered": text_triggered,
        },
        "image": {
            "index": image_index,
            "score": image_score,
            "threshold": IMAGE_THRESHOLD,
            "triggered": image_triggered,
        },
    }


ROOT = Path(__file__).resolve().parent.parent

ZONE_NAMES = {
    "subject": "тема",
    "greeting": "приветствие",
    "body": "основной текст",
    "signature": "подпись",
    "quote": "цитата",
}


def analyze_email(
    path: Path,
    document_model: LinearTextDetector,
    sentence_model: LinearTextDetector,
    image_detector: ImageDetector,
) -> dict:
    email = parse_eml(path)
    segments = segment_email(email.subject, email.body_text)

    images = [image_detector.analyze(image) for image in email.images]
    document_method = "text_baseline"
    if email.body_text and not any(image["score"] is not None for image in images):
        document_model = get_text_fusion_detector(document_model, sentence_model)
        document_method = "text_fusion"

    document_score = None
    verdict = None
    if email.body_text:
        document_score = document_model.score([email.body_text])[0]
        verdict = (
            "AI-Generated"
            if document_score >= document_model.threshold
            else "Human-Written"
        )

    sentence_scores = sentence_model.score(
        [sentence.text for sentence in segments.sentences]
    )
    sentences = [
        {
            **asdict(sentence),
            "score": score,
            "flagged": score >= sentence_model.threshold,
        }
        for sentence, score in zip(
            segments.sentences, sentence_scores, strict=True
        )
    ]

    body_sentence_scores = [
        sentence["score"]
        for sentence in sentences
        if sentence["source"] == "body_text"
    ]
    mixed_score = None
    if document_score is not None and body_sentence_scores:
        mixed_score = combine_scores(document_score, body_sentence_scores)

    zones = []
    for zone in segments.zones:
        members = [
            sentence
            for sentence in sentences
            if sentence["source"] == zone.source
            and zone.start <= sentence["start"]
            and sentence["end"] <= zone.end
        ]
        total_chars = sum(item["end"] - item["start"] for item in members)
        weighted_score = sum(
            item["score"] * (item["end"] - item["start"]) for item in members
        )
        zones.append(
            {
                **asdict(zone),
                "score": weighted_score / total_chars if total_chars else None,
                "flagged_sentences": sum(item["flagged"] for item in members),
            }
        )

    flagged_spans = [sentence for sentence in sentences if sentence["flagged"]]
    combined = combine_email_signals(document_score, images)
    current_verdict = combined.get("verdict") or verdict
    separate_assessment = compare_separate_signals(
        document_score, images, current_verdict
    )

    if document_score is None:
        explanation = "В письме нет основного текста для документной оценки."
    else:
        explanation = (
            f"Индекс по тексту {document_score:.3f}, "
            f"порог {document_model.threshold:.3f}, вердикт {verdict}."
        )

    flagged_zones = dict.fromkeys(
        zone["kind"] for zone in zones if zone["flagged_sentences"]
    )
    if flagged_zones:
        names = ", ".join(ZONE_NAMES.get(kind, kind) for kind in flagged_zones)
        explanation += (
            f" Выделено предложений: {len(flagged_spans)}. Зоны: {names}."
        )

    if images:
        scored_images = sum(image["score"] is not None for image in images)
        flagged_images = sum(image["flagged"] is True for image in images)
        explanation += (
            f" Оценено изображений: {scored_images} из {len(images)}."
            f" Достигли порога детектора: {flagged_images}."
        )

    return {
        "filename": path.name,
        "subject": email.subject,
        "sender": email.sender,
        "body_text": email.body_text,
        "technical_evidence": collect_eml_evidence(email),
        "method": document_method,
        "document_score": document_score,
        "mime_comparison": compare_mime_parts(
            email, document_model, document_score
        ),
        "combined_assessment": combined,
        "separate_assessment": separate_assessment,
        "mixed_text_score": mixed_score,
        "verdict": verdict,
        "document_threshold": document_model.threshold,
        "sentence_threshold": sentence_model.threshold,
        "zones": zones,
        "sentences": sentences,
        "flagged_spans": flagged_spans,
        "images": images,
        "explanation": explanation,
    }

def explain_final_decision(result: dict, decision: dict) -> str:
    method = decision["method"]

    if method == "text_and_max_image":
        combined = result["combined_assessment"]
        image = combined["image"]
        explanation = (
            f"В общем индексе учтены текст ({result['document_score']:.3f}, "
            f"вес {combined['text_weight']:.0%}) и изображение №{image['index']} "
            f"({image['score']:.3f}, вес {combined['image_weight']:.0%})."
        )
    elif method == "separate_thresholds":
        text = decision["text"]
        image = decision["image"]
        explanation = (
            f"Текст: {text['score']:.3f} при пороге {text['threshold']:.3f}. "
            f"Изображение №{image['index']}: {image['score']:.3f} "
            f"при пороге {image['threshold']:.3f}. "
            "Вердикт ИИ ставится, когда хотя бы одна оценка достигает своего порога."
        )
    elif method == "text_only":
        explanation = "Итоговый индекс рассчитан по тексту письма."
    elif result["combined_assessment"]["method"] == "image_only":
        explanation = (
            "Изображение оценено отдельно. Для текущего правила "
            "итогового вердикта нужен текст письма."
        )
    else:
        explanation = "В письме нет текста для документной оценки."

    zones = list(dict.fromkeys(
        ZONE_NAMES.get(zone["kind"], zone["kind"])
        for zone in result["zones"]
        if zone["flagged_sentences"]
    ))
    if zones:
        explanation += " Зоны с выделенными предложениями — " + ", ".join(zones) + "."

    if result["technical_evidence"]["review_recommended"]:
        explanation += " Требуется проверка — найден структурированный промпт."
    if result["mime_comparison"]["verdict_disagreement"]:
        explanation += " Требуется проверка — текстовая и HTML-части дали разные решения."

    return explanation

def analyze_file() -> None:
    parser = argparse.ArgumentParser(description="Анализ одного письма EML")
    parser.add_argument("eml", type=Path)
    parser.add_argument("--output", type=Path, help="Сохранить полный результат в JSON.")
    parser.add_argument(
        "--decision-mode",
        choices=DECISION_MODES,
        default=DEFAULT_DECISION_MODE,
    )
    args = parser.parse_args()

    for path in (args.eml, DOCUMENT_MODEL, SENTENCE_MODEL):
        if not path.is_file():
            parser.error(f"Файл не найден: {path}")

    if args.output is not None and args.output.resolve() == args.eml.resolve():
        parser.error("Укажи для отчёта отдельный файл, чтобы сохранить исходное письмо.")

    result = analyze_email(
        args.eml,
        LinearTextDetector(DOCUMENT_MODEL),
        LinearTextDetector(SENTENCE_MODEL),
        ImageDetector(),
    )
    decision = select_email_decision(result, args.decision_mode)
    explanation = explain_final_decision(result, decision)
    result["final_decision"] = {**decision, "explanation": explanation}

    if decision["score"] is not None:
        print(
            f"Итоговый индекс — {decision['score']:.3f}. "
            f"Порог — {decision['threshold']:.3f}."
        )
    elif decision["method"] == "separate_thresholds":
        print("Экспериментальный режим использует отдельные оценки текста и изображения.")
    else:
        print("Итоговый индекс недоступен.")

    verdict = decision["verdict"] or "Оценка недоступна"
    print(f"Итоговый вердикт — {verdict}.")
    print(explanation)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"JSON сохранён в {args.output}")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)

def analyze_directory() -> None:
    parser = argparse.ArgumentParser(description="Пакетный анализ каталога EML")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "batch")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Сохранить только общую сводку.",
    )
    parser.add_argument(
        "--decision-mode",
        choices=DECISION_MODES,
        default=DEFAULT_DECISION_MODE,
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Каталог не найден: {args.input_dir}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным числом")
    if args.output_dir.exists():
        parser.error(f"Каталог результатов уже существует: {args.output_dir}")

    paths = sorted(
        path for path in args.input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".eml"
    )
    if not paths:
        parser.error("В указанном каталоге нет файлов EML")

    found = len(paths)
    if args.limit is not None:
        paths = paths[:args.limit]

    start = perf_counter()
    document_model = LinearTextDetector(DOCUMENT_MODEL)
    sentence_model = LinearTextDetector(SENTENCE_MODEL)
    image_detector = ImageDetector()

    verdicts = Counter()
    text_verdicts = Counter()
    methods = Counter()
    review_required = 0
    mime_disagreements = 0
    separate_signal_checked = 0
    separate_signal_changed = 0
    transitions = Counter()
    errors = []

    human_with_flagged = 0
    human_with_all_flagged = 0
    image_count = 0
    images_scored = 0
    images_flagged = 0

    print(f"К обработке: {len(paths)} из {found} писем", flush=True)

    for number, path in enumerate(paths, start=1):
        relative_path = path.relative_to(args.input_dir)
        result_path = (
            args.output_dir / "letters" / relative_path.parent
            / f"{relative_path.name}.json"
        )

        try:
            result = analyze_email(
                path, document_model, sentence_model, image_detector
            )
            result["input_path"] = relative_path.as_posix()
            decision = select_email_decision(result, args.decision_mode)
            result["final_decision"] = {
                **decision,
                "explanation": explain_final_decision(result, decision),
            }

            if not args.summary_only:
                write_json(result_path, result)
        except Exception as error:
            errors.append({
                "input_path": relative_path.as_posix(),
                "error": type(error).__name__,
            })
        else:
            text_verdict = result["verdict"] or "unscored"
            final_verdict = decision["verdict"] or "unscored"
            separate = result["separate_assessment"]
            if separate["applicable"]:
                separate_signal_checked += 1
                separate_signal_changed += int(separate["changed"])

            text_verdicts[text_verdict] += 1
            verdicts[final_verdict] += 1
            methods[decision["method"]] += 1
            review_required += int(
                result["technical_evidence"]["review_recommended"]
            )
            mime_disagreements += int(
                result["mime_comparison"]["verdict_disagreement"]
            )
            if text_verdict != final_verdict:
                transitions[f"{text_verdict} -> {final_verdict}"] += 1

            images = result["images"]
            image_count += len(images)
            images_scored += sum(image["score"] is not None for image in images)
            images_flagged += sum(image["flagged"] is True for image in images)

            flagged_count = len(result["flagged_spans"])
            if text_verdict == "Human-Written" and flagged_count:
                human_with_flagged += 1
                if flagged_count == len(result["sentences"]):
                    human_with_all_flagged += 1

        if number % 100 == 0 or number == len(paths):
            print(f"Проверено {number}/{len(paths)}, ошибок {len(errors)}", flush=True)

    summary = {
        "found": found,
        "attempted": len(paths),
        "processed": sum(verdicts.values()),
        "failed": len(errors),
        "summary_only": args.summary_only,
        "decision_mode": args.decision_mode,
        "verdicts": dict(verdicts),
        "text_verdicts": dict(text_verdicts),
        "decision_methods": dict(methods),
        "verdicts_changed_by_combined_decision": sum(transitions.values()),
        "verdict_transitions": dict(transitions),
        "images": image_count,
        "images_scored": images_scored,
        "images_flagged": images_flagged,
        "human_with_flagged_sentences": human_with_flagged,
        "human_with_all_sentences_flagged": human_with_all_flagged,
        "elapsed_seconds": round(perf_counter() - start, 2),
        "errors": errors,
        "review_required": review_required,
        "mime_disagreements": mime_disagreements,
        "separate_signal_checked": separate_signal_checked,
        "separate_signal_changed": separate_signal_changed,
    }

    summary_path = args.output_dir / "summary.json"
    write_json(summary_path, summary)
    print(
        f"Обработано {summary['processed']} из {summary['attempted']}, "
        f"ошибок {summary['failed']}."
    )
    print(
        f"Режим: {args.decision_mode}. "
        f"Текст и картинка: {methods['text_and_max_image']}. "
        f"Раздельные пороги: {methods['separate_thresholds']}. "
        f"Проверено изображений: {images_scored}."
    )
    print(f"Сводка сохранена в {summary_path}")
