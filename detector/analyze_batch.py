import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from detector.analyze_email import (
    DOCUMENT_MODEL,
    SENTENCE_MODEL,
    LinearTextDetector,
    analyze_email,
    explain_final_decision,
)
from detector.image_detector import ImageDetector
from detector.email_decision import DECISION_MODES, DEFAULT_DECISION_MODE, select_email_decision


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def main() -> None:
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


if __name__ == "__main__":
    main()
