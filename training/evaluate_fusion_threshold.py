from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "fusion_validation"
REPORT_PATH = ROOT / "artifacts" / "fusion_threshold_metrics.json"

GROUP_NAMES = {
    (0, 0): "human_text_real_image",
    (0, 1): "human_text_ai_image",
    (1, 0): "ai_text_real_image",
    (1, 1): "ai_text_ai_image",
}

METHODS = {
    "text_only": "document_score",
    "text_and_image": "combined_score",
}


def read_split(split: str) -> list[dict]:
    path = DATA_DIR / f"{split}.jsonl"
    if not path.is_file():
        raise SystemExit(f"Файл не найден: {path}")

    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue

            row = json.loads(line)
            group = (row["text_label"], row["image_label"])

            if (
                row["split"] != split
                or group not in GROUP_NAMES
                or row["label"] != int(any(group))
            ):
                raise ValueError(f"{path.name}:{line_number}: неверная разметка.")

            for field in METHODS.values():
                score = row[field]
                if not isinstance(score, (int, float)) or not 0 <= score <= 1:
                    raise ValueError(f"{path.name}:{line_number}: неверная оценка {field}.")

            rows.append(row)

    groups = Counter((row["text_label"], row["image_label"]) for row in rows)
    if set(groups) != set(GROUP_NAMES):
        raise SystemExit(f"В {split} нужны все четыре комбинации.")

    return rows


def labels_and_scores(rows: list[dict], field: str):
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    scores = np.asarray([row[field] for row in rows], dtype=float)
    return labels, scores


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    human = labels == 0
    ai = labels == 1
    human_count = int(human.sum())
    ai_count = int(ai.sum())

    # Проверяем все границы, на которых меняются вердикты.
    # Значение сразу выше максимума допускает вариант без срабатываний.
    candidates = np.r_[np.unique(scores), np.nextafter(scores.max(), np.inf)]

    best_threshold = float(candidates[-1])
    best_f1 = -1.0

    # При одинаковом F1 выбираем более строгий порог.
    for candidate in candidates[::-1]:
        flagged = scores >= candidate
        fp = int(np.count_nonzero(flagged & human))
        if fp * 5 > human_count:
            continue

        tp = int(np.count_nonzero(flagged & ai))
        f1 = 2 * tp / (ai_count + tp + fp)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(candidate)

    return best_threshold


def evaluate(rows: list[dict], field: str, threshold: float) -> dict:
    labels, scores = labels_and_scores(rows, field)
    flagged = scores >= threshold

    human = labels == 0
    ai = labels == 1
    fp = int(np.count_nonzero(flagged & human))
    tp = int(np.count_nonzero(flagged & ai))
    tn = int(human.sum()) - fp
    fn = int(ai.sum()) - tp

    counts = {
        group: {"total": 0, "flagged_ai": 0} for group in GROUP_NAMES
    }
    for row, is_flagged in zip(rows, flagged, strict=True):
        group = (row["text_label"], row["image_label"])
        counts[group]["total"] += 1
        counts[group]["flagged_ai"] += int(is_flagged)

    by_combination = {}
    for group, name in GROUP_NAMES.items():
        stats = counts[group]
        rate_name = "fpr" if group == (0, 0) else "recall"
        by_combination[name] = {
            **stats,
            rate_name: stats["flagged_ai"] / stats["total"],
        }

    return {
        "rows": len(rows),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "fpr": fp / (fp + tn),
        "fpr_within_20_percent": fp * 5 <= fp + tn,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "by_combination": by_combination,
    }


def main() -> None:
    validation = read_split("validation")
    test = read_split("test")

    for field in ("text_id", "image_id"):
        validation_ids = {row[field] for row in validation}
        test_ids = {row[field] for row in test}
        if validation_ids & test_ids:
            raise SystemExit(f"Обнаружено пересечение по {field} между сплитами.")

    report = {
        "protocol": "synthetic_text_image_combinations",
        "threshold_selected_on": "validation",
        "fpr_limit": 0.20,
        "methods": {},
    }

    for name, field in METHODS.items():
        labels, scores = labels_and_scores(validation, field)
        threshold = choose_threshold(labels, scores)

        validation_result = evaluate(validation, field, threshold)
        test_result = evaluate(test, field, threshold)
        report["methods"][name] = {
            "threshold": threshold,
            "validation": validation_result,
            "test": test_result,
        }

        image_only_signal = test_result["by_combination"]["human_text_ai_image"]
        fpr_status = (
            "в пределах 20%"
            if test_result["fpr_within_20_percent"]
            else "выше 20%"
        )

        print(f"\n{name} — порог {threshold:.6f}")
        print(
            f"  validation: FPR {validation_result['fpr']:.1%}, "
            f"F1 {validation_result['f1']:.3f}"
        )
        print(
            f"  test: FPR {test_result['fpr']:.1%} ({fpr_status}), "
            f"recall {test_result['recall']:.1%}, "
            f"F1 {test_result['f1']:.3f}, ROC-AUC {test_result['roc_auc']:.3f}"
        )
        print(
            "  Человеческий текст с ИИ-картинкой на test: "
            f"{image_only_signal['flagged_ai']} из {image_only_signal['total']} "
            f"({image_only_signal['recall']:.1%})"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nОтчёт сохранён в {REPORT_PATH}")


if __name__ == "__main__":
    main()
    