from collections import defaultdict
from itertools import islice
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from detector.analyze_email import DOCUMENT_MODEL, LinearTextDetector


ROOT = Path(__file__).resolve().parents[1]
VALIDATION_PATH = ROOT / "data" / "public_text_split" / "validation.jsonl"
REPORT_PATH = ROOT / "artifacts" / "validation_fpr20_by_dataset.json"
BATCH_SIZE = 512

DATASETS = {
    "llmtrace": "LLMTrace",
    "roft": "ROFT",
    "seqxgpt": "SeqXGPT",
}


def collect_scores(model: LinearTextDetector) -> dict:
    by_dataset = defaultdict(lambda: {"human": [], "ai": []})

    with VALIDATION_PATH.open(encoding="utf-8") as source:
        rows = (json.loads(line) for line in source if line.strip())

        while batch := list(islice(rows, BATCH_SIZE)):
            scores = model.score([row["body_text"] for row in batch])
            for row, score in zip(batch, scores, strict=True):
                by_dataset[row["dataset"]][row["label"]].append(score)

    return by_dataset


def threshold_at_fpr20(human_scores: np.ndarray) -> float:
    # При FPR <= 20% можно ошибиться максимум на одном из пяти
    # человеческих примеров. Округляем допустимое число ошибок вниз.
    max_false_positives = len(human_scores) // 5
    descending = np.sort(human_scores)[::-1]
    forbidden_score = descending[max_false_positives]

    # Предсказание AI выставляется при score >= threshold.
    # Берём значение сразу выше первого лишнего срабатывания.
    # Если оценки совпадают, вся группа с этим score исключается сразу.
    return float(np.nextafter(forbidden_score, np.inf))


def metrics_at_threshold(
    human_scores: np.ndarray, ai_scores: np.ndarray, threshold: float
) -> dict:
    false_positives = int(np.count_nonzero(human_scores >= threshold))
    true_positives = int(np.count_nonzero(ai_scores >= threshold))

    return {
        "threshold": threshold,
        "false_positives": false_positives,
        "true_positives": true_positives,
        "fpr": false_positives / len(human_scores),
        "recall": true_positives / len(ai_scores),
    }


def main() -> None:
    if not VALIDATION_PATH.is_file():
        raise SystemExit(f"Не найден файл: {VALIDATION_PATH}")

    model = LinearTextDetector(DOCUMENT_MODEL)
    print("Считаю оценки текущей модели на validation...", flush=True)
    by_dataset = collect_scores(model)

    datasets = {}
    dataset_thresholds = {}
    for key, name in DATASETS.items():
        human = np.asarray(by_dataset[key]["human"], dtype=float)
        ai = np.asarray(by_dataset[key]["ai"], dtype=float)

        if not len(human) or not len(ai):
            raise SystemExit(f"В validation для {name} нужны оба класса.")
        if not np.isfinite(human).all() or not np.isfinite(ai).all():
            raise SystemExit(f"У {name} обнаружены некорректные оценки.")

        datasets[name] = (human, ai)
        dataset_thresholds[name] = threshold_at_fpr20(human)

    # Самый низкий порог, который одновременно выполняет ограничение
    # для каждого из трёх датасетов.
    shared_threshold = max(dataset_thresholds.values())

    report = {
        "split": "validation",
        "fpr_limit": 0.20,
        "saved_threshold": model.threshold,
        "shared_threshold": shared_threshold,
        "by_dataset": {},
    }

    print(f"\nСохранённый порог: {model.threshold:.6f}")
    print(f"Общий порог при FPR <= 20%: {shared_threshold:.6f}\n")

    for name, (human, ai) in datasets.items():
        labels = np.r_[np.zeros(len(human)), np.ones(len(ai))]
        scores = np.r_[human, ai]
        auc = float(roc_auc_score(labels, scores))

        current = metrics_at_threshold(human, ai, model.threshold)
        separate = metrics_at_threshold(human, ai, dataset_thresholds[name])
        shared = metrics_at_threshold(human, ai, shared_threshold)

        report["by_dataset"][name] = {
            "human": len(human),
            "ai": len(ai),
            "roc_auc": auc,
            "saved_threshold_metrics": current,
            "separate_threshold_metrics": separate,
            "shared_threshold_metrics": shared,
        }

        print(f"{name} — human {len(human)}, AI {len(ai)}, ROC-AUC {auc:.4f}")
        print(
            f"  Текущий порог   FPR {current['fpr']:.1%}, "
            f"recall {current['recall']:.1%}"
        )
        print(
            f"  Отдельный порог {separate['threshold']:.6f}, "
            f"FPR {separate['fpr']:.1%}, recall {separate['recall']:.1%}"
        )
        print(
            f"  Общий порог     FPR {shared['fpr']:.1%}, "
            f"recall {shared['recall']:.1%}"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nОтчёт сохранён в {REPORT_PATH}")


if __name__ == "__main__":
    main()