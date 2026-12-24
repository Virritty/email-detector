import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from detector.analyze_email import DOCUMENT_MODEL, SENTENCE_MODEL, LinearTextDetector
from training.train_span_model import read_roft, roft_sentences


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "artifacts" / "mixed_scores_validation.json"
WINDOW_SIZE = 3
WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def strongest_window(scores: list[float]) -> float:
    if not scores:
        return 0.0

    width = min(WINDOW_SIZE, len(scores))
    return max(
        sum(scores[start:start + width]) / width
        for start in range(len(scores) - width + 1)
    )


def main() -> None:
    document_model = LinearTextDetector(DOCUMENT_MODEL)
    sentence_model = LinearTextDetector(SENTENCE_MODEL)

    labels = []
    document_scores = []
    window_scores = []

    for row in read_roft("validation"):
        sentences, _, _ = roft_sentences(row)
        labels.append(int(row["label"] == "ai"))
        document_scores.append(document_model.score([row["body_text"]])[0])
        scores = sentence_model.score([sentence.text for sentence in sentences])
        window_scores.append(strongest_window(scores))

    if len(set(labels)) != 2:
        raise SystemExit("В ROFT validation должны присутствовать оба класса.")

    document = np.asarray(document_scores)
    windows = np.asarray(window_scores)
    results = []

    for weight in WEIGHTS:
        combined = (1 - weight) * document + weight * windows
        results.append(
            {
                "window_weight": weight,
                "roc_auc": float(roc_auc_score(labels, combined)),
            }
        )

    best = max(results, key=lambda result: result["roc_auc"])
    report = {
        "dataset": "roft",
        "split": "validation",
        "documents": len(labels),
        "human": labels.count(0),
        "mixed": labels.count(1),
        "window_size": WINDOW_SIZE,
        "baseline_roc_auc": results[0]["roc_auc"],
        "best": best,
        "results": results,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    REPORT_PATH.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()