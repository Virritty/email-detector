import json

from sklearn.metrics import roc_auc_score

from training.compare_mixed_scores import (
    DOCUMENT_MODEL,
    ROOT,
    SENTENCE_MODEL,
    WINDOW_SIZE,
    LinearTextDetector,
    read_roft,
    roft_sentences,
    strongest_window,
)


WINDOW_WEIGHT = 0.5
REPORT_PATH = ROOT / "artifacts" / "mixed_scores_test.json"


def main() -> None:
    document_model = LinearTextDetector(DOCUMENT_MODEL)
    sentence_model = LinearTextDetector(SENTENCE_MODEL)

    labels = []
    baseline_scores = []
    combined_scores = []

    for row in read_roft("test"):
        sentences, _, _ = roft_sentences(row)
        labels.append(int(row["label"] == "ai"))

        document_score = document_model.score([row["body_text"]])[0]
        sentence_scores = sentence_model.score(
            [sentence.text for sentence in sentences]
        )
        window_score = strongest_window(sentence_scores)

        baseline_scores.append(document_score)
        combined_scores.append(
            (1 - WINDOW_WEIGHT) * document_score + WINDOW_WEIGHT * window_score
        )

    if len(set(labels)) != 2:
        raise SystemExit("В ROFT test должны присутствовать оба класса.")

    baseline_auc = float(roc_auc_score(labels, baseline_scores))
    combined_auc = float(roc_auc_score(labels, combined_scores))

    report = {
        "dataset": "roft",
        "split": "test",
        "documents": len(labels),
        "human": labels.count(0),
        "mixed": labels.count(1),
        "window_size": WINDOW_SIZE,
        "window_weight_from_validation": WINDOW_WEIGHT,
        "baseline_roc_auc": baseline_auc,
        "combined_roc_auc": combined_auc,
        "roc_auc_gain": combined_auc - baseline_auc,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    REPORT_PATH.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
    