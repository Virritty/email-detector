from itertools import islice
import json
from pathlib import Path
from time import perf_counter

from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from detector.analyze_email import DOCUMENT_MODEL, SENTENCE_MODEL, LinearTextDetector
from training.train_span_model import overlap, roft_sentences


ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "public_text_split" / "test.jsonl"
REPORT_PATH = ROOT / "artifacts" / "public_text_test_metrics.json"
BATCH_SIZE = 512


def main() -> None:
    start = perf_counter()
    document_model = LinearTextDetector(DOCUMENT_MODEL)
    sentence_model = LinearTextDetector(SENTENCE_MODEL)

    document_labels = []
    document_scores = []
    roft_labels = []
    roft_scores = []
    roft_documents = 0
    gold_chars = 0
    predicted_chars = 0
    correct_chars = 0

    with TEST_PATH.open(encoding="utf-8") as source:
        rows = (json.loads(line) for line in source if line.strip())

        while batch := list(islice(rows, BATCH_SIZE)):
            labels = [int(row["label"] == "ai") for row in batch]
            scores = document_model.score([row["body_text"] for row in batch])
            document_labels.extend(labels)
            document_scores.extend(scores)

            for row, label, score in zip(batch, labels, scores, strict=True):
                if row["dataset"] != "roft" or row["generated_spans"] is None:
                    continue

                roft_labels.append(label)
                roft_scores.append(score)

                sentences, ai_start, ai_end = roft_sentences(row)
                roft_documents += 1
                gold_chars += ai_end - ai_start
                sentence_scores = sentence_model.score(
                    [sentence.text for sentence in sentences]
                )

                for sentence, sentence_score in zip(
                    sentences, sentence_scores, strict=True
                ):
                    if sentence_score >= sentence_model.threshold:
                        predicted_chars += sentence.end - sentence.start
                        correct_chars += overlap(
                            sentence.start, sentence.end, ai_start, ai_end
                        )

    if len(set(document_labels)) != 2:
        raise SystemExit("В test нужны оба документных класса.")
    if not gold_chars:
        raise SystemExit("В ROFT test нет размеченных машинных фрагментов.")

    predictions = [
        int(score >= document_model.threshold) for score in document_scores
    ]
    tn, fp, fn, tp = confusion_matrix(
        document_labels, predictions, labels=[0, 1]
    ).ravel()

    report = {
        "split": "test",
        "document": {
            "rows": len(document_labels),
            "threshold": document_model.threshold,
            "roc_auc": float(roc_auc_score(document_labels, document_scores)),
            "precision": float(
                precision_score(document_labels, predictions, zero_division=0)
            ),
            "recall": float(
                recall_score(document_labels, predictions, zero_division=0)
            ),
            "f1": float(f1_score(document_labels, predictions, zero_division=0)),
            "fpr_human": float(fp / (fp + tn)),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
        },
        "roft_localization": {
            "documents": roft_documents,
            "threshold": sentence_model.threshold,
            "character_precision": (
                correct_chars / predicted_chars if predicted_chars else 0.0
            ),
            "character_recall": correct_chars / gold_chars,
            "character_f1": 2 * correct_chars / (predicted_chars + gold_chars),
        },
        "roft_document_roc_auc": (
            float(roc_auc_score(roft_labels, roft_scores))
            if len(set(roft_labels)) == 2
            else None
        ),
        "elapsed_seconds": round(perf_counter() - start, 2),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Отчёт сохранён в {REPORT_PATH}")


if __name__ == "__main__":
    main()