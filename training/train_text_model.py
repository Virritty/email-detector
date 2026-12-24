from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "public_text_split"
OUTPUT_DIR = ROOT / "artifacts" / "text_baseline_fpr20"

BATCH_SIZE = 512
MAX_CHARS = 12_000
SEED = 42

VECTORIZER_CONFIG = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "n_features": 2**17,
    "alternate_sign": False,
    "lowercase": True,
    "norm": "l2",
}


def model_text(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text

    half = MAX_CHARS // 2
    return text[:half] + "\n" + text[-half:]


def batches(path: Path):
    with path.open(encoding="utf-8") as source:
        rows = (json.loads(line) for line in source if line.strip())

        while batch := list(islice(rows, BATCH_SIZE)):
            texts = [model_text(row["body_text"]) for row in batch]
            labels = np.array([int(row["label"] == "ai") for row in batch])
            yield texts, labels


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, recall, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )

    human_count = np.count_nonzero(labels == 0)
    ai_count = np.count_nonzero(labels == 1)

    false_positives = np.rint(fpr * human_count).astype(int)
    true_positives = np.rint(recall * ai_count).astype(int)
    false_negatives = ai_count - true_positives

    allowed = np.isfinite(thresholds) & (5 * false_positives <= human_count)
    if not np.any(allowed):
        raise SystemExit("На validation нет конечного порога с FPR не выше 20%.")

    f1 = (
        2 * true_positives
        / (2 * true_positives + false_positives + false_negatives)
    )
    candidates = np.flatnonzero(allowed)
    best = candidates[np.argmax(f1[candidates])]
    return float(thresholds[best])


def main() -> None:
    train_path = DATA_DIR / "train.jsonl"
    validation_path = DATA_DIR / "validation.jsonl"

    for path in (train_path, validation_path):
        if not path.is_file():
            raise SystemExit(f"Файл не найден: {path}")

    start = perf_counter()
    vectorizer = HashingVectorizer(**VECTORIZER_CONFIG)
    model = SGDClassifier(loss="log_loss", random_state=SEED, average=True)
    classes = np.array([0, 1])

    trained_rows = 0
    print("Начинаю обучение на train...", flush=True)

    for batch_number, (texts, labels) in enumerate(batches(train_path), start=1):
        model.partial_fit(vectorizer.transform(texts), labels, classes=classes)
        trained_rows += len(labels)

        if batch_number % 20 == 0:
            minutes = (perf_counter() - start) / 60
            print(f"Обработано {trained_rows:,} текстов за {minutes:.1f} мин", flush=True)

    if not trained_rows:
        raise SystemExit("Обучающая выборка пуста.")

    training_seconds = perf_counter() - start
    print("Считаю оценки на validation...", flush=True)

    validation_labels = []
    validation_scores = []

    for texts, labels in batches(validation_path):
        validation_labels.extend(labels)
        scores = model.predict_proba(vectorizer.transform(texts))[:, 1]
        validation_scores.extend(scores)

    labels = np.asarray(validation_labels)
    scores = np.asarray(validation_scores)
    if np.unique(labels).size != 2:
        raise SystemExit("Для расчёта метрик на validation нужны оба класса.")

    threshold = choose_threshold(labels, scores)
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()

    report = {
        "split": "validation",
        "train_rows": trained_rows,
        "validation_rows": int(labels.size),
        "training_seconds": round(training_seconds, 2),
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "fpr_human": float(fp / (fp + tn)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "total_seconds": round(perf_counter() - start, 2),
    }

    model_data = {
        "model_type": "hashing_sgd_logistic",
        "labels": {"0": "human", "1": "ai"},
        "vectorizer": VECTORIZER_CONFIG,
        "max_chars": MAX_CHARS,
        "training": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "passes": 1,
            "average": True,
        },
        "coefficients": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "threshold": threshold,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "model.json").write_text(
        json.dumps(model_data, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUTPUT_DIR / "validation_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Модель и отчёт сохранены в {OUTPUT_DIR}")


if __name__ == "__main__":
    main()