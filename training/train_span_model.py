import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from detector.text_segments import segment_email
from training.train_text_model import VECTORIZER_CONFIG


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "public_text_split"
OUTPUT_DIR = ROOT / "artifacts" / "span_baseline"
BATCH_SIZE = 512
SEED = 42


def read_roft(split: str):
    path = DATA_DIR / f"{split}.jsonl"
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["dataset"] == "roft" and row["generated_spans"] is not None:
                yield row


def roft_sentences(row: dict):
    body = row["body_text"]
    spans = row["generated_spans"]

    # Импортёр ROFT записывает либо один машинный интервал, либо пустой список.
    if len(spans) > 1:
        raise ValueError(f"{row['id']}: ожидался максимум один интервал ROFT")

    ai_start = ai_end = 0
    if spans:
        interval = spans[0]
        ai_start, ai_end = interval["start"], interval["end"]

        if interval["source"] != "body_text" or not 0 <= ai_start < ai_end <= len(body):
            raise ValueError(f"{row['id']}: неверные границы интервала ROFT")

    sentences = segment_email("", body).sentences
    return sentences, ai_start, ai_end


def overlap(start: int, end: int, ai_start: int, ai_end: int) -> int:
    return max(0, min(end, ai_end) - max(start, ai_start))


def train(model: SGDClassifier, vectorizer: HashingVectorizer) -> dict:
    texts = []
    labels = []
    counts = {"documents": 0, "human_sentences": 0, "ai_sentences": 0}
    classes = np.array([0, 1])

    for row in read_roft("train"):
        counts["documents"] += 1
        sentences, ai_start, ai_end = roft_sentences(row)

        for sentence in sentences:
            ai_chars = overlap(sentence.start, sentence.end, ai_start, ai_end)
            length = sentence.end - sentence.start

            # Если граница проходит внутри предложения, метку для обучения
            # определяем по большинству символов. В метрике считаем точно.
            label = int(2 * ai_chars > length)
            counts["ai_sentences" if label else "human_sentences"] += 1
            texts.append(sentence.text)
            labels.append(label)

            if len(texts) == BATCH_SIZE:
                model.partial_fit(vectorizer.transform(texts), labels, classes=classes)
                texts.clear()
                labels.clear()

    if not counts["human_sentences"] or not counts["ai_sentences"]:
        raise SystemExit("В train для локализации нужны человеческие и машинные предложения.")

    if texts:
        model.partial_fit(vectorizer.transform(texts), labels, classes=classes)

    return counts


def validate(model: SGDClassifier, vectorizer: HashingVectorizer) -> dict:
    scores = []
    lengths = []
    positive_chars = []
    gold_chars = 0
    documents = 0

    texts = []

    for row in read_roft("validation"):
        documents += 1
        sentences, ai_start, ai_end = roft_sentences(row)
        gold_chars += ai_end - ai_start

        for sentence in sentences:
            texts.append(sentence.text)
            lengths.append(sentence.end - sentence.start)
            positive_chars.append(
                overlap(sentence.start, sentence.end, ai_start, ai_end)
            )

            if len(texts) == BATCH_SIZE:
                scores.extend(model.predict_proba(vectorizer.transform(texts))[:, 1])
                texts.clear()

    if texts:
        scores.extend(model.predict_proba(vectorizer.transform(texts))[:, 1])

    if not scores or not gold_chars:
        raise SystemExit("В validation для локализации нет оценок или машинных интервалов.")

    scores_array = np.asarray(scores)
    order = np.argsort(-scores_array)
    sorted_scores = scores_array[order]
    predicted = np.cumsum(np.asarray(lengths)[order])
    true_positive = np.cumsum(np.asarray(positive_chars)[order])

    # При одинаковом score все предложения должны пересечь порог вместе.
    candidates = np.flatnonzero(
        np.r_[sorted_scores[:-1] != sorted_scores[1:], True]
    )
    f1 = 2 * true_positive / (predicted + gold_chars)
    best = candidates[np.argmax(f1[candidates])]

    return {
        "split": "validation",
        "dataset": "roft",
        "documents": documents,
        "sentences": len(scores),
        "threshold": float(sorted_scores[best]),
        "character_precision": float(true_positive[best] / predicted[best]),
        "character_recall": float(true_positive[best] / gold_chars),
        "character_f1": float(f1[best]),
        "gold_ai_characters": gold_chars,
        "predicted_ai_characters": int(predicted[best]),
        "correct_ai_characters": int(true_positive[best]),
    }


def main() -> None:
    start = perf_counter()
    vectorizer = HashingVectorizer(**VECTORIZER_CONFIG)
    model = SGDClassifier(loss="log_loss", random_state=SEED, average=True)

    print("Обучаю модель предложений на ROFT train...", flush=True)
    train_counts = train(model, vectorizer)
    print(f"Обучающие примеры: {train_counts}", flush=True)

    print("Подбираю порог по посимвольному F1 на ROFT validation...", flush=True)
    report = validate(model, vectorizer)
    report["training_data"] = train_counts
    report["total_seconds"] = round(perf_counter() - start, 2)

    model_data = {
        "model_type": "hashing_sgd_sentence",
        "labels": {"0": "human", "1": "ai"},
        "vectorizer": VECTORIZER_CONFIG,
        "coefficients": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "threshold": report["threshold"],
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


if __name__ == "__main__":
    main()