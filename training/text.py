from itertools import islice
import json
import numpy as np
import argparse
from pathlib import Path
from time import perf_counter
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from detector.parser import segment_email
from collections import defaultdict, Counter
from detector.text import DOCUMENT_MODEL, LinearTextDetector, SENTENCE_MODEL, strongest_window
from joblib import dump, load
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "public_text_split"

DOCUMENT_OUTPUT_DIR = ROOT / "artifacts" / "text_baseline_fpr20"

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

def train_document() -> None:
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

    DOCUMENT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (DOCUMENT_OUTPUT_DIR / "model.json").write_text(
        json.dumps(model_data, ensure_ascii=False),
        encoding="utf-8",
    )
    (DOCUMENT_OUTPUT_DIR / "validation_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Модель и отчёт сохранены в {DOCUMENT_OUTPUT_DIR}")


SPAN_OUTPUT_DIR = ROOT / "artifacts" / "span_baseline"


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

def train_spans() -> None:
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

    SPAN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (SPAN_OUTPUT_DIR / "model.json").write_text(
        json.dumps(model_data, ensure_ascii=False),
        encoding="utf-8",
    )
    (SPAN_OUTPUT_DIR / "validation_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))


VALIDATION_PATH = ROOT / "data" / "public_text_split" / "validation.jsonl"

THRESHOLD_REPORT_PATH = ROOT / "artifacts" / "validation_fpr20_by_dataset.json"


THRESHOLD_DATASETS = {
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

def check_thresholds() -> None:
    if not VALIDATION_PATH.is_file():
        raise SystemExit(f"Не найден файл: {VALIDATION_PATH}")

    model = LinearTextDetector(DOCUMENT_MODEL)
    print("Считаю оценки текущей модели на validation...", flush=True)
    by_dataset = collect_scores(model)

    datasets = {}
    dataset_thresholds = {}
    for key, name in THRESHOLD_DATASETS.items():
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

    THRESHOLD_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nОтчёт сохранён в {THRESHOLD_REPORT_PATH}")


FUSION_OUTPUT_DIR = ROOT / "artifacts" / "text_fusion"

MODEL_PATH = FUSION_OUTPUT_DIR / "model.joblib"

DATASETS = ("llmtrace", "roft", "seqxgpt")

CALIBRATION_FPR_PERCENT = 15

FUSION_BATCH_SIZE = 128


def read_rows(split: str):
    with (DATA_DIR / f"{split}.jsonl").open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)

def fit_seqxgpt_model():
    texts = []
    labels = []

    for row in read_rows("train"):
        if row["dataset"] == "seqxgpt":
            texts.append(model_text(row["body_text"]))
            labels.append(int(row["label"] == "ai"))

    if len(set(labels)) != 2:
        raise SystemExit("Для обучения SeqXGPT-модели нужны оба класса.")

    features = FeatureUnion([
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=4,
            max_features=60_000, dtype=np.float32, sublinear_tf=True,
        )),
        ("word", TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=40_000,
            dtype=np.float32, sublinear_tf=True,
        )),
    ])
    model = make_pipeline(
        features,
        LinearSVC(
            C=0.5, class_weight="balanced", dual="auto",
            max_iter=5000, random_state=SEED,
        ),
    )
    print(f"Обучаю SeqXGPT-модель на {len(labels):,} текстах...", flush=True)
    return model.fit(texts, labels)

def build_features(
    rows: list[dict],
    seqxgpt_model,
    *,
    document_model: LinearTextDetector | None = None,
    sentence_model: LinearTextDetector | None = None,
) -> np.ndarray:
    if document_model is None:
        document_model = LinearTextDetector(DOCUMENT_MODEL)
    if sentence_model is None:
        sentence_model = LinearTextDetector(SENTENCE_MODEL)
    features = []
    for start in range(0, len(rows), FUSION_BATCH_SIZE):
        batch = rows[start:start + FUSION_BATCH_SIZE]
        texts = [model_text(row["body_text"]) for row in batch]
        document_scores = document_model.score(texts)
        seqxgpt_scores = seqxgpt_model.decision_function(texts)

        sentences = [
            [span.text for span in segment_email("", text).sentences]
            for text in texts
        ]
        flat_scores = sentence_model.score([
            sentence for group in sentences for sentence in group
        ])

        offset = 0
        for document_score, seqxgpt_score, group in zip(
            document_scores, seqxgpt_scores, sentences, strict=True
        ):
            scores = flat_scores[offset:offset + len(group)]
            offset += len(group)
            features.append([
                document_score,
                seqxgpt_score,
                strongest_window(scores),
                sum(scores) / len(scores) if scores else 0.0,
            ])

        if (start // FUSION_BATCH_SIZE + 1) % 40 == 0:
            print(f"Оценено {start + len(batch):,}/{len(rows):,} текстов", flush=True)

    return np.asarray(features, dtype=np.float64)

def labels_and_sources(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([int(row["label"] == "ai") for row in rows]),
        np.asarray([row["dataset"] for row in rows]),
    )

def calibrate_threshold(
    scores: np.ndarray, labels: np.ndarray, sources: np.ndarray
) -> float:
    thresholds = []
    for name in DATASETS:
        human = np.sort(scores[(labels == 0) & (sources == name)])[::-1]
        if not len(human):
            raise SystemExit(f"В калибровке нет человеческих текстов для {name}.")

        allowed = len(human) * CALIBRATION_FPR_PERCENT // 100
        thresholds.append(float(np.nextafter(human[allowed], np.inf)))

    return max(thresholds)

def evaluate(
    scores: np.ndarray, labels: np.ndarray, sources: np.ndarray, threshold: float
) -> dict:
    report = {}
    for name in DATASETS:
        mask = sources == name
        human = scores[mask & (labels == 0)]
        ai = scores[mask & (labels == 1)]
        if not len(human) or not len(ai):
            raise SystemExit(f"Для оценки {name} нужны оба класса.")

        metrics = metrics_at_threshold(human, ai, threshold)
        tp = metrics["true_positives"]
        fp = metrics["false_positives"]
        fn = len(ai) - tp
        report[name] = {
            "human": len(human),
            "ai": len(ai),
            "roc_auc": float(roc_auc_score(labels[mask], scores[mask])),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn),
            **metrics,
        }
    return report

def train_and_check() -> dict:
    seqxgpt_model = fit_seqxgpt_model()
    rows = list(read_rows("validation"))
    labels, sources = labels_and_sources(rows)
    groups = [row["split_group"] for row in rows]
    strata = np.asarray([
        f"{source}:{label}" for source, label in zip(sources, labels, strict=True)
    ])

    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    parts = [indices for _, indices in splitter.split(labels, strata, groups)]
    fit_indices = np.concatenate(parts[:2])
    calibration_indices, check_indices = parts[2:]

    print("Собираю оценки на validation...", flush=True)
    features = build_features(rows, seqxgpt_model)

    counts = Counter(strata[fit_indices])
    weights = np.asarray([1 / counts[group] for group in strata[fit_indices]])
    weights /= weights.mean()

    fusion = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    fusion.fit(
        features[fit_indices],
        labels[fit_indices],
        logisticregression__sample_weight=weights,
    )
    scores = fusion.predict_proba(features)[:, 1]
    threshold = calibrate_threshold(
        scores[calibration_indices],
        labels[calibration_indices],
        sources[calibration_indices],
    )

    FUSION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dump(
        {"seqxgpt_model": seqxgpt_model, "fusion": fusion, "threshold": threshold},
        MODEL_PATH,
    )
    return {
        "split": "validation_check",
        "calibration_target_fpr": CALIBRATION_FPR_PERCENT / 100,
        "threshold": threshold,
        "by_dataset": evaluate(
            scores[check_indices], labels[check_indices],
            sources[check_indices], threshold,
        ),
    }

def evaluate_test() -> dict:
    if not MODEL_PATH.is_file():
        raise SystemExit("Сначала запусти python main.py train-fusion без --test.")

    bundle = load(MODEL_PATH)
    rows = list(read_rows("test"))
    labels, sources = labels_and_sources(rows)
    print("Собираю оценки на test с сохранённой моделью...", flush=True)

    features = build_features(rows, bundle["seqxgpt_model"])
    scores = bundle["fusion"].predict_proba(features)[:, 1]
    threshold = bundle["threshold"]
    return {
        "split": "test",
        "threshold": threshold,
        "by_dataset": evaluate(scores, labels, sources, threshold),
    }

def train_fusion() -> None:
    parser = argparse.ArgumentParser(description="Обучение и проверка комбинированной модели")
    parser.add_argument("--test", action="store_true", help="Проверить сохранённую модель")
    args = parser.parse_args()
    start = perf_counter()

    with threadpool_limits(limits=2):
        report = evaluate_test() if args.test else train_and_check()

    report["elapsed_seconds"] = round(perf_counter() - start, 2)
    report_path = FUSION_OUTPUT_DIR / f"{report['split']}_metrics.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n{report['split']} — общий порог {report['threshold']:.6f}")
    for name, metrics in report["by_dataset"].items():
        print(
            f"{name}: ROC-AUC {metrics['roc_auc']:.4f}, "
            f"FPR {metrics['fpr']:.1%}, recall {metrics['recall']:.1%}, "
            f"F1 {metrics['f1']:.4f}"
        )
    print(f"Отчёт сохранён в {report_path}")
