import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from joblib import dump, load
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from detector.analyze_email import DOCUMENT_MODEL, SENTENCE_MODEL, LinearTextDetector
from training.check_validation_thresholds import metrics_at_threshold
from detector.mixed_text_score import strongest_window
from detector.text_segments import segment_email
from training.train_text_model import model_text


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "public_text_split"
OUTPUT_DIR = ROOT / "artifacts" / "text_fusion"
MODEL_PATH = OUTPUT_DIR / "model.joblib"

DATASETS = ("llmtrace", "roft", "seqxgpt")
CALIBRATION_FPR_PERCENT = 15
BATCH_SIZE = 128
SEED = 42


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
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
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

        if (start // BATCH_SIZE + 1) % 40 == 0:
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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
        raise SystemExit("Сначала запусти train_text_fusion.py без --test.")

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение и проверка комбинированной модели")
    parser.add_argument("--test", action="store_true", help="Проверить сохранённую модель")
    args = parser.parse_args()
    start = perf_counter()

    with threadpool_limits(limits=2):
        report = evaluate_test() if args.test else train_and_check()

    report["elapsed_seconds"] = round(perf_counter() - start, 2)
    report_path = OUTPUT_DIR / f"{report['split']}_metrics.json"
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


if __name__ == "__main__":
    main()