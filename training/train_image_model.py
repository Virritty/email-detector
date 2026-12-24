from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from training.split_text_dataset import Groups, choose_split


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "image_features"
OUTPUT_DIR = ROOT / "artifacts" / "image_baseline"

FILES = ["defactify_train.npz", *[f"ntire_shard_{i}.npz" for i in range(6)]]
SPLITS = ("train", "validation", "test")
WEIGHTS = "IMAGENET1K_V1"
FEATURE_COUNT = 576


def plan_splits(paths: list[Path]):
    groups = Groups()
    owners = {}
    conflicts = set()
    metadata = []

    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if data["weights"].item() != WEIGHTS:
                raise ValueError(f"{path.name}: несовместимые веса MobileNet")

            labels = data["labels"]
            hashes = data["image_hashes"].tolist()
            image_groups = data["groups"].tolist()

        if labels.ndim != 1 or not len(labels) == len(hashes) == len(image_groups):
            raise ValueError(f"{path.name}: размеры меток и групп не совпадают")
        if not np.isin(labels, [0, 1]).all():
            raise ValueError(f"{path.name}: ожидались метки 0 и 1")

        metadata.append((path, labels, hashes, image_groups))
        for image_hash, group, label in zip(hashes, image_groups, labels, strict=True):
            groups.add(group)
            owner_group, owner_label = owners.setdefault(image_hash, (group, label))
            groups.merge(group, owner_group)
            if owner_label != label:
                conflicts.add(image_hash)

    seen = set()
    excluded = Counter()
    plans = []

    for path, labels, hashes, image_groups in metadata:
        indices = {split: [] for split in SPLITS}
        for index, (image_hash, group) in enumerate(zip(hashes, image_groups, strict=True)):
            if image_hash in conflicts:
                excluded["conflicting_rows"] += 1
            elif image_hash in seen:
                excluded["duplicate_rows"] += 1
            else:
                seen.add(image_hash)
                split = choose_split(groups.find(group))
                indices[split].append(index)

        plans.append((path, labels, indices))

    return plans, dict(excluded)


def load_splits(plans):
    sizes = {
        split: sum(len(indices[split]) for _, _, indices in plans)
        for split in SPLITS
    }
    features = {
        split: np.empty((sizes[split], FEATURE_COUNT), dtype=np.float32)
        for split in SPLITS
    }
    labels_by_split = {
        split: np.empty(sizes[split], dtype=np.uint8) for split in SPLITS
    }
    sources = {
        split: np.empty(sizes[split], dtype="<U9") for split in SPLITS
    }
    offsets = {split: 0 for split in SPLITS}

    for path, labels, indices in plans:
        print(f"Читаю признаки из {path.name}...", flush=True)
        with np.load(path, allow_pickle=False) as data:
            matrix = data["features"]

        if matrix.shape != (len(labels), FEATURE_COUNT):
            raise ValueError(f"{path.name}: неверная форма признаков {matrix.shape}")

        source = "ntire" if path.name.startswith("ntire_") else "defactify"
        for split in SPLITS:
            rows = indices[split]
            start = offsets[split]
            end = start + len(rows)
            features[split][start:end] = matrix[rows]
            labels_by_split[split][start:end] = labels[rows]
            sources[split][start:end] = source
            offsets[split] = end

    for split in SPLITS:
        if np.unique(labels_by_split[split]).size != 2:
            raise ValueError(f"В {split} нужны оба класса.")
        print(f"{split}: {sizes[split]:,} изображений", flush=True)

    return features, labels_by_split, sources


def calculate_metrics(labels, scores, threshold: float) -> dict:
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "rows": int(labels.size),
        "real": int(tn + fp),
        "ai": int(fn + tp),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "fpr_real": float(fp / (fp + tn)),
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    paths = [DATA_DIR / filename for filename in FILES]
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"Файл не найден: {path}")

    start = perf_counter()
    print("Группирую изображения и проверяю дубликаты...", flush=True)
    plans, excluded = plan_splits(paths)
    features, labels, sources = load_splits(plans)

    print("Обучаю логистическую регрессию на двух потоках...", flush=True)
    training_start = perf_counter()

    with threadpool_limits(limits=2):
        scaler = StandardScaler(copy=False)
        train_features = scaler.fit_transform(features["train"])
        model = LogisticRegression(solver="lbfgs", max_iter=300)
        model.fit(train_features, labels["train"])
        training_seconds = perf_counter() - training_start

        # Включаем масштабирование в коэффициенты. При анализе EML
        # достаточно подать исходный вектор MobileNet и применить sigmoid.
        coefficients = model.coef_[0] / scaler.scale_
        intercept = float(model.intercept_[0] - scaler.mean_ @ coefficients)

        validation_logits = features["validation"] @ coefficients + intercept
        fpr, tpr, candidates = roc_curve(
            labels["validation"], validation_logits, drop_intermediate=False
        )
        finite = np.flatnonzero(np.isfinite(candidates))
        best = finite[np.argmax((tpr - fpr)[finite])]
        threshold_logit = float(candidates[best])

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        write_json(
            OUTPUT_DIR / "model.json",
            {
                "model_type": "mobilenet_v3_small_logistic",
                "weights": WEIGHTS,
                "feature_count": FEATURE_COUNT,
                "positive_label": "ai",
                "coefficients": coefficients.tolist(),
                "intercept": intercept,
                "threshold_logit": threshold_logit,
            },
        )

        test_logits = features["test"] @ coefficients + intercept

    test_by_source = {}
    for source in ("ntire", "defactify"):
        mask = sources["test"] == source
        if np.unique(labels["test"][mask]).size == 2:
            test_by_source[source] = calculate_metrics(
                labels["test"][mask], test_logits[mask], threshold_logit
            )

    report = {
        "input_rows": sum(len(file_labels) for _, file_labels, _ in plans),
        "excluded": excluded,
        "train_rows": int(labels["train"].size),
        "training_seconds": round(training_seconds, 2),
        "total_seconds": round(perf_counter() - start, 2),
        "threshold_logit": threshold_logit,
        "validation": calculate_metrics(
            labels["validation"], validation_logits, threshold_logit
        ),
        "test": calculate_metrics(labels["test"], test_logits, threshold_logit),
        "test_by_source": test_by_source,
    }
    write_json(OUTPUT_DIR / "metrics.json", report)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Модель и метрики сохранены в {OUTPUT_DIR}")


if __name__ == "__main__":
    main()