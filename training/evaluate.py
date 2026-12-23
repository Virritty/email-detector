from itertools import islice
import json
import numpy as np
from pathlib import Path
from time import perf_counter
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from detector.text import DOCUMENT_MODEL, SENTENCE_MODEL, LinearTextDetector, strongest_window, WINDOW_SIZE, WINDOW_WEIGHT
from training.text import overlap, roft_sentences, read_roft
from collections import Counter, defaultdict
from random import Random
from scipy.special import expit
from threadpoolctl import threadpool_limits
from detector.analyzer import combine_email_signals
from training.image import DATA_DIR as IMAGE_FEATURES_DIR, FILES as IMAGE_FEATURE_FILES, OUTPUT_DIR as IMAGE_ARTIFACTS_DIR, plan_splits


ROOT = Path(__file__).resolve().parent.parent

TEST_PATH = ROOT / "data" / "public_text_split" / "test.jsonl"

TEXT_REPORT_PATH = ROOT / "artifacts" / "public_text_test_metrics.json"

BATCH_SIZE = 512

def evaluate_public_text() -> None:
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

    TEXT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEXT_REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Отчёт сохранён в {TEXT_REPORT_PATH}")


MIXED_VALIDATION_REPORT_PATH = ROOT / "artifacts" / "mixed_scores_validation.json"

WINDOW_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)

def compare_mixed() -> None:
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

    for weight in WINDOW_WEIGHTS:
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

    MIXED_VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    MIXED_VALIDATION_REPORT_PATH.write_text(output + "\n", encoding="utf-8")
    print(output)


MIXED_TEST_REPORT_PATH = ROOT / "artifacts" / "mixed_scores_test.json"

def evaluate_mixed() -> None:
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

    MIXED_TEST_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    MIXED_TEST_REPORT_PATH.write_text(output + "\n", encoding="utf-8")
    print(output)


TEXT_DIR = ROOT / "data" / "public_text_split"

OUTPUT_DIR = ROOT / "data" / "fusion_validation"

IMAGE_MODEL_PATH = IMAGE_ARTIFACTS_DIR / "model.json"

SPLITS = ("validation", "test")

PER_CLASS = 200

SEED = 42

def sample_texts(split: str, rng: Random, detector: LinearTextDetector) -> dict:
    by_label = {0: [], 1: []}
    seen = Counter()

    with (TEXT_DIR / f"{split}.jsonl").open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            if not line.strip():
                continue

            row = json.loads(line)
            if row["label"] not in {"human", "ai"} or not row["body_text"].strip():
                continue

            label = int(row["label"] == "ai")
            sample = by_label[label]
            seen[label] += 1
            item = (index, row["body_text"])

            # Равномерная выборка без загрузки всего корпуса в память.
            if len(sample) < PER_CLASS:
                sample.append(item)
            else:
                position = rng.randrange(seen[label])
                if position < PER_CLASS:
                    sample[position] = item

    result = {}
    for label, sample in by_label.items():
        if len(sample) != PER_CLASS:
            raise SystemExit(f"{split}: недостаточно текстов класса {label}.")

        scores = detector.score([body for _, body in sample])
        result[label] = [
            {"id": f"{split}:text:{index}", "score": float(score)}
            for (index, _), score in zip(sample, scores, strict=True)
        ]

    return result

def sample_images(plans, config: dict, rng: Random) -> dict:
    coefficients = np.asarray(config["coefficients"], dtype=float)
    intercept = float(config["intercept"])
    result = {split: {0: [], 1: []} for split in SPLITS}

    for split in SPLITS:
        candidates = {0: [], 1: []}
        for path, labels, indices in plans:
            for index in indices[split]:
                candidates[int(labels[index])].append((path, index))

        selected = defaultdict(list)
        for label, pool in candidates.items():
            if len(pool) < PER_CLASS:
                raise SystemExit(f"{split}: недостаточно изображений класса {label}.")

            for path, index in rng.sample(pool, PER_CLASS):
                selected[path].append((label, index))

        for path, rows in selected.items():
            with np.load(path, allow_pickle=False) as archive:
                if archive["weights"].item() != config["weights"]:
                    raise ValueError(f"{path.name}: веса MobileNet не совпадают с моделью.")

                features = archive["features"][[index for _, index in rows]]

            scores = expit(features @ coefficients + intercept)
            for (label, index), score in zip(rows, scores, strict=True):
                result[split][label].append({
                    "id": f"{path.stem}:{index}",
                    "score": float(score),
                })

        for samples in result[split].values():
            rng.shuffle(samples)

    return result

def build_pairs(split: str, texts: dict, images: dict):
    for text_label in (0, 1):
        for image_label in (0, 1):
            for text, image in zip(
                texts[text_label], images[image_label], strict=True
            ):
                combined = combine_email_signals(
                    text["score"],
                    [{"score": image["score"]}],
                )
                yield {
                    "split": split,
                    "text_id": text["id"],
                    "image_id": image["id"],
                    "text_label": text_label,
                    "image_label": image_label,
                    "label": int(bool(text_label or image_label)),
                    "document_score": text["score"],
                    "image_score": image["score"],
                    "combined_score": combined["score"],
                }

def prepare_fusion() -> None:
    image_paths = [IMAGE_FEATURES_DIR / name for name in IMAGE_FEATURE_FILES]
    required = [
        DOCUMENT_MODEL,
        IMAGE_MODEL_PATH,
        *(TEXT_DIR / f"{split}.jsonl" for split in SPLITS),
        *image_paths,
    ]
    for path in required:
        if not path.is_file():
            raise SystemExit(f"Файл не найден: {path}")

    if OUTPUT_DIR.exists():
        raise SystemExit(f"Каталог результатов уже существует: {OUTPUT_DIR}")

    rng = Random(SEED)
    image_config = json.loads(IMAGE_MODEL_PATH.read_text(encoding="utf-8"))
    document_model = LinearTextDetector(DOCUMENT_MODEL)

    print("Восстанавливаю исходное разбиение изображений...", flush=True)
    plans, _ = plan_splits(image_paths)

    with threadpool_limits(limits=2):
        images = sample_images(plans, image_config, rng)
        pairs = {}
        for split in SPLITS:
            print(f"Готовлю {split}...", flush=True)
            texts = sample_texts(split, rng, document_model)
            pairs[split] = list(build_pairs(split, texts, images[split]))

    OUTPUT_DIR.mkdir(parents=True)
    for split, rows in pairs.items():
        path = OUTPUT_DIR / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")

        positives = sum(row["label"] for row in rows)
        print(f"{split}: {len(rows)} комбинаций ({positives} AI, {len(rows) - positives} human)")

    print(f"Результаты сохранены в {OUTPUT_DIR}")


DATA_DIR = ROOT / "data" / "fusion_validation"

FUSION_REPORT_PATH = ROOT / "artifacts" / "fusion_threshold_metrics.json"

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

def evaluate_fusion() -> None:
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

    FUSION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    FUSION_REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nОтчёт сохранён в {FUSION_REPORT_PATH}")
