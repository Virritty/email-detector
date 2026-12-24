from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from detector.analyze_email import DOCUMENT_MODEL, LinearTextDetector
from detector.combine_email_signals import combine_email_signals
from training.train_image_model import DATA_DIR as IMAGE_FEATURES_DIR
from training.train_image_model import FILES as IMAGE_FEATURE_FILES
from training.train_image_model import OUTPUT_DIR as IMAGE_ARTIFACTS_DIR
from training.train_image_model import plan_splits


ROOT = Path(__file__).resolve().parents[1]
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


def main() -> None:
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


if __name__ == "__main__":
    main()
    