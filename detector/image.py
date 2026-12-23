import argparse
import csv
import io
import hashlib
import numpy as np
import torch
import json
from collections import Counter
from pathlib import PurePosixPath, Path
from zipfile import ZipFile
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps
from io import BytesIO
from itertools import islice
from time import perf_counter
from datasets import Image as DatasetImage, load_dataset
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from scipy.special import expit
from detector.parser import EmailImage


NTIRE = "deepfakesMSU/NTIRE-RobustAIGenDetection-train"

def download_shard(shard: int, revision: str) -> str:
    return hf_hub_download(
        repo_id=NTIRE,
        repo_type="dataset",
        filename=f"shard_{shard}.zip",
        revision=revision,
    )

def iter_ntire_shard(archive_path: str):
    """Выдаёт имя файла, бинарную метку и байты картинки из ZIP."""
    with ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        label_files = sorted(
            name for name in members
            if PurePosixPath(name).name == "labels.csv"
        )
        if len(label_files) != 1:
            raise ValueError(f"В ZIP найдено файлов labels.csv: {len(label_files)}")

        labels_path = PurePosixPath(label_files[0])
        with archive.open(labels_path.as_posix()) as source:
            with io.TextIOWrapper(source, encoding="utf-8-sig", newline="") as text:
                reader = csv.DictReader(text)
                required = {"image_name", "label"}

                if not required.issubset(reader.fieldnames or []):
                    raise ValueError(f"Неожиданные колонки CSV: {reader.fieldnames}")

                for row in reader:
                    image_name = row["image_name"].strip()
                    label = int(row["label"])
                    if label not in {0, 1}:
                        raise ValueError(f"Неизвестная метка {label} для {image_name}")

                    image_path = labels_path.parent / "images" / image_name
                    if image_path.as_posix() not in members and not image_path.suffix:
                        image_path = image_path.with_suffix(".jpg")
                    if image_path.as_posix() not in members:
                        raise ValueError(f"Картинка из CSV отсутствует в ZIP: {image_path}")

                    yield image_name, label, archive.read(image_path.as_posix())

def inspect_ntire() -> None:
    parser = argparse.ArgumentParser(description="Проверка картинок в шарде NTIRE")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    if args.shard < 0 or args.limit < 1:
        parser.error("--shard должен быть неотрицательным, --limit — положительным")

    revision = HfApi().dataset_info(NTIRE).sha
    if not revision:
        raise SystemExit("Не удалось определить версию NTIRE.")

    print(f"Загружаю shard_{args.shard}.zip, версия {revision}...", flush=True)
    archive_path = download_shard(args.shard, revision)

    labels = Counter()
    formats = Counter()

    rows = iter_ntire_shard(archive_path)
    try:
        for _ in range(args.limit):
            row = next(rows, None)
            if row is None:
                break

            _, label, data = row
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                formats[image.format or "unknown"] += 1
            labels[label] += 1
    finally:
        rows.close()

    if not labels:
        raise SystemExit("Не удалось прочитать ни одной картинки из архива.")

    print(f"NTIRE — прочитано картинок: {sum(labels.values())}")
    print(f"NTIRE — метки: {dict(labels)}")
    print(f"NTIRE — форматы: {dict(formats)}")


ROOT = Path(__file__).resolve().parent.parent

DEFACTIFY = "Rajarshi-Roy-research/Defactify_Image_Dataset"

WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1

BATCH_SIZE = 32

class ImageEncoder:
    def __init__(self) -> None:
        self.transform = WEIGHTS.transforms()
        self.model = mobilenet_v3_small(weights=WEIGHTS)
        self.model.classifier = nn.Identity()
        self.model.requires_grad_(False)
        self.model.eval()

    def prepare(self, data: bytes) -> torch.Tensor:
        with Image.open(BytesIO(data)) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return self.transform(rgb)

    @torch.inference_mode()
    def encode_batch(self, images: list[torch.Tensor]) -> np.ndarray:
        return self.model(torch.stack(images)).cpu().numpy()

def defactify_rows(revision: str, split: str):
    rows = load_dataset(
        DEFACTIFY, split=split, revision=revision, streaming=True
    ).cast_column("Image", DatasetImage(decode=False))

    for row in rows:
        data = row["Image"]["bytes"]
        if data is None:
            raise ValueError("Defactify вернул запись без байтов изображения.")

        caption = " ".join((row["Caption"] or "").casefold().split())
        yield caption, int(row["Label_A"]), data

def extract_features() -> None:
    parser = argparse.ArgumentParser(description="Извлечение признаков изображений")
    parser.add_argument("source", choices=("ntire", "defactify"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--revision", help="Версия датасета из предыдущего прогона")
    args = parser.parse_args()

    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--threads и --limit должны быть положительными")
    if args.source == "ntire" and args.shard < 0:
        parser.error("--shard должен быть неотрицательным")

    torch.set_num_threads(args.threads)
    repo_id = NTIRE if args.source == "ntire" else DEFACTIFY
    revision = args.revision or HfApi().dataset_info(repo_id).sha
    if not revision:
        raise SystemExit(f"Не удалось определить версию {repo_id}")

    part = f"shard_{args.shard}" if args.source == "ntire" else args.split
    folder = "image_features_preview" if args.limit else "image_features"
    output = ROOT / "data" / folder / f"{args.source}_{part}.npz"
    if output.exists():
        raise SystemExit(f"Файл уже существует: {output}")

    print(f"Источник: {repo_id}, версия: {revision}", flush=True)
    if args.source == "ntire":
        print(f"Открываю {part}.zip через кэш Hugging Face...", flush=True)
        archive = download_shard(args.shard, revision)
        rows = iter_ntire_shard(archive)
    else:
        rows = defactify_rows(revision, args.split)

    print("Загружаю MobileNet V3 Small...", flush=True)
    encoder = ImageEncoder()

    vectors = []
    batch = []
    labels = []
    hashes = []
    groups = []
    counts = Counter()
    skipped = 0

    start = perf_counter()
    try:
        for index, (group_value, label, data) in enumerate(
            islice(rows, args.limit), start=1
        ):
            if label not in {0, 1}:
                raise ValueError(f"Неизвестная метка: {label}")

            try:
                image = encoder.prepare(data)
            except (OSError, ValueError, Image.DecompressionBombError):
                skipped += 1
                continue

            image_hash = hashlib.sha256(data).hexdigest()
            group_text = group_value or image_hash
            group_hash = hashlib.sha256(group_text.encode("utf-8")).hexdigest()

            batch.append(image)
            labels.append(label)
            hashes.append(image_hash)
            groups.append(f"{args.source}:{group_hash}")
            counts[label] += 1

            if len(batch) == BATCH_SIZE:
                vectors.append(encoder.encode_batch(batch))
                batch.clear()

            if index % 1000 == 0:
                print(f"Прочитано {index}, пропущено {skipped}", flush=True)
    finally:
        rows.close()

    if batch:
        vectors.append(encoder.encode_batch(batch))
    if not vectors:
        raise SystemExit("Не удалось получить признаки ни для одной картинки.")

    features = np.concatenate(vectors)
    elapsed = perf_counter() - start

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez(
            file,
            features=features,
            labels=np.asarray(labels, dtype=np.uint8),
            image_hashes=np.asarray(hashes),
            groups=np.asarray(groups),
            repository=repo_id,
            revision=revision,
            source_part=part,
            weights=WEIGHTS.name,
        )
    temporary.replace(output)

    print(f"Размер массива признаков: {features.shape}")
    print(f"Метки: {dict(sorted(counts.items()))}, пропущено: {skipped}")
    print(f"Время чтения и извлечения признаков: {elapsed:.1f} с")
    print(f"Скорость: {len(labels) / elapsed:.1f} картинок/с")
    print(f"Сохранено в {output}")


IMAGE_MODEL = (
    Path(__file__).resolve().parent.parent
    / "artifacts"
    / "image_baseline"
    / "model.json"
)

class ImageDetector:
    def __init__(self, path: Path = IMAGE_MODEL) -> None:
        config = json.loads(path.read_text(encoding="utf-8"))
        self.coefficients = np.asarray(config["coefficients"], dtype=float)
        self.intercept = float(config["intercept"])
        self.threshold_logit = float(config["threshold_logit"])

        if config["weights"] != WEIGHTS.name:
            raise ValueError("Веса MobileNet отличаются от использованных при обучении.")
        if self.coefficients.shape != (config["feature_count"],):
            raise ValueError("Размер коэффициентов модели не совпадает с конфигурацией.")

        torch.set_num_threads(2)
        self.encoder = ImageEncoder()

    def analyze(self, image: EmailImage) -> dict:
        result = {
            "filename": image.filename,
            "content_type": image.content_type,
            "content_id": image.content_id,
            "inline": image.inline,
            "score": None,
            "flagged": None,
            "threshold": float(expit(self.threshold_logit)),
        }

        try:
            prepared = self.encoder.prepare(image.data)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            result["error"] = type(error).__name__
            result["explanation"] = "Изображение не удалось декодировать."
            return result

        features = self.encoder.encode_batch([prepared])[0]
        logit = float(features @ self.coefficients + self.intercept)
        score = float(expit(logit))
        flagged = logit >= self.threshold_logit

        result["score"] = score
        result["flagged"] = flagged
        comparison = "достигла порога" if flagged else "ниже порога"
        result["explanation"] = (
            f"Оценка классификатора по признакам MobileNet "
            f"{score:.3f}, {comparison} {result['threshold']:.3f}."
        )
        return result
