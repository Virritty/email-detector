import argparse
from collections import Counter
import hashlib
from io import BytesIO
from itertools import islice
from pathlib import Path
from time import perf_counter

from datasets import Image as DatasetImage, load_dataset
from huggingface_hub import HfApi
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from training.ntire_loader import NTIRE, download_shard, iter_ntire_shard


ROOT = Path(__file__).resolve().parents[1]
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


def main() -> None:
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


if __name__ == "__main__":
    main()