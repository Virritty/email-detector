import argparse
import csv
from collections import Counter
import io
from pathlib import PurePosixPath
from zipfile import ZipFile

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image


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


def main() -> None:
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


if __name__ == "__main__":
    main()