import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from training import build_labeled_eml as builder
from detector.eml_parser import clean_text
from training.split_text_dataset import normalized_text
from detector.text_segments import segment_email


ROOT = Path(__file__).resolve().parents[1]
DATASET = "shossan/CloseShell_2"
REVISION = "8ee89717d04f5789516a8adf3b232422548095e2"
SOURCE_FILE = "data/unseen_author_test.parquet"
OUTPUT_DIR = ROOT / "data" / "labeled_eml_closeshell"
TARGETS = {"train": 60, "validation": 20, "test": 20}
SEED = 42


def load_source():
    path = hf_hub_download(
        repo_id=DATASET,
        filename=SOURCE_FILE,
        repo_type="dataset",
        revision=REVISION,
    )
    columns = [
        "sample_id",
        "thread_id",
        "author_id",
        "candidate_reply",
        "candidate_source",
        "model_name",
        "label",
    ]
    return pq.read_table(path, columns=columns).to_pylist()


def text_fragments(text: str) -> list[str]:
    return [
        item.text
        for item in segment_email("", text).sentences
        if item.source == "body_text" and len(item.text) >= 20
    ]


def fingerprint(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", normalized_text(text))

    if len(words) < 3:
        return {(word,) for word in words}

    return set(zip(words, words[1:], words[2:]))


def similar(left: set, right: set) -> bool:
    union = left | right
    return bool(union) and len(left & right) / len(union) >= 0.85


def build_records(rows: list[dict]) -> list[dict]:
    rng = Random(SEED)
    humans = {}
    alternatives = defaultdict(list)

    for row in rows:
        sample_id = row["sample_id"]

        if row["label"] == 0 and row["candidate_source"] == "human":
            humans[sample_id] = row
        elif row["label"] == 1 and row["candidate_source"] == "ai":
            alternatives[sample_id].append(row)

    authors = sorted({row["author_id"] for row in humans.values()})
    rng.shuffle(authors)

    train_end = len(authors) * 60 // 100
    validation_end = len(authors) * 80 // 100

    author_splits = {
        **dict.fromkeys(authors[:train_end], "train"),
        **dict.fromkeys(authors[train_end:validation_end], "validation"),
        **dict.fromkeys(authors[validation_end:], "test"),
    }

    sample_ids = sorted(humans)
    rng.shuffle(sample_ids)

    records = []
    counts = Counter()
    used_threads = set()
    fingerprints = []

    for sample_id in sample_ids:
        human_row = humans[sample_id]
        split = author_splits[human_row["author_id"]]
        thread = str(human_row["thread_id"])

        if counts[split] >= TARGETS[split] or thread in used_threads:
            continue

        human_body = clean_text(human_row["candidate_reply"] or "")

        targets = [
            text for text in text_fragments(human_body)
            if text != human_body and human_body.count(text) == 1
        ]

        if len(human_body) < 70 or not targets:
            continue

        target = targets[len(targets) // 2]

        candidates = sorted(
            alternatives[sample_id],
            key=lambda row: row["model_name"]
        )
        rng.shuffle(candidates)

        for candidate in candidates:
            ai_body = clean_text(candidate["candidate_reply"] or "")

            replacements = [
                text for text in text_fragments(ai_body)
                if text not in human_body
            ]

            if len(ai_body) < 70 or not replacements:
                continue

            replacement = min(
                replacements,
                key=lambda text: abs(len(text) - len(target))
            )

            group_id = f"close_{len(records) // 3 + 1:04d}"

            row = {
                "id": group_id,
                "group": thread,
                "split": split,
                "language": "en",
                "email_type": "correspondence",
                "subject": "Re: Correspondence",
                "ai_subject": "Re: Correspondence",
                "human_body": human_body,
                "replace_text": target,
                "ai_replacement": replacement,
                "ai_body": ai_body,
                "generator": candidate["model_name"],
            }

            try:
                variants = builder.build_variants(row)
            except ValueError:
                continue

            for record in variants:
                record["source_sample_id"] = str(sample_id)
                record["source_author_id"] = str(human_row["author_id"])
                record["subject_origin"] = "constructed_metadata"

                record["generated_spans"] = [
                    value for value in record["generated_spans"]
                    if value["source"] == "body_text"
                ]

            if any(
                clean_text(r["body_text"]) != r["body_text"]
                for r in variants
            ):
                continue

            new_fingerprints = [
                fingerprint(r["body_text"]) for r in variants
            ]

            if any(
                similar(new, old)
                for new in new_fingerprints
                for old in fingerprints
            ):
                continue

            if len({normalized_text(r["body_text"]) for r in variants}) != 3:
                continue

            records.extend(variants)
            fingerprints.extend(new_fingerprints)
            used_threads.add(thread)
            counts[split] += 1
            break

    if dict(counts) != TARGETS:
        raise RuntimeError(
            f"Недостаточно подходящих групп: {dict(counts)}"
        )

    return records


def write_dataset(records: list[dict], output_dir: Path) -> None:
    archive = output_dir.with_suffix(".zip")

    if output_dir.exists() or archive.exists():
        raise FileExistsError(
            "Каталог или архив размеченных писем уже существует."
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(
        prefix="eml-staging-",
        dir=output_dir.parent
    ) as temp:

        stage = Path(temp) / "dataset"
        stage.mkdir()

        for split in TARGETS:
            (stage / split).mkdir()

        builder.OUTPUT_DIR = stage

        for record in records:
            builder.write_eml(record)

        manifest = {
            "source_dataset": DATASET,
            "source_revision": REVISION,
            "source_file": SOURCE_FILE,
            "random_seed": SEED,
            "schema": {
                "label": "human or ai",
                "generation_type": "human, partial or full",
                "generator": "AI model name or null for human",
                "language": "ISO language code",
                "email_type": "type of email",
                "generated_zones": "list of generated zones",
                "generated_spans": "half-open Unicode character intervals in normalized text",
                "subject_origin": "constructed neutral subject; body is the source reply",
            },
            "records": records,
        }

        (stage / "labels.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        fields = [
            "id", "group", "split", "language", "email_type", "label",
            "generation_type", "generator", "source_sample_id",
            "source_author_id", "subject_origin", "eml_path",
            "generated_zones", "generated_spans",
        ]

        with (stage / "labels.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()

            for record in records:
                csv_row = {name: record.get(name) for name in fields}

                for key in ("generated_zones", "generated_spans"):
                    csv_row[key] = json.dumps(
                        csv_row[key], ensure_ascii=False
                    )

                writer.writerow(csv_row)

        packed = Path(temp) / "dataset.zip"

        with ZipFile(packed, "w", compression=ZIP_DEFLATED) as zip_file:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    zip_file.write(path, path.relative_to(stage))

        stage.rename(output_dir)
        packed.rename(archive)

    counts = Counter(record["split"] for record in records)

    print(f"Создано EML: {len(records)}")

    for split in TARGETS:
        print(f"{split}: {counts[split]}")

    print("Архив:", archive)


if __name__ == "__main__":
    write_dataset(build_records(load_source()), OUTPUT_DIR)