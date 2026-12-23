from email import policy
from email.message import EmailMessage
import hashlib
import json
import re
import csv
import pyarrow.parquet as pq
from pathlib import Path
from detector.parser import clean_text, parse_eml, segment_email
from collections import Counter, defaultdict
from random import Random
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
from huggingface_hub import hf_hub_download
from training.data import normalized_text


ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = ROOT / "data" / "eml_pairs.jsonl"

CORP_OUTPUT_DIR = ROOT / "data" / "labeled_eml_corp_001"

SPLITS = {"train", "validation", "test"}

SAFE_ID = re.compile(r"[a-zA-Z0-9_-]+")

def required_text(row: dict, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Поле {key!r} должно содержать текст.")
    return value

def span(source: str, start: int, end: int) -> dict:
    return {"source": source, "start": start, "end": end}

def build_variants(row: dict) -> list[dict]:
    seed_id = required_text(row, "id")
    group = required_text(row, "group").strip()
    split = required_text(row, "split")
    language = required_text(row, "language")

    if SAFE_ID.fullmatch(seed_id) is None:
        raise ValueError(f"Недопустимый id: {seed_id!r}")
    if split not in SPLITS:
        raise ValueError(f"Недопустимый split: {split!r}")
    if language not in {"ru", "en"}:
        raise ValueError("language должен быть ru или en.")

    subject = required_text(row, "subject").strip()
    ai_subject = required_text(row, "ai_subject").strip()
    if any(char in text for text in (subject, ai_subject) for char in "\r\n"):
        raise ValueError("Тема письма должна быть одной строкой.")

    human_body = clean_text(required_text(row, "human_body"))
    target = clean_text(required_text(row, "replace_text"))
    replacement = clean_text(required_text(row, "ai_replacement"))
    ai_body = clean_text(required_text(row, "ai_body"))

    if not all((human_body, target, replacement, ai_body)):
        raise ValueError("После нормализации одно из текстовых полей оказалось пустым.")
    if replacement == target or ai_body == human_body:
        raise ValueError("ИИ-вариант совпадает с исходным текстом.")

    start = human_body.find(target)
    if start == -1 or human_body.find(target, start + 1) != -1:
        raise ValueError("replace_text должен встречаться в human_body ровно один раз.")
    if target == human_body:
        raise ValueError("Для частичной правки оставь часть исходного тела письма.")

    partial_body = (
        human_body[:start] + replacement + human_body[start + len(target):]
    )
    common = {
        "seed_id": seed_id,
        "group": group,
        "split": split,
        "language": language,
        "email_type": required_text(row, "email_type").strip(),
    }
    generator = required_text(row, "generator").strip()

    return [
        {
            **common,
            "id": f"{seed_id}_human",
            "subject": subject,
            "body_text": human_body,
            "label": "human",
            "generation_type": "human",
            "generator": None,
            "generated_spans": [],
        },
        {
            **common,
            "id": f"{seed_id}_partial",
            "subject": subject,
            "body_text": partial_body,
            "label": "ai",
            "generation_type": "partial",
            "generator": generator,
            "generated_spans": [
                span("body_text", start, start + len(replacement))
            ],
        },
        {
            **common,
            "id": f"{seed_id}_full",
            "subject": ai_subject,
            "body_text": ai_body,
            "label": "ai",
            "generation_type": "full",
            "generator": generator,
            "generated_spans": [
                span("subject", 0, len(ai_subject)),
                span("body_text", 0, len(ai_body)),
            ],
        },
    ]

def write_eml(record: dict, output_dir: Path = CORP_OUTPUT_DIR) -> None:
    relative_path = Path(record["split"]) / f"{record['id']}.eml"
    path = output_dir / relative_path

    message = EmailMessage(policy=policy.SMTP)
    message["From"] = "Dataset <dataset@example.invalid>"
    message["To"] = "Recipient <recipient@example.invalid>"
    message["Subject"] = record["subject"]
    message.set_content(record["body_text"], charset="utf-8")
    path.write_bytes(message.as_bytes())

    parsed = parse_eml(path)
    if parsed.subject != record["subject"] or parsed.body_text != record["body_text"]:
        raise ValueError(f"{path.name}: текст изменился после чтения EML.")

    segments = segment_email(parsed.subject, parsed.body_text)
    generated_zones = []
    for zone in segments.zones:
        for interval in record["generated_spans"]:
            if (
                zone.source == interval["source"]
                and max(zone.start, interval["start"]) < min(zone.end, interval["end"])
            ):
                generated_zones.append(zone.kind)
                break

    record["eml_path"] = relative_path.as_posix()
    record["generated_zones"] = list(dict.fromkeys(generated_zones))

def build_labeled() -> None:
    if CORP_OUTPUT_DIR.exists():
        raise SystemExit(
            f"Каталог уже существует: {CORP_OUTPUT_DIR}\n"
            "Для нового прогона укажи другой OUTPUT_DIR."
        )

    records = []
    ids = set()
    group_splits = {}
    text_splits = {}
    text_labels = {}

    with INPUT_PATH.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, start=1):
            if not line.strip():
                continue

            try:
                variants = build_variants(json.loads(line))
                for record in variants:
                    record_id = record["id"]
                    if record_id in ids:
                        raise ValueError(f"Повтор id: {record_id}")
                    ids.add(record_id)

                    split = record["split"]
                    group = record["group"]
                    if group_splits.setdefault(group, split) != split:
                        raise ValueError(f"Группа {group!r} попала в разные сплиты.")

                    normalized = " ".join(record["body_text"].casefold().split())
                    text_key = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                    if text_splits.setdefault(text_key, split) != split:
                        raise ValueError("Одинаковое тело письма найдено в разных сплитах.")
                    if text_labels.setdefault(text_key, record["label"]) != record["label"]:
                        raise ValueError("Одинаковое тело письма имеет разные метки.")

                    records.append(record)
            except ValueError as error:
                raise SystemExit(f"{INPUT_PATH.name}, строка {number}: {error}") from error

    if not records:
        raise SystemExit("Во входном файле нет записей.")

    CORP_OUTPUT_DIR.mkdir(parents=True)
    for split in SPLITS:
        (CORP_OUTPUT_DIR / split).mkdir()

    for record in records:
        write_eml(record)

    manifest_path = CORP_OUTPUT_DIR / "labels.jsonl"
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for record in records:
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Создано EML: {len(records)}")
    for split in sorted(SPLITS):
        count = sum(record["split"] == split for record in records)
        print(f"{split}: {count}")
    print(f"Разметка: {manifest_path}")


DATASET = "shossan/CloseShell_2"

REVISION = "8ee89717d04f5789516a8adf3b232422548095e2"

SOURCE_FILE = "data/unseen_author_test.parquet"

CLOSESHELL_OUTPUT_DIR = ROOT / "data" / "labeled_eml_closeshell"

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
                variants = build_variants(row)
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


        for record in records:
            write_eml(record, stage)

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

def prepare_labeled() -> None:
    write_dataset(build_records(load_source()), CLOSESHELL_OUTPUT_DIR)
