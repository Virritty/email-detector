from email import policy
from email.message import EmailMessage
import hashlib
import json
from pathlib import Path
import re

from detector.eml_parser import clean_text, parse_eml
from detector.text_segments import segment_email


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "eml_pairs.jsonl"
OUTPUT_DIR = ROOT / "data" / "labeled_eml_corp_001"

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


def write_eml(record: dict) -> None:
    relative_path = Path(record["split"]) / f"{record['id']}.eml"
    path = OUTPUT_DIR / relative_path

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


def main() -> None:
    if OUTPUT_DIR.exists():
        raise SystemExit(
            f"Каталог уже существует: {OUTPUT_DIR}\n"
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

    OUTPUT_DIR.mkdir(parents=True)
    for split in SPLITS:
        (OUTPUT_DIR / split).mkdir()

    for record in records:
        write_eml(record)

    manifest_path = OUTPUT_DIR / "labels.jsonl"
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for record in records:
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Создано EML: {len(records)}")
    for split in sorted(SPLITS):
        count = sum(record["split"] == split for record in records)
        print(f"{split}: {count}")
    print(f"Разметка: {manifest_path}")


if __name__ == "__main__":
    main()