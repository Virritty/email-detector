import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

from detector.eml_parser import clean_text


DATASETS = {
    "llmtrace": "iitolstykh/LLMTrace_classification",
    "roft": "liamdugan/roft",
    "seqxgpt": "TheItCrOw/SeqXGPT",
}

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def text_value(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_record(
    source: str,
    text: str,
    label: str,
    language: str,
    group: str,
    generator: str = "",
    generated_spans: list[dict] | None = None,
) -> dict:
    key = text_hash(text)
    return {
        "id": f"{source}:{key}",
        "dataset": source,
        "source_split": "train",
        "duplicate_group": key,
        "group": group,
        "language": language,
        "label": label,
        "generator": generator or None,
        "subject": "",
        "body_text": text,
        "generated_spans": generated_spans,
    }


def convert_document(source: str, row: dict) -> dict | None:
    text = clean_text(text_value(row.get("text")))
    label = text_value(row.get("label")).lower()
    language = text_value(row.get("lang")).lower().split("-")[0]

    if not text or label not in {"human", "ai"} or language not in {"ru", "en"}:
        return None

    if source == "llmtrace":
        group = text_value(row.get("topic_id"))
        generator = text_value(row.get("model"))
    else:
        if row.get("type") != "fulltext":
            return None
        group = ""
        generator = text_value(row.get("agent"))

    return make_record(
        source=source,
        text=text,
        label=label,
        language=language,
        group=f"{source}:{group or text_hash(text)}",
        generator=generator if label == "ai" else "",
    )


def roft_sentences(value) -> list[str]:
    parts = [clean_text(part) for part in text_value(value).split("_SEP_")]
    return [part for part in parts if part]


def convert_roft(row: dict) -> dict | None:
    prompt = roft_sentences(row.get("prompt_body"))
    continuation = roft_sentences(row.get("gen_body"))
    model = text_value(row.get("model"))
    boundary = row.get("true_boundary_index")

    if not prompt or not model or not isinstance(boundary, int):
        return None

    if model.lower() == "human":
        text = "\n".join((prompt + continuation)[:10])
        label = "human"
        spans = []
    else:
        # Берём только те примеры, где индекс последнего человеческого
        # предложения совпадает с концом сохранённого начала.
        if boundary != len(prompt) - 1 or not continuation or boundary >= 9:
            return None

        human_text = "\n".join(prompt)
        machine_text = "\n".join(continuation[:10 - len(prompt)])
        text = human_text + "\n" + machine_text
        label = "ai"
        spans = [
            {"source": "body_text", "start": len(human_text) + 1, "end": len(text)}
        ]

    prompt_id = row.get("prompt")
    if prompt_id is None:
        prompt_id = text_hash("\n".join(prompt))

    return make_record(
        source="roft",
        text=text,
        label=label,
        language="en",
        group=f"roft:prompt:{prompt_id}",
        generator=model if label == "ai" else "",
        generated_spans=spans,
    )


def export_dataset(
    name: str, repo_id: str, revision: str, output_dir: Path, limit: int | None
) -> dict:
    print(f"Читаю {repo_id}...", flush=True)
    rows = load_dataset(repo_id, split="train", revision=revision, streaming=True)
    if limit is not None:
        rows = islice(rows, limit)

    counts = Counter()
    seen = set()
    destination = output_dir / f"{name}.jsonl"
    temporary_file = destination.with_suffix(".jsonl.part")

    with temporary_file.open("w", encoding="utf-8") as output:
        for row in rows:
            counts["read"] += 1
            record = convert_roft(row) if name == "roft" else convert_document(name, row)

            if record is None:
                counts["skipped"] += 1
                continue

            key = (record["duplicate_group"], record["label"])
            if key in seen:
                counts["duplicates"] += 1
                continue

            seen.add(key)
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts["written"] += 1
            counts[record["label"]] += 1

    if not counts["written"]:
        raise SystemExit(f"{name}: не записано ни одной строки. Проверим схему источника.")

    temporary_file.replace(destination)
    print(
        f"{name}: прочитано {counts['read']}, записано {counts['written']} "
        f"(human {counts['human']}, ai {counts['ai']}), "
        f"дубликатов {counts['duplicates']}, пропущено {counts['skipped']}",
        flush=True,
    )

    return {"repository": repo_id, "revision": revision, "counts": dict(counts)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Импорт текстовых датасетов")
    parser.add_argument("--limit", type=int, help="Сколько строк прочитать из каждого набора")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным числом")

    output_dir = DATA_DIR / ("public_text_preview" if args.limit else "public_text")
    output_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    manifest = {"limit": args.limit, "datasets": {}}

    for name, repo_id in DATASETS.items():
        revision = api.dataset_info(repo_id).sha
        if not revision:
            raise SystemExit(f"Не удалось определить версию {repo_id}")

        manifest["datasets"][name] = export_dataset(
            name, repo_id, revision, output_dir, args.limit
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Готово: {output_dir}")


if __name__ == "__main__":
    main()