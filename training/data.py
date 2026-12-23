import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from itertools import islice
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi
from detector.parser import clean_text
from contextlib import ExitStack


DATASETS = {
    "llmtrace": "iitolstykh/LLMTrace_classification",
    "roft": "liamdugan/roft",
    "seqxgpt": "TheItCrOw/SeqXGPT",
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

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

def import_datasets() -> None:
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


ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "public_text"

OUTPUT_DIR = ROOT / "data" / "public_text_split"

INPUT_FILES = ("roft.jsonl", "llmtrace.jsonl", "seqxgpt.jsonl")

SPLITS = ("train", "validation", "test")

SEED = 42

PREFIX_WORDS = 32

WORD_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)

class Groups:
    """Объединяет группы, если обнаружена связь между их записями."""

    def __init__(self) -> None:
        self.parents: dict[str, str] = {}

    def find(self, key: str) -> str:
        root = key
        while self.parents[root] != root:
            root = self.parents[root]

        while self.parents[key] != key:
            parent = self.parents[key]
            self.parents[key] = root
            key = parent

        return root

    def add(self, key: str) -> None:
        self.parents.setdefault(key, key)

    def merge(self, first: str, second: str) -> None:
        first_root = self.find(first)
        second_root = self.find(second)

        if first_root != second_root:
            smaller, larger = sorted((first_root, second_root))
            self.parents[larger] = smaller

def digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()

def normalized_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())

def shared_prefix(text: str) -> bytes | None:
    words = []
    for match in WORD_PATTERN.finditer(text):
        words.append(match.group())
        if len(words) == PREFIX_WORDS:
            return digest(" ".join(words))
    return None

def read_records():
    for filename in INPUT_FILES:
        path = INPUT_DIR / filename
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue

                row = json.loads(line)
                if (
                    not row.get("group")
                    or not row.get("body_text")
                    or row.get("label") not in {"human", "ai"}
                ):
                    raise ValueError(f"{filename}:{line_number}: неполная запись")

                yield row

def choose_split(group: str) -> str:
    number = int.from_bytes(digest(f"{SEED}:{group}")[:8], "big") % 100
    if number < 80:
        return "train"
    if number < 90:
        return "validation"
    return "test"

def build_groups() -> tuple[Groups, set[bytes], int]:
    groups = Groups()
    text_owners: dict[bytes, tuple[str, str]] = {}
    prefix_owners: dict[bytes, str] = {}
    conflicts: set[bytes] = set()
    total = 0

    for row in read_records():
        total += 1
        group = row["group"]
        groups.add(group)

        text = normalized_text(row["body_text"])
        key = digest(text)
        owner_group, owner_label = text_owners.setdefault(
            key, (group, row["label"])
        )
        groups.merge(group, owner_group)
        if owner_label != row["label"]:
            conflicts.add(key)

        prefix = shared_prefix(text)
        if prefix is not None:
            prefix_owner = prefix_owners.setdefault(prefix, group)
            groups.merge(group, prefix_owner)

    return groups, conflicts, total

def split_datasets() -> None:
    for filename in INPUT_FILES:
        if not (INPUT_DIR / filename).is_file():
            raise SystemExit(f"Не найден файл полного импорта: {INPUT_DIR / filename}")

    if OUTPUT_DIR.exists():
        raise SystemExit(
            f"Каталог уже существует: {OUTPUT_DIR}\n"
            "Для нового прогона укажи другой OUTPUT_DIR."
        )

    print("Ищу связанные группы и дубликаты...", flush=True)
    groups, conflicts, total = build_groups()
    print(f"Прочитано записей: {total}. Записываю выборки...", flush=True)

    OUTPUT_DIR.mkdir(parents=True)
    seen: set[bytes] = set()
    component_splits: dict[str, str] = {}
    counts = {split: Counter() for split in SPLITS}
    by_source = {split: Counter() for split in SPLITS}
    conflict_rows = 0
    duplicate_rows = 0

    with ExitStack() as stack:
        outputs = {
            split: stack.enter_context(
                (OUTPUT_DIR / f"{split}.jsonl").open("w", encoding="utf-8")
            )
            for split in SPLITS
        }

        for row in read_records():
            key = digest(normalized_text(row["body_text"]))
            if key in conflicts:
                conflict_rows += 1
                continue
            if key in seen:
                duplicate_rows += 1
                continue
            seen.add(key)

            component = groups.find(row["group"])
            if component not in component_splits:
                component_splits[component] = choose_split(component)
            split = component_splits[component]

            row["split"] = split
            row["split_group"] = component
            outputs[split].write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[split][row["label"]] += 1
            by_source[split][row["dataset"]] += 1

    report = {
        "seed": SEED,
        "prefix_words": PREFIX_WORDS,
        "input_rows": total,
        "excluded_conflicting_rows": conflict_rows,
        "removed_duplicate_rows": duplicate_rows,
        "groups_by_split": dict(Counter(component_splits.values())),
        "splits": {
            split: {
                "total": sum(counts[split].values()),
                "human": counts[split]["human"],
                "ai": counts[split]["ai"],
                "by_source": dict(by_source[split]),
            }
            for split in SPLITS
        },
    }

    report_path = OUTPUT_DIR / "split_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for split in SPLITS:
        stats = report["splits"][split]
        print(
            f"{split}: {stats['total']} "
            f"(human {stats['human']}, ai {stats['ai']})"
        )

    print(f"Удалено повторов: {duplicate_rows}")
    print(f"Исключено строк с противоречивой разметкой: {conflict_rows}")
    print(f"Отчёт: {report_path}")

    if any(not counts[split][label] for split in SPLITS for label in ("human", "ai")):
        raise SystemExit("В одной из выборок отсутствует класс human или ai.")
