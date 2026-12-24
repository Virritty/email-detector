from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "public_text"
OUTPUT_DIR = ROOT / "data" / "public_text_split"

# При совпадении отдаём приоритет ROFT, где есть разметка фрагментов.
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


def main() -> None:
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


if __name__ == "__main__":
    main()