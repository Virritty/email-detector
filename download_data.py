import pandas as pd
from datasets import load_dataset

TARGET_PER_CLASS = 20000
RANDOM_STATE = 42


def main():
    dataset = load_dataset("iitolstykh/LLMTrace_classification", split="train")
    df = dataset.to_pandas()

    df = df[["text", "label"]].copy()
    df["label"] = df["label"].map({"human": 0, "ai": 1})
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df["label"] = df["label"].astype(int)

    class_0 = df[df["label"] == 0]
    class_1 = df[df["label"] == 1]

    n_0 = min(TARGET_PER_CLASS, len(class_0))
    n_1 = min(TARGET_PER_CLASS, len(class_1))

    balanced_df = pd.concat([
        class_0.sample(n=n_0, random_state=RANDOM_STATE),
        class_1.sample(n=n_1, random_state=RANDOM_STATE),
    ], ignore_index=True)

    balanced_df = balanced_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    balanced_df.to_csv("train_data.csv", index=False)

    print(f"Сохранено строк: {len(balanced_df)} (класс 0: {n_0}, класс 1: {n_1})")


if __name__ == "__main__":
    main()
