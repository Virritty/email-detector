import json
import numpy as np
from pathlib import Path
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from functools import lru_cache


WINDOW_SIZE = 3

WINDOW_WEIGHT = 0.5

def strongest_window(scores: list[float]) -> float:
    if not scores:
        return 0.0

    width = min(WINDOW_SIZE, len(scores))
    return max(
        sum(scores[start:start + width]) / width
        for start in range(len(scores) - width + 1)
    )

def combine_scores(document_score: float, sentence_scores: list[float]) -> float:
    window_score = strongest_window(sentence_scores)
    return (1 - WINDOW_WEIGHT) * document_score + WINDOW_WEIGHT * window_score


class TextFusionDetector:
    def __init__(self, document_model, sentence_model) -> None:
        from joblib import load
        from training.text import MODEL_PATH, build_features

        self.bundle = load(MODEL_PATH)
        self.threshold = float(self.bundle["threshold"])
        self.document_model = document_model
        self.sentence_model = sentence_model
        self.build_features = build_features

    def score(self, texts: list[str]) -> list[float]:
        if not texts:
            return []

        rows = [{"body_text": text} for text in texts]
        features = self.build_features(
            rows,
            self.bundle["seqxgpt_model"],
            document_model=self.document_model,
            sentence_model=self.sentence_model,
        )
        return self.bundle["fusion"].predict_proba(features)[:, 1].tolist()

@lru_cache(maxsize=1)
def get_text_fusion_detector(document_model, sentence_model) -> TextFusionDetector:
    return TextFusionDetector(document_model, sentence_model)

ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_MODEL = ROOT / "artifacts" / "text_baseline_fpr20" / "model.json"

SENTENCE_MODEL = ROOT / "artifacts" / "span_baseline" / "model.json"


class LinearTextDetector:
    def __init__(self, path: Path) -> None:
        config = json.loads(path.read_text(encoding="utf-8"))
        self.vectorizer = HashingVectorizer(**config["vectorizer"])
        self.coefficients = np.asarray(config["coefficients"], dtype=float)
        self.intercept = float(config["intercept"])
        self.threshold = float(config["threshold"])
        self.max_chars = config.get("max_chars")

    def prepare_text(self, text: str) -> str:
        if self.max_chars is not None and len(text) > self.max_chars:
            half = self.max_chars // 2
            return text[:half] + "\n" + text[-half:]
        return text

    def score(self, texts: list[str]) -> list[float]:
        if not texts:
            return []

        features = self.vectorizer.transform(
            [self.prepare_text(text) for text in texts]
        )
        logits = features @ self.coefficients + self.intercept
        return expit(logits).tolist()
