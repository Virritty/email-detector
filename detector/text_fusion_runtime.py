from functools import lru_cache


class TextFusionDetector:
    def __init__(self, document_model, sentence_model) -> None:
        from joblib import load
        from training.train_text_fusion import MODEL_PATH, build_features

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
