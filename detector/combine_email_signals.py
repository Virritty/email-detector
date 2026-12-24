from functools import lru_cache
import json
from pathlib import Path


FUSION_REPORT = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "fusion_threshold_metrics.json"
)


@lru_cache(maxsize=1)
def load_combined_threshold() -> float:
    report = json.loads(FUSION_REPORT.read_text(encoding="utf-8"))
    return float(report["methods"]["text_and_image"]["threshold"])

IMAGE_WEIGHT = 0.20


def combine_email_signals(text_score: float | None, images: list[dict]) -> dict:
    scored = [
        (index, image)
        for index, image in enumerate(images, start=1)
        if image.get("score") is not None
    ]

    if not scored:
        return {
            "score": text_score,
            "method": "text_only" if text_score is not None else "unscored",
            "image": None,
        }

    index, image = max(scored, key=lambda pair: pair[1]["score"])
    image_score = float(image["score"])
    image_signal = {
        "index": index,
        "filename": image.get("filename"),
        "score": image_score,
    }

    if text_score is None:
        return {
            "score": image_score,
            "method": "image_only",
            "image": image_signal,
        }

    combined = (1 - IMAGE_WEIGHT) * text_score + IMAGE_WEIGHT * image_score
    threshold = load_combined_threshold()
    verdict = "AI-Generated" if combined >= threshold else "Human-Written"

    return {
        "score": combined,
        "method": "text_and_max_image",
        "threshold": threshold,
        "verdict": verdict,
        "text_weight": 1 - IMAGE_WEIGHT,
        "image_weight": IMAGE_WEIGHT,
        "image": image_signal,
        "change_from_text_score": combined - text_score,
    }
