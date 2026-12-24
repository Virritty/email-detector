# Пороги первого эксперимента на синтетической validation.
TEXT_THRESHOLD = 0.728365040461904
IMAGE_THRESHOLD = 0.7636280553132905


def compare_separate_signals(
    text_score: float | None,
    images: list[dict],
    current_verdict: str | None,
) -> dict:
    scored_images = [
        (index, float(image["score"]))
        for index, image in enumerate(images, start=1)
        if image.get("score") is not None
    ]

    if text_score is None or not scored_images:
        return {
            "applicable": False,
            "verdict": current_verdict,
            "changed": False,
        }

    image_index, image_score = max(scored_images, key=lambda item: item[1])
    text_triggered = text_score >= TEXT_THRESHOLD
    image_triggered = image_score >= IMAGE_THRESHOLD
    verdict = "AI-Generated" if text_triggered or image_triggered else "Human-Written"

    return {
        "applicable": True,
        "method": "separate_thresholds",
        "verdict": verdict,
        "previous_verdict": current_verdict,
        "changed": verdict != current_verdict,
        "text": {
            "score": text_score,
            "threshold": TEXT_THRESHOLD,
            "triggered": text_triggered,
        },
        "image": {
            "index": image_index,
            "score": image_score,
            "threshold": IMAGE_THRESHOLD,
            "triggered": image_triggered,
        },
    }
