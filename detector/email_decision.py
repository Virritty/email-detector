DECISION_MODES = ("weighted", "separate")
DEFAULT_DECISION_MODE = "weighted"


def select_email_decision(
    result: dict, mode: str = DEFAULT_DECISION_MODE
) -> dict:
    if mode not in DECISION_MODES:
        raise ValueError(f"Неизвестный режим анализа: {mode}")

    separate = result.get("separate_assessment") or {}
    combined = result.get("combined_assessment") or {}

    if mode == "separate" and separate.get("applicable"):
        return {
            "requested_mode": mode,
            "method": "separate_thresholds",
            "verdict": separate["verdict"],
            "score": None,
            "threshold": None,
            "text": separate["text"],
            "image": separate["image"],
        }

    if mode == "weighted" and combined.get("method") == "text_and_max_image":
        return {
            "requested_mode": mode,
            "method": "text_and_max_image",
            "verdict": combined["verdict"],
            "score": combined["score"],
            "threshold": combined["threshold"],
        }

    if result["document_score"] is None:
        return {
            "requested_mode": mode,
            "method": "unscored",
            "verdict": None,
            "score": None,
            "threshold": None,
        }

    return {
        "requested_mode": mode,
        "method": "text_only",
        "verdict": result["verdict"],
        "score": result["document_score"],
        "threshold": result["document_threshold"],
    }
