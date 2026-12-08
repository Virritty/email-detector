from functools import lru_cache
from PIL import Image
from transformers import pipeline


@lru_cache(maxsize=1)
def get_image_detector():
    print("Загрузка модели для картинок...")
    return pipeline("image-classification", model="Ateeqq/ai-vs-human-image-detector")


def analyze_image(image_path):
    img = None
    try:
        detector = get_image_detector()
        img = Image.open(image_path).convert("RGB")
        results = detector(img)

        ai_prob = None
        human_prob = None

        for res in results:
            label = str(res.get("label", "")).lower()
            score = float(res.get("score", 0.0))
            if "artificial" in label or "ai" in label or "fake" in label:
                ai_prob = score
            elif "human" in label or "real" in label:
                human_prob = score

        if ai_prob is None:
            ai_prob = round(1.0 - human_prob, 4) if human_prob is not None else 0.0

        return {
            "ai_probability": round(ai_prob, 3),
            "is_ai": ai_prob >= 0.5,
        }
    except Exception as e:
        return {"error": str(e), "ai_probability": 0.0, "is_ai": False}
    finally:
        if img is not None:
            img.close()
