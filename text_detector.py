from functools import lru_cache
import os
import re
import joblib

MODEL_PATH = "text_detector_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"


@lru_cache(maxsize=1)
def load_text_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            f"Не найдены файлы модели ({MODEL_PATH}, {VECTORIZER_PATH}). "
            "Сначала выполните обучение: docker compose run --rm train"
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    feature_names = vectorizer.get_feature_names_out()
    return model, vectorizer, feature_names


def split_into_sentences(text: str):
    raw_sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw_sentences if s.strip()]


def get_top_ai_words(text: str, top_n: int = 5):
    if not text.strip():
        return []

    model, vectorizer, feature_names = load_text_artifacts()
    vec = vectorizer.transform([text])
    non_zero_indices = vec.nonzero()[1]

    if len(non_zero_indices) == 0:
        return []

    coefs = model.coef_[0]
    word_weights = [(feature_names[i], coefs[i]) for i in non_zero_indices]
    word_weights.sort(key=lambda x: x[1], reverse=True)

    return [word for word, weight in word_weights if weight > 0][:top_n]


def analyze_text(text: str, threshold: float = 0.5):
    if not text or not text.strip():
        return {
            "overall_ai_prob": 0.0,
            "verdict": "Пустой текст",
            "total_sentences": 0,
            "suspicious_sentences_count": 0,
            "sentences": [],
            "top_words": [],
        }

    model, vectorizer, _ = load_text_artifacts()

    sentences = split_into_sentences(text)
    if not sentences:
        sentences = [text.strip()]

    sentence_results = []
    for sentence in sentences:
        vec = vectorizer.transform([sentence])
        prob = float(model.predict_proba(vec)[0][1])
        sentence_results.append({
            "sentence": sentence,
            "ai_probability": round(prob, 3),
            "is_ai": prob >= threshold,
        })

    overall_prob = float(model.predict_proba(vectorizer.transform([text]))[0][1])
    top_words = get_top_ai_words(text) if overall_prob >= threshold else []

    return {
        "overall_ai_prob": round(overall_prob, 3),
        "verdict": "ИИ" if overall_prob >= threshold else "Человек",
        "total_sentences": len(sentence_results),
        "suspicious_sentences_count": sum(1 for s in sentence_results if s["is_ai"]),
        "sentences": sentence_results,
        "top_words": top_words,
    }
