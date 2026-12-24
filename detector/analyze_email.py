import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer

from detector.combine_email_signals import combine_email_signals
from detector.email_decision import DECISION_MODES, DEFAULT_DECISION_MODE, select_email_decision
from detector.eml_evidence import collect_eml_evidence
from detector.eml_parser import parse_eml
from detector.image_detector import ImageDetector
from detector.mime_comparison import compare_mime_parts
from detector.mixed_text_score import combine_scores
from detector.separate_signal_verdict import compare_separate_signals
from detector.text_fusion_runtime import get_text_fusion_detector
from detector.text_segments import segment_email


ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_MODEL = ROOT / "artifacts" / "text_baseline_fpr20" / "model.json"
SENTENCE_MODEL = ROOT / "artifacts" / "span_baseline" / "model.json"

ZONE_NAMES = {
    "subject": "тема",
    "greeting": "приветствие",
    "body": "основной текст",
    "signature": "подпись",
    "quote": "цитата",
}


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


def analyze_email(
    path: Path,
    document_model: LinearTextDetector,
    sentence_model: LinearTextDetector,
    image_detector: ImageDetector,
) -> dict:
    email = parse_eml(path)
    segments = segment_email(email.subject, email.body_text)

    images = [image_detector.analyze(image) for image in email.images]
    document_method = "text_baseline"
    if email.body_text and not any(image["score"] is not None for image in images):
        document_model = get_text_fusion_detector(document_model, sentence_model)
        document_method = "text_fusion"

    document_score = None
    verdict = None
    if email.body_text:
        document_score = document_model.score([email.body_text])[0]
        verdict = (
            "AI-Generated"
            if document_score >= document_model.threshold
            else "Human-Written"
        )

    sentence_scores = sentence_model.score(
        [sentence.text for sentence in segments.sentences]
    )
    sentences = [
        {
            **asdict(sentence),
            "score": score,
            "flagged": score >= sentence_model.threshold,
        }
        for sentence, score in zip(
            segments.sentences, sentence_scores, strict=True
        )
    ]

    body_sentence_scores = [
        sentence["score"]
        for sentence in sentences
        if sentence["source"] == "body_text"
    ]
    mixed_score = None
    if document_score is not None and body_sentence_scores:
        mixed_score = combine_scores(document_score, body_sentence_scores)

    zones = []
    for zone in segments.zones:
        members = [
            sentence
            for sentence in sentences
            if sentence["source"] == zone.source
            and zone.start <= sentence["start"]
            and sentence["end"] <= zone.end
        ]
        total_chars = sum(item["end"] - item["start"] for item in members)
        weighted_score = sum(
            item["score"] * (item["end"] - item["start"]) for item in members
        )
        zones.append(
            {
                **asdict(zone),
                "score": weighted_score / total_chars if total_chars else None,
                "flagged_sentences": sum(item["flagged"] for item in members),
            }
        )

    flagged_spans = [sentence for sentence in sentences if sentence["flagged"]]
    combined = combine_email_signals(document_score, images)
    current_verdict = combined.get("verdict") or verdict
    separate_assessment = compare_separate_signals(
        document_score, images, current_verdict
    )

    if document_score is None:
        explanation = "В письме нет основного текста для документной оценки."
    else:
        explanation = (
            f"Индекс по тексту {document_score:.3f}, "
            f"порог {document_model.threshold:.3f}, вердикт {verdict}."
        )

    flagged_zones = dict.fromkeys(
        zone["kind"] for zone in zones if zone["flagged_sentences"]
    )
    if flagged_zones:
        names = ", ".join(ZONE_NAMES.get(kind, kind) for kind in flagged_zones)
        explanation += (
            f" Выделено предложений: {len(flagged_spans)}. Зоны: {names}."
        )

    if images:
        scored_images = sum(image["score"] is not None for image in images)
        flagged_images = sum(image["flagged"] is True for image in images)
        explanation += (
            f" Оценено изображений: {scored_images} из {len(images)}."
            f" Достигли порога детектора: {flagged_images}."
        )

    return {
        "filename": path.name,
        "subject": email.subject,
        "sender": email.sender,
        "body_text": email.body_text,
        "technical_evidence": collect_eml_evidence(email),
        "method": document_method,
        "document_score": document_score,
        "mime_comparison": compare_mime_parts(
            email, document_model, document_score
        ),
        "combined_assessment": combined,
        "separate_assessment": separate_assessment,
        "mixed_text_score": mixed_score,
        "verdict": verdict,
        "document_threshold": document_model.threshold,
        "sentence_threshold": sentence_model.threshold,
        "zones": zones,
        "sentences": sentences,
        "flagged_spans": flagged_spans,
        "images": images,
        "explanation": explanation,
    }


def explain_final_decision(result: dict, decision: dict) -> str:
    method = decision["method"]

    if method == "text_and_max_image":
        combined = result["combined_assessment"]
        image = combined["image"]
        explanation = (
            f"В общем индексе учтены текст ({result['document_score']:.3f}, "
            f"вес {combined['text_weight']:.0%}) и изображение №{image['index']} "
            f"({image['score']:.3f}, вес {combined['image_weight']:.0%})."
        )
    elif method == "separate_thresholds":
        text = decision["text"]
        image = decision["image"]
        explanation = (
            f"Текст: {text['score']:.3f} при пороге {text['threshold']:.3f}. "
            f"Изображение №{image['index']}: {image['score']:.3f} "
            f"при пороге {image['threshold']:.3f}. "
            "Вердикт ИИ ставится, когда хотя бы одна оценка достигает своего порога."
        )
    elif method == "text_only":
        explanation = "Итоговый индекс рассчитан по тексту письма."
    elif result["combined_assessment"]["method"] == "image_only":
        explanation = (
            "Изображение оценено отдельно. Для текущего правила "
            "итогового вердикта нужен текст письма."
        )
    else:
        explanation = "В письме нет текста для документной оценки."

    zones = list(dict.fromkeys(
        ZONE_NAMES.get(zone["kind"], zone["kind"])
        for zone in result["zones"]
        if zone["flagged_sentences"]
    ))
    if zones:
        explanation += " Зоны с выделенными предложениями — " + ", ".join(zones) + "."

    if result["technical_evidence"]["review_recommended"]:
        explanation += " Требуется проверка — найден структурированный промпт."
    if result["mime_comparison"]["verdict_disagreement"]:
        explanation += " Требуется проверка — текстовая и HTML-части дали разные решения."

    return explanation


def main() -> None:
    parser = argparse.ArgumentParser(description="Анализ одного письма EML")
    parser.add_argument("eml", type=Path)
    parser.add_argument("--output", type=Path, help="Сохранить полный результат в JSON.")
    parser.add_argument(
        "--decision-mode",
        choices=DECISION_MODES,
        default=DEFAULT_DECISION_MODE,
    )
    args = parser.parse_args()

    for path in (args.eml, DOCUMENT_MODEL, SENTENCE_MODEL):
        if not path.is_file():
            parser.error(f"Файл не найден: {path}")

    if args.output is not None and args.output.resolve() == args.eml.resolve():
        parser.error("Укажи для отчёта отдельный файл, чтобы сохранить исходное письмо.")

    result = analyze_email(
        args.eml,
        LinearTextDetector(DOCUMENT_MODEL),
        LinearTextDetector(SENTENCE_MODEL),
        ImageDetector(),
    )
    decision = select_email_decision(result, args.decision_mode)
    explanation = explain_final_decision(result, decision)
    result["final_decision"] = {**decision, "explanation": explanation}

    if decision["score"] is not None:
        print(
            f"Итоговый индекс — {decision['score']:.3f}. "
            f"Порог — {decision['threshold']:.3f}."
        )
    elif decision["method"] == "separate_thresholds":
        print("Экспериментальный режим использует отдельные оценки текста и изображения.")
    else:
        print("Итоговый индекс недоступен.")

    verdict = decision["verdict"] or "Оценка недоступна"
    print(f"Итоговый вердикт — {verdict}.")
    print(explanation)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"JSON сохранён в {args.output}")


if __name__ == "__main__":
    main()
