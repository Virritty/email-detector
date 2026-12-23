from base64 import b64encode
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from detector.text import get_text_fusion_detector, DOCUMENT_MODEL, SENTENCE_MODEL, LinearTextDetector
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageFilter, ImageOps
from scipy.special import expit
from typing import Literal
from detector.analyzer import select_email_decision, analyze_email, explain_final_decision
from detector.parser import parse_eml
from detector.llm import analyze_local
from detector.image import ImageDetector
import logging
import os
import uvicorn


ROOT = Path(__file__).resolve().parent.parent

MAX_UPLOAD_BYTES = 25 * 1024 * 1024

MAX_TEXT_FRAGMENTS = 12

PREVIEW_SIZE = (640, 640)

MIN_IMAGE_DROP = 0.02

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.document_model = LinearTextDetector(DOCUMENT_MODEL)
    app.state.sentence_model = LinearTextDetector(SENTENCE_MODEL)
    app.state.image_detector = ImageDetector()
    yield

app = FastAPI(title="Анализ происхождения письма", lifespan=lifespan)

def explain_document(result: dict, model: LinearTextDetector) -> dict:
    score = result["document_score"]
    if score is None:
        return {"tested_count": 0, "effects": []}

    body = result["body_text"]
    candidates = sorted(
        (
            item for item in result["sentences"]
            if item["source"] == "body_text"
        ),
        key=lambda item: item["score"],
        reverse=True,
    )[:MAX_TEXT_FRAGMENTS]

    tested = []
    masked_texts = []

    for item in candidates:
        start, end = item["start"], item["end"]
        if not 0 <= start < end <= len(body):
            continue

        masked = body[:start] + " " * (end - start) + body[end:]
        if masked.strip():
            tested.append(item)
            masked_texts.append(masked)

    effects = []
    for item, masked_score in zip(
        tested, model.score(masked_texts), strict=True
    ):
        drop = score - masked_score
        if drop >= 0.001:
            effects.append({
                "source": item["source"],
                "start": item["start"],
                "end": item["end"],
                "text": item["text"],
                "score_without_fragment": masked_score,
                "drop": drop,
            })

    effects.sort(key=lambda item: item["drop"], reverse=True)
    return {"tested_count": len(tested), "effects": effects[:3]}

def make_preview(image: Image.Image) -> str:
    thumbnail = image.copy()
    thumbnail.thumbnail(PREVIEW_SIZE)

    buffer = BytesIO()
    thumbnail.save(buffer, format="JPEG", quality=82)
    encoded = b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"

def image_variants(image: Image.Image) -> list[tuple[str, Image.Image]]:
    width, height = image.size
    radius = max(1.0, min(width, height) / 120)
    variants = [
        ("Перевод в оттенки серого", ImageOps.grayscale(image).convert("RGB")),
        ("Смягчение мелких деталей", image.filter(ImageFilter.GaussianBlur(radius))),
    ]

    left = width // 10
    top = height // 10
    if left and top:
        variants.append((
            "Обрезка краёв",
            image.crop((left, top, width - left, height - top)),
        ))

    return variants

def enrich_image(item: dict, raw_data: bytes, detector: ImageDetector) -> None:
    item["preview"] = None
    item["visual_checks"] = []

    try:
        with Image.open(BytesIO(raw_data)) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return

    item["preview"] = make_preview(image)
    original_score = item.get("score")
    if original_score is None:
        return

    variants = image_variants(image)
    tensors = [detector.encoder.transform(image) for _, image in variants]
    features = detector.encoder.encode_batch(tensors)
    scores = expit(features @ detector.coefficients + detector.intercept)

    for (name, _), score in zip(variants, scores, strict=True):
        changed_score = float(score)
        drop = original_score - changed_score
        item["visual_checks"].append({
            "name": name,
            "score_after": changed_score,
            "drop": drop,
            "notable_drop": drop >= MIN_IMAGE_DROP,
        })

    item["visual_checks"].sort(key=lambda check: check["drop"], reverse=True)

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "web" / "index.html", media_type="text/html")

@app.post("/api/analyze")
def analyze(
    request: Request,
    file: UploadFile,
    decision_mode: Literal["weighted", "separate"] = Form("weighted"),
    use_local_llm: bool = Form(False),
):
    filename = Path((file.filename or "").replace("\\", "/")).name
    if Path(filename).suffix.lower() != ".eml":
        raise HTTPException(400, "Выберите файл с расширением .eml.")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "Файл пустой.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Файл превышает лимит 25 МиБ.")

    state = request.app.state
    with TemporaryDirectory() as folder:
        path = Path(folder) / "upload.eml"
        path.write_bytes(data)
        try:
            result = analyze_email(
                path,
                state.document_model,
                state.sentence_model,
                state.image_detector,
            )

            if result["images"]:
                email = parse_eml(path)
                for item, attachment in zip(
                    result["images"], email.images, strict=True
                ):
                    enrich_image(item, attachment.data, state.image_detector)
        except ValueError as error:
            raise HTTPException(422, "Не удалось обработать EML.") from error

    result["filename"] = filename
    explanation_model = state.document_model
    if result["method"] == "text_fusion":
        explanation_model = get_text_fusion_detector(
            state.document_model, state.sentence_model
        )
    result["document_explanation"] = explain_document(result, explanation_model)
    decision = select_email_decision(result, decision_mode)
    result["final_decision"] = {
        **decision,
        "explanation": explain_final_decision(result, decision),
    }
    result["local_llm"] = (
        analyze_local(result["subject"], result["body_text"])
        if use_local_llm else None
    )
    return result


class PublicUrlFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if str(record.msg).startswith("Uvicorn running on "):
            public_url = os.environ.get(
                "APP_PUBLIC_URL", "http://127.0.0.1:8001"
            )
            record.msg = "Открой приложение: %s"
            record.args = (public_url,)
            record.__dict__.pop("color_message", None)
        return True

def run_web() -> None:
    config = uvicorn.Config("web.app:app", host="0.0.0.0", port=8000)
    logging.getLogger("uvicorn.error").addFilter(PublicUrlFilter())
    uvicorn.Server(config).run()
