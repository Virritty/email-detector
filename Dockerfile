FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt \
    fastapi==0.168.1 uvicorn==0.58.0 python-multipart==0.0.35
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0+cpu torchvision==0.29.2+cpu
RUN python -m pip check
RUN python -c "from torchvision.models import MobileNet_V3_Small_Weights; MobileNet_V3_Small_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)"

RUN useradd --create-home --uid 10001 app \
    && install -d -o app -g app /app/data

COPY main.py ./
COPY detector/ detector/
COPY training/ training/
COPY web/ web/
COPY artifacts/text_baseline_fpr20/model.json artifacts/text_baseline_fpr20/model.json
COPY artifacts/span_baseline/model.json artifacts/span_baseline/model.json
COPY artifacts/text_fusion/model.joblib artifacts/text_fusion/model.joblib
COPY artifacts/image_baseline/model.json artifacts/image_baseline/model.json
COPY artifacts/fusion_threshold_metrics.json artifacts/fusion_threshold_metrics.json

USER app
EXPOSE 8000

CMD ["python", "main.py", "web"]