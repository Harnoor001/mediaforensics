# CPU image for the HTTP API. Build:  docker build -t mediaforensics .
# Run (mount the trained head and a Hugging Face cache so CLIP weights download only once):
#   docker run -p 8000:8000 -v ./models:/app/models:ro -v hf-cache:/home/app/.cache/huggingface mediaforensics
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only torch keeps the image small. Use a CUDA base image for GPU serving.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install ".[ml]"

RUN useradd --create-home --uid 10001 app
USER app

ENV MF_IMAGE_HEAD_PATH=/app/models/image_head.npz \
    MF_DATASETS_REGISTRY=/app/configs/datasets.yaml

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "--factory", "mediaforensics.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
