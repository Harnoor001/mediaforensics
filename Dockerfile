# syntax=docker/dockerfile:1.7
# CPU image for the web app and REST API.
#   docker build -t mediaforensics .
#   docker run -p 8000:8000 mediaforensics
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    HF_HOME=/models/hf \
    MF_RUNTIME=torch

RUN useradd --create-home --uid 1000 app && mkdir -p /models/hf && chown -R app /models
WORKDIR /app

# CPU-only PyTorch keeps the image ~4x smaller than the default CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[c2pa]"

# Bake the CLIP ViT-L/14 weights (~1.7 GB) into the image so it runs offline.
# Build with --build-arg PRELOAD_MODEL=0 for a small image that downloads on first start.
ARG PRELOAD_MODEL=1
USER app
RUN if [ "$PRELOAD_MODEL" = "1" ]; then \
      python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/clip-vit-large-patch14', allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors'])"; \
    fi

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "mediaforensics.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
