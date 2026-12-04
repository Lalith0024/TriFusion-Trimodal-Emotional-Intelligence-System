# syntax=docker/dockerfile:1
# TriFusion — CPU-only image (Hugging Face Spaces / docker compose).
#   CMD: the full app (web frontend + live API) on $PORT, 7860 = the HF Spaces port.
#   Models (Wav2Vec2, RoBERTa, Whisper tiny) are baked in at build time.

# ── Stage 1: build the virtualenv ────────────────────────────────────────────
FROM python:3.11-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build
COPY requirements.txt .

# 1. torch/torchvision from the CPU index (no multi-GB CUDA libraries).
# 2. Whisper without its GPU-only `triton` dependency (deps listed by hand).
# 3. Everything else; torch is already satisfied so PyPI's CUDA build is not pulled.
# 4. mediapipe drags in the GUI `opencv-contrib-python`; keep exactly one OpenCV
#    (the pinned headless build) so two wheels never fight over the cv2 package.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install --no-deps openai-whisper \
 && pip install more-itertools numba tiktoken tqdm \
 && grep -v '^openai-whisper' requirements.txt > runtime.txt \
 && pip install -r runtime.txt \
 && pip uninstall -y opencv-contrib-python opencv-python opencv-python-headless \
 && pip install --no-deps --force-reinstall "$(grep '^opencv-contrib-python-headless' requirements.txt)" \
 && python -c "import torch, cv2; assert not torch.cuda.is_available(); print(torch.__version__, cv2.__version__)"

# ── Stage 2: slim runtime ────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libsndfile1 ffmpeg \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 1000 app

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    HOME=/home/app \
    HF_HOME=/home/app/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    TORCH_THREADS=2 \
    PORT=7860

WORKDIR /app
COPY --chown=app:app . .
USER app

# Bake the server-side models into the image: no download on the first visit.
RUN PYTHONPATH=. python scripts/download_models.py \
 && python -c "import whisper; whisper.load_model('tiny')"

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '7860'), timeout=4)"

# One worker: sessions and models live in process memory.
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --no-access-log"]
