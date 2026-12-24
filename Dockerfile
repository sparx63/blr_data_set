# Hardened multi-stage CPU Docker image (Render / HF Spaces, non-root, port ${PORT:-7860})
FROM python:3.11.11-slim AS builder

ARG INSTALL_ML_MODELS=0

WORKDIR /build
COPY requirements.serve.txt requirements.txt ./

RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir -r requirements.serve.txt && \
    if [ "$INSTALL_ML_MODELS" = "1" ]; then \
        /opt/venv/bin/pip install --no-cache-dir -r requirements.txt && \
        /opt/venv/bin/python -c "import torch" ; \
    fi

FROM python:3.11.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=7860 \
    HOST=0.0.0.0 \
    BEYOND_CANOPY_MOCK=0 \
    ENABLE_LIVE_ANALYZE=0 \
    ENABLE_PIPELINE_RUN=0 \
    HF_HOME=/tmp/huggingface \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/.cache

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --from=builder /opt/venv /opt/venv
COPY app ./app
COPY src ./src
COPY configs ./configs
COPY media ./media
COPY data/demo_pack ./data/demo_pack
COPY outputs/*.json outputs/*.jsonl outputs/*.csv outputs/*.html outputs/*.md ./outputs/
COPY outputs/ghost/*.json ./outputs/ghost/
COPY docs/API_CONTRACT.md docs/UNKNOWN_PROOF.md ./docs/
COPY catalog/README.md catalog/
COPY catalog/data/plants_forests/modis_nilgiris ./catalog/data/plants_forests/modis_nilgiris
COPY catalog/data/mixed/open_meteo_nilgiris ./catalog/data/mixed/open_meteo_nilgiris

RUN mkdir -p outputs/narration /tmp/huggingface /tmp/matplotlib /tmp/.cache && \
    chown -R root:root app src configs media data docs catalog && \
    chmod -R a+rX,go-w,u-w app src configs media data docs catalog && \
    chown -R user:user /home/user/app/outputs /tmp/huggingface /tmp/matplotlib /tmp/.cache

USER user
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/api/health', timeout=4)"

CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
