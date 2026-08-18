# CPU-only image. The IndicTrans2 en-indic distilled model (~950MB) is
# downloaded at container startup, gated behind a HuggingFace access
# request - see README for the one-time setup steps.
FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .

# Model is cached here across restarts when this path is a mounted volume.
ENV HF_HOME=/app/hf-cache
ENV MODEL_NAME=ai4bharat/indictrans2-en-indic-dist-200M
ENV CACHE_FILE=/app/cache/translation_cache.json

RUN mkdir -p /app/cache

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]