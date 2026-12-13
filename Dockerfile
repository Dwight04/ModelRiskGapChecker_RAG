# Container image for the gap-checker API.
#
# What it does:
#   1. Starts from a small Python image.
#   2. Installs CPU-only PyTorch first (sentence-transformers would otherwise pull the
#      multi-GB GPU build), then the rest of requirements.txt.
#   3. Downloads the embedding model at build time, so the container starts fast
#      and does not need internet access to Hugging Face at run time.
#   4. Copies only the code and checklist. No .env, test docs or results, so the API key
#      can never end up inside the image. The key is passed in when the container runs.
#   5. Runs as a non-root user, with a health check on /health.
#
# Build:  docker build -t gapchecker .
# Run:    docker run -p 8000:8000 --env-file .env gapchecker
# Try:    http://127.0.0.1:8000/docs

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache

WORKDIR /app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY gapchecker/ gapchecker/
COPY checklist/ checklist/

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "gapchecker.api:app", "--host", "0.0.0.0", "--port", "8000"]
