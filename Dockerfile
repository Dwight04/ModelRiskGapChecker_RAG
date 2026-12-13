FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch first, otherwise sentence-transformers pulls the multi-GB GPU build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model at build time, so the container starts fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY gapchecker/ ./gapchecker/
COPY checklist/ ./checklist/

EXPOSE 8000

CMD ["uvicorn", "gapchecker.api:app", "--host", "0.0.0.0", "--port", "8000"]
