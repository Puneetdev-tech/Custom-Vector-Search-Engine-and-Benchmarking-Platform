FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install build metadata and dependencies first for layer caching
COPY pyproject.toml README.md ./
COPY engine/ engine/
COPY data/ data/
COPY benchmark/ benchmark/
COPY api/ api/
COPY ui/ ui/
COPY scripts/ scripts/

RUN pip install --upgrade pip && pip install ".[ml]"

RUN mkdir -p results datasets/sift datasets/glove

EXPOSE 8000 8501

# Default entrypoint runs the FastAPI backend; override CMD for Streamlit UI:
#   docker run -p 8501:8501 <image> streamlit run ui/app.py --server.address 0.0.0.0
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
