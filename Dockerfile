# Dockerfile for Email AI Suggested Response System
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

COPY . .

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    ALLOW_OFFLINE_MODE=true \
    EMBEDDING_DEVICE=cpu

EXPOSE 8000

# Bootstrap dataset + index on first start, then serve
CMD ["bash", "-lc", "python app.py --bootstrap && python app.py"]
