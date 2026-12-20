FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    EMBEDDING_BACKEND=fastembed \
    EMBEDDING_MODEL_NAME=BAAI/bge-small-en-v1.5

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY my_dialogue_app/ ./my_dialogue_app/
COPY Experiments/ ./Experiments/

EXPOSE 7860

CMD ["sh", "-c", "uvicorn my_dialogue_app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
