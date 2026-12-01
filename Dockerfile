FROM python:3.11-slim AS builder

WORKDIR /app

COPY requirements.txt .

RUN pip wheel --no-cache-dir \
    --wheel-dir /app/wheels \
    -r requirements.txt


FROM python:3.11-slim AS runner

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=builder /app/wheels /app/wheels

RUN pip install --no-cache-dir /app/wheels/* \
    && rm -rf /app/wheels

COPY ./src /app/src
COPY ./data /app/data

RUN mkdir -p /app/checkpoints

EXPOSE 8000

CMD ["uvicorn", "src.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--log-config", "src/log_config.yaml"]