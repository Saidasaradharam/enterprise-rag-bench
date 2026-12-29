FROM python:3.12-slim AS builder

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[full]"

FROM python:3.12-slim AS runtime

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY src ./src

ENV PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/tmp/fastembed_cache

RUN mkdir -p /tmp/fastembed_cache && chown -R appuser:appuser /tmp/fastembed_cache /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "rag_bench.api:app", "--host", "0.0.0.0", "--port", "8000"]