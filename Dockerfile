# API image (FastAPI + the breakingpoint engine). Used by render.yaml; works on Fly.io too.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY breakingpoint ./breakingpoint
COPY api ./api
COPY examples ./examples
RUN uv sync --frozen --no-dev --extra api

ENV PATH="/app/.venv/bin:$PATH" \
    PORT=8000 \
    PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
