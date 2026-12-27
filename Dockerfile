FROM python:3.12-slim AS dependencies
WORKDIR /app
RUN pip install --no-cache-dir uv==0.14.0
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project --no-cache

FROM dependencies AS model_files
COPY cuneiform/checkpoints.py cuneiform/checkpoints.py
COPY scripts/prepare_compvis.py scripts/prepare_compvis.py
COPY artifacts artifacts
RUN .venv/bin/python -m scripts.prepare_compvis

FROM python:3.12-slim
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
RUN useradd --uid 10001 --create-home appuser
COPY --from=dependencies /app/.venv .venv
COPY cuneiform cuneiform
COPY --from=model_files /app/artifacts artifacts
COPY alembic.ini .
COPY migrations migrations
USER appuser
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn cuneiform.main:app --host 0.0.0.0 --port 8000"]
