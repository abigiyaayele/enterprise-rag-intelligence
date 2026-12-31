FROM python:3.12-slim AS base
RUN pip install --no-cache-dir uv==0.11.32
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PATH="/srv/.venv/bin:$PATH"
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN useradd --create-home --uid 1000 app

# The chat page only talks to the API, so its image leaves out the model libraries.
FROM base AS ui
RUN uv sync --frozen --only-group frontend --no-cache
COPY frontend ./frontend
USER app
EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]

FROM base AS api
RUN uv sync --frozen --no-dev --no-cache
# The folder must belong to the user before a volume is mounted on it.
RUN mkdir -p /home/app/.cache/huggingface && chown -R app /home/app/.cache
COPY app ./app
COPY scripts ./scripts
COPY frontend ./frontend
COPY data/sample_documents ./data/sample_documents
USER app
EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
