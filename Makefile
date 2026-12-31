.PHONY: setup db models api ui samples demo test test-unit test-e2e lint format \
        reset-index sample-documents

LLM ?= qwen3.5:2b

setup:            ## Install everything, including the development tools
	uv sync

db:               ## Start PostgreSQL with pgvector
	docker compose up -d --wait db

models:           ## Start the local language model server and download the model
	docker compose up -d --wait ollama
	docker compose exec ollama ollama pull $(LLM)

api:              ## Start the API on http://localhost:8000
	uv run uvicorn app.api.main:app --port 8000

ui:               ## Start the chat page on http://localhost:8501
	uv run streamlit run frontend/app.py

samples:          ## Upload the sample documents to the running API
	uv run python -m scripts.load_samples

demo:             ## Start everything in Docker and load the sample documents
	docker compose up -d --build --wait api ui
	docker compose exec api python -m scripts.load_samples
	@echo "Open http://localhost:8501"

test:             ## Fast tests: needs `make db`, no model downloads
	uv run pytest -m "not models and not llm" --cov --cov-report=term-missing

test-unit:        ## Tests that need nothing but Python
	uv run pytest -m "not db and not models and not llm"

test-e2e:         ## Everything real: needs `make db models`
	uv run pytest -m llm

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

format:
	uv run ruff check --fix .
	uv run ruff format .

reset-index:      ## Delete all documents and conversations
	uv run python -m scripts.reset_index

sample-documents: ## Render the sample documents again from their sources
	uv run python -m scripts.build_sample_documents
