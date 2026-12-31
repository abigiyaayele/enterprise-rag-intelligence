# Enterprise RAG Intelligence

An assistant that answers employees' questions from company documents, shows the exact source of every
answer, and says so when the documents do not contain one.

It runs on one computer with open-source models. No document and no question leaves the machine unless
you choose a hosted language model.

![A question about hotel limits, its answer and the source passage](docs/images/chat-answer.png)

## The problem

Rules about travel, purchasing, returns or cold storage are spread over many files, often in several
versions. People ask a colleague, guess, or use an old copy. In a regulated business such as medical
supply, a wrong answer can cost a shipment of vaccines.

A general chatbot does not solve this: it has not read the files, and it answers with the same
confidence when it is wrong.

| Who | What they get |
| --- | --- |
| Employees | An answer in seconds, with the document, page and section to check it |
| Policy owners | Old versions stay out of answers, and a deleted document is gone at once |
| IT and compliance | Data stays in-house, and every answer can be traced to a source |

**Goals**

1. Find the right passage for at least 95% of questions.
2. Never invent a source. Mark any answer that has none.
3. Decline when the documents do not contain the answer.
4. Run on an ordinary computer without a graphics card.

## Results

Measured on 4 processor cores without a graphics card. [The evaluation](docs/evaluation.md) has the method,
every comparison and the failures.

| 30 test questions about the sample documents | Result |
| --- | --- |
| Evidence found in the first five passages (19 questions, without follow-ups) | 100% |
| Answerable questions answered correctly | 91% (20 of 22) |
| Unanswerable questions declined | 88% (7 of 8) |
| Citations that point at the right passage | 98% |
| Time for an answer, median | 7.5 seconds |

The test questions were not used to choose any setting. They are few, so the search was also tested on
[SciFact](https://huggingface.co/datasets/BeIR/scifact), a public benchmark with 5,183 documents:

| Search on SciFact | nDCG@10 |
| --- | --- |
| Keyword only (BM25) | 0.691 |
| Semantic only | 0.704 |
| Hybrid | 0.720 |
| Hybrid + reranker (default) | 0.735 |

Two findings changed the design. A small, popular reranker could not separate answerable from
unanswerable questions, and it made the benchmark result *worse* than no reranker, so a larger one replaced it. And the first automatic judge rejected about half of the correct answers, so the judge itself is
now tested before its scores are used.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF, Word,<br/>Markdown, text] --> B[Parse and clean]
        B --> C[Metadata:<br/>department, date, status]
        C --> D[Passages by section]
        D --> E[Embeddings]
    end
    E --> DB[(PostgreSQL<br/>+ pgvector)]
    subgraph Answering
        Q[Question] --> R[Rewrite if it is<br/>a follow-up]
        R --> S[Semantic search]
        R --> K[Keyword search<br/>BM25]
        S --> F[Rank fusion]
        K --> F
        F --> X[Reranker]
        X -->|related| L[Language model]
        X -->|unrelated| N[Not in the documents]
        L --> V[Check citations]
        V --> O[Answer with sources]
    end
    DB --> S
    DB --> K
```

## Features

- **Upload** PDF, Word, Markdown and text files. Duplicates are found by content, even in another format.
- **Hybrid search** by meaning and by exact words, with reranking and filters for department, date, file
  type and document.
- **Cited answers** with page numbers for PDF files and section names for all files.
- **Follow-up questions** that use the conversation, such as "And in London?".
- **Old versions** of a policy are left out unless you ask for them.
- **Streaming** answers over the API and in the chat page.
- **Protection** against instructions hidden in documents.

## Technology

| Tool | Why |
| --- | --- |
| PostgreSQL + pgvector | Documents, vectors and keywords in one transaction, so the index never disagrees with the files |
| Sentence Transformers, PyTorch | Embedding (`bge-small-en-v1.5`) and reranking (`bge-reranker-base`) models on the processor |
| Ollama with Qwen3.5 2B | Local language model. Any server with an OpenAI-compatible API works too |
| FastAPI | Typed requests, streaming and interactive documentation |
| Streamlit | Chat page in plain Python |
| uv, Ruff, MyPy, Pytest, GitHub Actions, Docker | The same checked result on every machine |

LangChain and LlamaIndex are not used. [Architecture and decisions](docs/architecture.md) explains this
and the other choices.

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) with about 10 GB of free disk space and 8 GB of
memory.

```bash
git clone https://github.com/abigiyaayele/enterprise-rag-intelligence.git
cd enterprise-rag-intelligence
make demo
```

The first start downloads the models, which takes a few minutes. Then open:

- <http://localhost:8501> for the chat page
- <http://localhost:8000/docs> for the API documentation

Without `make` (for example on Windows):

```bash
docker compose up -d --build --wait api ui
docker compose exec api python -m scripts.load_samples
```

Stop with `docker compose down`. Add `-v` to delete the stored documents and models as well.

### Questions to try

| Question | What it shows |
| --- | --- |
| What is the hotel limit in Nairobi? | A value from a table in a PDF. The 2023 policy, with another limit, is ignored |
| And in London? | A follow-up question |
| Which extension do I call for a data breach, and which for an unknown chemical spill? | Two documents in one answer |
| What is the capital of Australia? | Declining |

![A follow-up question and a question outside the documents](docs/images/chat-follow-up.png)

### Development setup

You need Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and Docker.

```bash
make setup          # install dependencies
make db models      # PostgreSQL and the language model, in Docker
make api            # http://localhost:8000, keep it running
make ui             # http://localhost:8501, in a second terminal
make samples        # load the sample documents, in a third terminal
```

Settings are environment variables. [.env.example](.env.example) lists all of them with their defaults.
Copy it to `.env` to change one.

To use a hosted language model:

```bash
RAG_LLM_BASE_URL=https://your-provider.example/v1
RAG_LLM_API_KEY=your-key
RAG_LLM_MODEL=model-name
```

The questions and the passages that were found are then sent to that provider.

## API

| Method and path | Purpose |
| --- | --- |
| `POST /v1/documents` | Upload and index a file |
| `GET /v1/documents` | List documents |
| `GET /v1/documents/{id}`, `GET /v1/documents/{id}/chunks` | One document, and its passages |
| `DELETE /v1/documents/{id}` | Delete a document and everything indexed from it |
| `POST /v1/search` | Supporting passages without an answer |
| `POST /v1/ask` | Answer with sources |
| `POST /v1/ask/stream` | The same as server-sent events |
| `GET`, `DELETE /v1/conversations/{id}` | Read or delete a conversation |
| `GET /health` | State of the database and the language model |

```bash
curl -F file=@policy.pdf -F department=Finance localhost:8000/v1/documents

curl localhost:8000/v1/ask -H 'Content-Type: application/json' -d '{
  "question": "What is the hotel limit per night in Nairobi?",
  "filters": {"departments": ["Finance"]}
}'
```

```json
{
  "conversation_id": "271cfa03-9037-414a-a2e7-586d46a72451",
  "answer": "The hotel limit per night in Nairobi is 145 USD, which includes taxes but excludes breakfast [1].",
  "status": "answered",
  "citations": [
    {
      "chunk_id": 79,
      "document_id": "de730829-fc07-4e92-8e8b-e1d567bb977c",
      "title": "Travel and Expense Policy",
      "filename": "travel-and-expense-policy-2025.pdf",
      "heading": "4. Accommodation",
      "page_start": 1,
      "page_end": 1,
      "location": "p. 1, 4. Accommodation",
      "text": "Hotel costs are reimbursed up to a nightly limit that depend...",
      "score": 0.9597,
      "number": 1
    }
  ],
  "search_query": "What is the hotel limit per night in Nairobi?",
  "prompt_tokens": 655,
  "completion_tokens": 24,
  "seconds": 6.57
}
```

`status` is `answered`, `uncited` (no valid source, so check it yourself) or `not_found`. Send the
`conversation_id` back to ask a follow-up question.

## Tests

```bash
make test           # fast tests, needs `make db`
make test-models    # search quality with the real embedding and reranking models
make test-e2e       # everything real, needs `make db models`
make lint           # style and types
```

112 fast tests, 3 tests of the search with real models, and 5 end-to-end tests.

GitHub Actions runs the first two on every pull request. It also starts the whole system with Docker
Compose, asks a question, and checks the answer and its source.

## Project structure

```
app/
  ingestion/    parsing, metadata, passages
  embeddings/   embedding model
  storage/      PostgreSQL schema, documents, conversations
  retrieval/    semantic search, BM25, fusion, reranking
  generation/   prompts, language model, citations, safety
  api/          HTTP endpoints
  evaluation/   experiments and metrics
frontend/       chat page
data/           sample documents, evaluation questions, an attack example
docs/           architecture and evaluation
reports/        raw results of the experiments
tests/          unit, integration, end to end
```

## Security

- Hidden instructions are removed from passages, and the assistant has no tools that an attacker could
  use. This lowers the risk of prompt injection but does not remove it.
- Ports are open on your own computer only. Set `RAG_API_KEY` before you change that.
- There are no user accounts. Everyone who can use the assistant can read every indexed document.
- Logs contain counts and timings, never questions or document text.

[More on security](docs/architecture.md#security)

## Limitations

- **Scanned documents** need text recognition (OCR) first. The upload says so.
- **English only.** The keyword search uses English word forms, and both models were trained on English.
- **PDF tables without column names.** A row keeps its values but not its headers, so a wide table can be
  misread.
- **A small language model** can still state something wrong with a correct source next to it. Check the
  source before an important decision.
- **The sample evaluation is small,** and its questions were written for its documents. The public
  benchmark covers the search only.

## Next steps

- Permissions per document, so that one index can serve several teams.
- OCR for scanned files.
- Amharic documents, with a multilingual embedding model.
- Feedback buttons in the chat page, to collect real questions for the evaluation.

## Sample data

Halcyon Medical Supply is invented. All its documents were written for this project and contain no real
company or personal data. The public benchmark, [SciFact](https://huggingface.co/datasets/BeIR/scifact),
is downloaded when you run it and is not part of this repository.
