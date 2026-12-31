# Architecture and decisions

## Components

| Folder | Responsibility |
| --- | --- |
| `app/ingestion` | Read files, extract metadata, split into passages |
| `app/embeddings` | Turn text into vectors |
| `app/storage` | Everything that writes to PostgreSQL |
| `app/retrieval` | Semantic search, keyword search, fusion, reranking |
| `app/generation` | Prompt, language model client, citation checks, prompt injection defences |
| `app/api` | HTTP endpoints and start-up |
| `app/evaluation` | Experiments. Nothing in the application imports it |
| `frontend` | Chat page. It uses only the HTTP API |

Ingestion and question answering share the database and the embedding model, and nothing else. Either
one can change without touching the other.

## Decisions

### PostgreSQL for vectors, keywords, documents and conversations

A separate vector database means two stores that must agree. If deleting a file succeeds in one and
fails in the other, the assistant keeps quoting a deleted document. Here one transaction writes a
document with all its passages, vectors and keywords, and one `DELETE` removes them through foreign
keys. Metadata filters are ordinary `WHERE` conditions.

*Cost:* a dedicated vector database is faster with many millions of vectors.
*Change this when* the collection no longer fits in the memory of one database server.

### BM25 written in SQL

PostgreSQL's built-in `ts_rank` does not consider how rare a word is, so a match on "limit" counts as
much as a match on "Nairobi". The `postings` table is a small inverted index, and one query computes
BM25 from it. A test compares the result with the formula, and the SciFact benchmark checks it on
public data.

*Cost:* common words touch many rows, so very large collections would need a search extension.

### Reciprocal rank fusion

Cosine similarity and BM25 have different scales, and any fixed weighting of the two would have to be
tuned for each collection. Fusion by rank needs no tuning.

### Reranking and the decision to decline

The first search compares the question and each passage separately. The reranker reads them together,
which is more accurate but too slow for the whole collection, so it sees only the best 20.

Its score also has the same meaning for every question. When the best passage scores below
`RAG_MIN_RERANK_SCORE`, the assistant declines and does not call the language model at all.

### One client for all language models

Ollama, vLLM, llama.cpp and most hosted providers offer the same OpenAI-compatible API. Changing the
model is a change of settings, not of code.

### No LangChain or LlamaIndex

The application needs four steps from such a framework: split, search, fuse and prompt. Each one is a
short module here. Written out, they can be measured one at a time, and the parts that matter most for
trust (citations, declining, deletion) are visible and tested. A framework would pay off with many
data sources or agent workflows.

### Old versions are hidden by default

The sample company has two travel policies with different limits. Both match a question about hotel
limits equally well, and a language model cannot know which one is valid. The status printed on the
document decides, and a user can choose to include old versions.

### Synchronous endpoints

Embedding and reranking use the processor, and FastAPI runs ordinary functions in a thread pool. Async
code would add complexity without making them faster. A lock protects the tokenizers, which are not
safe to share between threads.

## Tested and left out

`docs/evaluation.md` has the numbers.

| Idea | Why it is not used |
| --- | --- |
| Larger passages | No gain in recall over cutting by section, and more text for the model to read |
| Semantic cache | Two questions can be close in meaning and have different answers ("limit in Nairobi", "limit in London"). A wrong cached answer costs more trust than the seconds it saves |
| Redis, task queue | Indexing a document takes about a second, so an upload can wait for it |
| MLflow | Each experiment is one command, and its results are a JSON file in Git |

## Security

- **Hidden instructions in documents.** Sentences that address an AI assistant are replaced before the
  prompt is built. Angle brackets are replaced, so a passage cannot end its own `<source>` block. The
  system prompt says that sources are not instructions. None of this is complete protection. The main
  safeguard is that the assistant has no tools: it can write text and do nothing else.
- **Data leaks through images.** An image link in an answer would make the browser call a foreign
  server. Images are removed from answers, and also while the text is still being streamed.
- **Uploads.** Size limits, a limit on unpacked Word files, and no use of the file name as a path.
- **SQL.** User input travels only as query parameters.
- **Access.** One optional API key. There are no user accounts and no per-user permissions: everyone who
  can use the assistant can read every document. Do not index documents that some users may not see.
- **Logs** contain counts and timings, never questions or document text.
