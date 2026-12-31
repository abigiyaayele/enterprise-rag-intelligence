# Evaluation

Three questions were measured: does the search find the right passage, is the answer correct and
supported, and does the search also work on data this project did not write? Every number comes from the
files in [`reports/`](../reports), which also hold each answer word for word.

## Method

**Questions.** 60 questions about the 11 sample documents
([questions.yaml](../data/evaluation/questions.yaml)): 44 with an answer (facts, table values, two
documents at once, old and new versions, follow-ups) and 16 without one. Half of them (`dev`) were used to
choose settings. The other half (`test`) was kept for the final numbers.

**Labels.** Each question names a quote that proves the answer. A passage counts as relevant when it
contains the quote, so the labels stay valid for every way of cutting the documents.

**Measures**

| Measure | Meaning |
| --- | --- |
| Recall@5 | Share of the evidence found among the first five passages |
| Hit rate@5 | Share of questions with at least one relevant passage in the first five |
| Precision@5 | Share of the first five passages that are relevant. Most questions have one relevant passage, so 0.20 to 0.25 is close to the maximum |
| MRR | 1 for a relevant passage in first place, 1/2 for second place, and so on, averaged |
| nDCG@10 | Quality of the order of the first ten results, from 0 to 1 |
| Correct | The answer contains every expected fact |
| Declined | The assistant said that the documents do not contain the answer |
| Faithfulness | Share of sentences that a checking model finds supported by the passages |
| Citation precision | Share of citations that point at a passage with the labelled evidence |

## Search on the sample documents

| Setup | Passages | Recall@5 dev | Recall@5 test | Precision@5 test | MRR dev | MRR test | Time |
|---|---|---|---|---|---|---|---|
| size only, 100 tokens | 74 | 95% | 89% | 0.22 | 0.90 | 0.80 | 17 ms |
| size only, 200 tokens | 38 | 97% | 89% | 0.22 | 0.94 | 0.84 | 16 ms |
| size only, 200 tokens, no overlap | 35 | 97% | 92% | 0.20 | 0.82 | 0.83 | 11 ms |
| size only, 400 tokens | 21 | 100% | 92% | 0.23 | 0.90 | 0.81 | 12 ms |
| by section | 92 | 100% | 95% | 0.21 | 0.97 | 0.85 | 11 ms |
| by section + title and heading | 92 | 100% | 95% | 0.21 | 0.97 | 0.87 | 15 ms |
| keyword | 92 | 100% | 100% | 0.22 | 0.91 | 0.87 | 2 ms |
| hybrid | 92 | 100% | 100% | 0.22 | 0.95 | 0.92 | 13 ms |
| hybrid + small reranker | 92 | 100% | 100% | 0.22 | 0.97 | 0.91 | 248 ms |
| hybrid + large reranker | 92 | 100% | 100% | 0.22 | 0.97 | 0.95 | 1669 ms |
| MiniLM embeddings | 92 | 97% | 95% | 0.21 | 0.91 | 0.88 | 5 ms |

Follow-up questions are left out here, which leaves 19 questions in each half. The "size only", "by
section" and "MiniLM embeddings" rows use semantic search alone, so that nothing hides the effect of the
change. All rows except the last use the `bge-small-en-v1.5` embeddings.

- **Cutting by section** finds more than cutting by size, and each passage can be cited by its section. The
  sections of these documents are short, so 200 tokens is a limit that few of them reach.
- **Larger passages** of 400 tokens did not beat cutting by section, and the language model has to read
  more text.
- **Overlap** gave mixed results. It matters only for the few sections that are longer than one passage.
- **Adding the title and heading** to the indexed text helped slightly on the test questions.
- **Hybrid search** finds all evidence. Semantic search alone misses some of it.
- **The reranker** improves the order a little. Its main use is deciding when to decline, see below.

Several setups reach 100% recall. The sample collection is too small to separate them, which is why the
next test matters.

### Choosing the reranker and the limit for declining

On the dev questions, the best passage of every answerable question should score higher than the best
passage of every unanswerable one. The small reranker (`ms-marco-MiniLM-L6-v2`) mixed them up: it gave
"What is the minimum password length?" the same score as a question about the price of insulin. The larger
`bge-reranker-base` separated all of them, with the lowest answerable question at -2.4 and the highest
unanswerable one at -3.4. The limit was set between them, at -3.0.

It costs about 2 seconds per question on a processor. Set `RAG_RERANKER_MODEL` to the small model, with
`RAG_MIN_RERANK_SCORE=-9`, if speed matters more. The language model then has to decline most of the
unrelated questions itself. That combination was not measured.

## Search on public data

[SciFact](https://huggingface.co/datasets/BeIR/scifact) has 5,183 scientific abstracts and 300 claims
labelled by experts. The same search code runs on it, with one passage for each abstract.

| Setup | nDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|
| MiniLM semantic | 0.639 | 0.777 | 0.599 |
| keyword (BM25) | 0.691 | 0.833 | 0.653 |
| BGE semantic | 0.704 | 0.823 | 0.675 |
| BGE hybrid | 0.720 | 0.856 | 0.685 |
| BGE hybrid + small reranker | 0.707 | 0.853 | 0.670 |
| BGE hybrid + large reranker | 0.735 | 0.880 | 0.696 |

- **Hybrid search beats both of its parts,** without any tuning.
- **The small reranker makes the result worse** than no reranker. The large one gives the best result. A
  reranker is not an improvement by itself.
- **`bge-small` is clearly better than `MiniLM`** at the same vector size.
- **The BM25 query in SQL works.** It scores 0.691. The [BEIR paper](https://arxiv.org/abs/2104.08663)
  reports 0.665 for its own BM25 setup.

## Answers

All setups use hybrid search with the large reranker. "Correct" counts the 22 answerable test questions, and
"declined" the 8 unanswerable ones.

| Setup | Correct dev | Correct test | Declined when it should, test | Declined by mistake, test | Citation precision, test | No source given, test | Faithfulness, test |
|---|---|---|---|---|---|---|---|
| Qwen3.5 2B | 100% | 91% | 88% | 5% | 98% | 0% | 73% |
| Qwen3.5 2B, short prompt | 91% | 91% | 100% | 5% | 98% | 0% | 62% |
| Qwen2.5 1.5B | 77% | 59% | 88% | 9% | 45% | 32% | 72% |
| Llama 3.2 3B | 91% | 86% | 100% | 14% | 89% | 0% | 90% |

**Qwen3.5 2B with the detailed prompt is the default.** It had the best citations, tied for the most correct
answers, and was faster than Llama 3.2 3B. Over all 60 questions it handled 95% correctly (95% interval
from 88% to 100%). The smaller Qwen2.5 1.5B often wrote only a source number, or an answer without one. The
short prompt declined every unanswerable question, but its answers were about twice as long.

### What went wrong

The default setup failed on three test questions:

| Question | What happened |
| --- | --- |
| Where do we gather when the building is evacuated? | Declined. The reranker scored the right passage below the limit, because the document says "assembly point" |
| How much is it on Sundays? (after a question about overtime) | The follow-up was rewritten badly, so the answer gave the rate for working days |
| How many employees work at Halcyon Medical Supply? | It said that the number is not in the documents, but added an unrelated cited statement, so it counts as a failure to decline |

The limit was not changed after this. Tuning on the test questions would make the test worthless.

### Follow-up questions

Without rewriting, the six follow-up questions got 4 correct answers. With rewriting they got 5. The difference is
one question, so this is weak evidence. Rewriting costs one short extra request, only for follow-ups.

### How far the faithfulness score can be trusted

An automatic judge can be wrong too, so it was tested first. It received 77 correct answers with their source,
and 65 copies with one number changed. It accepted 87% of the correct ones and rejected 100% of the changed
ones. It is strict, for example with values from a PDF table row. Read the
faithfulness column as a lower limit.

Two general language inference models were tried before it. In a first trial with 30
correct answers they accepted only 53% and 67%, so they were replaced.

### Time and cost

With nothing else running, the default setup answers half of the questions within 7.5 seconds and 95% within
11 seconds, on 4 processor cores. The first words appear earlier, because the answer is streamed. The times
inside `answers.json` are higher, because other programs were running during that experiment.

An answer uses about 688 input and 33 output tokens. Locally that costs nothing but time. With a hosted
model, 1,000 questions are about 0.69 million input and 0.03 million output tokens. Multiply them by the
prices of the provider.

### Tested or considered, and left out

- **Asking several versions of a question (multi-query).** Not measured. Recall on the sample documents is
  already 100%, so there is nothing for it to improve, and each question would need another model request.
- **Semantic cache.** The embedding model gives "What is the hotel limit in Nairobi?" and "What is the hotel
  limit in London?" a similarity of 0.79, and 0.87 to a rephrased question about Nairobi. The gap is too
  small to reuse answers safely.

## Limits of this evaluation

- 30 test questions are few. One question changes a result by 3 to 5 points.
- The questions were written by someone who knew the documents. Real users phrase things differently.
- "Correct" checks for the expected facts. It does not notice an extra wrong statement next to them.
- SciFact checks the search on scientific abstracts, not on company policies.
- Times were measured on 4 cores of a server processor. They depend on the machine.

## Run it again

```bash
make evaluate-search      # about 2 minutes
make evaluate-benchmark   # about an hour on 4 processor cores
make evaluate-answers     # about 10 minutes for each of the four setups
```

`make evaluate-answers` needs these models in Ollama:

```bash
docker compose exec ollama ollama pull qwen3.5:2b
docker compose exec ollama ollama pull qwen2.5:1.5b
docker compose exec ollama ollama pull llama3.2:3b
```
