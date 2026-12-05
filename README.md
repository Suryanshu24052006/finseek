# FinSeek: a fine-tuned retriever for financial question answering, with cited RAG answers

![tests](https://github.com/Suryanshu24052006/finseek/actions/workflows/ci.yml/badge.svg)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Suryanshu24052006/finseek/blob/main/notebooks/colab.ipynb)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**In 30 seconds**
- Fine-tunes a 33M-parameter embedding model on 5,500 finance questions with contrastive loss and
  BM25 hard negatives, then measures the gain on 648 held-out questions with a significance test.
- Compares five retrieval systems: BM25 (written from scratch), the base model, the fine-tuned model,
  hybrid search and a cross-encoder reranker.
- Serves the result as a RAG demo whose answers cite numbered sources, with citations checked in code.
- 10 tests (including a real train-and-evaluate run on a tiny model) and CI; one Colab notebook
  reproduces every number and publishes the model and demo.

Most RAG demos plug in an off-the-shelf embedding model and stop. FinSeek asks the question an
ML team actually asks: **does training our own retriever on in-domain data beat the
off-the-shelf one, by how much, and is the gain real?** It then puts the better retriever behind
a question-answering demo whose answers cite their sources, with the citations checked automatically.

- **Data:** FiQA-2018 (BEIR), 57,638 answers from finance forums, 6,648 questions with human relevance labels.
- **Model:** `BAAI/bge-small-en-v1.5` (33M parameters) fine-tuned with contrastive loss and BM25 hard negatives.
- **Compared against:** BM25, the same model before fine-tuning, hybrid search (RRF), and a cross-encoder reranker.
- **Evaluation:** nDCG@10, Recall@10/100, MRR@10 on the 648 test questions, with a paired randomization test.
- **Demo:** Gradio app on a free Hugging Face Space; a small open LLM answers only from the retrieved passages.

## Results

Run [`notebooks/colab.ipynb`](notebooks/colab.ipynb) on a free T4 (about 25 minutes). It writes
`results/summary.md`; paste that table here.

| System | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | ms / query |
| --- | --- | --- | --- | --- | --- |
| BM25 | | | | | |
| Base: bge-small-en-v1.5 | | | | | |
| **Fine-tuned (FinSeek)** | | | | | |
| Hybrid: BM25 + Fine-tuned (RRF) | | | | | |
| Hybrid + cross-encoder reranker | | | | | |

Significance: _paste the two lines under the table in `results/summary.md`._

Live demo: _add the Space link printed by the notebook._

## How it works

```mermaid
flowchart LR
  Q[Question] --> B[BM25]
  Q --> D[Fine-tuned bge-small]
  B --> F[Reciprocal rank fusion]
  D --> F
  F --> R[Cross-encoder rerank, top 50]
  R --> G[Small LLM, top 5 passages]
  G --> A[Answer with numbered citations]
  A --> C{Citation check}
```

**Training data.** Each FiQA training question has one or more answers marked relevant. For every
(question, relevant answer) pair, `mining.py` adds a *hard negative*: an answer BM25 ranks in its
top 30 for that question but that is not marked relevant. The top two BM25 hits are skipped
because unlabelled relevant answers cluster there.

**Loss.** `MultipleNegativesRankingLoss`: within a batch of 64, each question must score its own
answer above the other 63 answers and above its hard negative. Batches never contain the same
question twice, so no question is penalised for matching its own answer twice.

**Retrieval.** BM25 is written directly on a sparse term matrix (`retrievers.py`, 30 lines), so its
scoring formula can be explained exactly. Dense search is a dot product over normalised embeddings
(57,638 × 384, about 44 MB in float16; no vector database needed at this size). Hybrid search fuses
the two rankings with RRF, `score = Σ 1 / (60 + rank)`, which needs no score calibration.

**Answers.** The top passages go to a small instruction model (`Qwen2.5-0.5B-Instruct` on the free
Space, 1.5B on Colab) told to answer only from the sources and cite them as `[n]`.
`check_citations` flags answers with no citation or a number that was never shown.

## Quick start

```bash
pip install -e ".[demo,dev]"
python scripts/download_fiqa.py data
python -m finseek.train    --data-dir data/fiqa --out models/finseek-bge-small
python -m finseek.evaluate --data-dir data/fiqa --tuned models/finseek-bge-small \
    --rerank cross-encoder/ms-marco-MiniLM-L-6-v2 --index-out index
python app.py                       # demo at http://127.0.0.1:7860
pytest                              # 10 tests, no downloads (includes a real train + evaluate run on a tiny model)
```

## Repository layout

```
src/finseek/  data.py       BEIR-format loader
              retrievers.py BM25, dense search, RRF, cross-encoder rerank
              mining.py     hard-negative triples
              train.py      contrastive fine-tuning (sentence-transformers Trainer)
              evaluate.py   all systems on the test split, significance test, summary.md
              metrics.py    nDCG, recall, MRR, paired randomization test
              rag.py        prompt, generators (local or OpenAI-compatible), citation check
app.py        Gradio demo for a Hugging Face Space
notebooks/    colab.ipynb: train, evaluate, publish model + Space
tests/        fast unit tests and an end-to-end smoke test
```

## Design choices worth defending

- **Fine-tune a small model, not a big one.** A 33M model trains in minutes on a free GPU and
  answers a query in milliseconds on CPU. The question is whether domain data closes the gap to
  larger general models, which is what teams with latency budgets need to know.
- **Hard negatives from BM25.** In-batch negatives are mostly easy (different topics). BM25
  negatives share keywords with the question, so the model must learn meaning, not overlap.
  The notebook has an in-batch-only ablation to measure what they add.
- **Significance, not just a bigger number.** 648 test questions is small; a paired randomization
  test on per-question nDCG@10 says whether the gain could be noise.
- **Citations are checked, not trusted.** The demo shows whether every cited number points at a
  passage the model was actually given.

## Limitations

- FiQA relevance labels are sparse: many questions have one labelled answer, so a "miss" can be an
  unlabelled correct answer. Absolute scores are therefore low for every system; compare systems,
  not absolute numbers.
- Forum answers are opinions, often from 2009–2017; the demo is general information, not financial advice.
- The citation check confirms that cited passages exist, not that they support the claim.
  Answer faithfulness would need an LLM judge or human review.

## Questions this project prepares you for

- **Why fine-tune instead of using a bigger model?** Latency and cost: a 33M model embeds a query in
  milliseconds on CPU. The experiment measures how much in-domain data closes the gap.
- **What is a hard negative, and why skip BM25's top 2?** An answer that shares keywords with the question
  but is not relevant. The very top hits are often relevant but unlabelled, so using them would teach the
  model to push away correct answers.
- **How does MultipleNegativesRankingLoss work?** Softmax over the similarities of each question with every
  answer in the batch; the correct answer is the target class, so larger batches give more negatives.
- **Why reciprocal rank fusion?** BM25 scores and cosine similarities are on different scales; RRF only uses
  ranks, so it needs no calibration.
- **nDCG@10 vs Recall@100?** nDCG@10 rewards putting relevant answers at the very top (what the LLM sees);
  Recall@100 says whether the reranker even gets a chance to find them.
- **How do you stop the LLM inventing sources?** It only sees numbered passages, must cite them, and
  `check_citations` rejects answers with no citation or a number it was never shown.

## Resume bullets (fill in from `results/summary.md`)

- Fine-tuned a 33M-parameter embedding model with contrastive loss and BM25 hard negatives on
  FiQA (57k finance answers); raised test nDCG@10 from __ to __ (p < __), beating BM25 by __ points.
- Built hybrid retrieval (RRF) and cross-encoder reranking, reaching nDCG@10 __; deployed a cited
  RAG demo on Hugging Face Spaces with automatic citation checks; 10 tests and CI.

## References

- Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS 2021.
- Maia et al., *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering* (FiQA), 2018.
- Xiao et al., *C-Pack: Packed Resources for General Chinese Embeddings* (BGE models), 2023.
- Cormack, Clarke and Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*, SIGIR 2009.
- Henderson et al., *Efficient Natural Language Response Suggestion for Smart Reply* (multiple-negatives ranking loss), 2017.
