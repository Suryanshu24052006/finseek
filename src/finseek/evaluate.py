"""Compare retrievers on the FiQA test questions and write results/summary.md.

Systems: BM25, the base embedding model, the fine-tuned model, hybrid (BM25 + fine-tuned, RRF),
and optionally hybrid followed by a cross-encoder reranker.

Example:
  python -m finseek.evaluate --data-dir data/fiqa --base BAAI/bge-small-en-v1.5 \
      --tuned models/finseek-bge-small --rerank cross-encoder/ms-marco-MiniLM-L-6-v2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .data import load_corpus, load_split
from .metrics import evaluate, paired_randomization_test, per_query
from .retrievers import BM25, DenseRetriever, rerank, rrf
from .train import query_prefix_for

METRICS = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]


def summary_table(rows: list[dict], tests: list[str]) -> str:
    lines = ["| System | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | ms / query |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        m = r["metrics"]
        lines.append(f"| {r['name']} | " + " | ".join(f"{m[k]:.2f}" for k in METRICS) + f" | {r['ms_per_query']:.1f} |")
    return "\n".join(lines + [""] + [f"- {t}" for t in tests]) + "\n"


def main(argv=None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/fiqa")
    p.add_argument("--split", default="test", choices=["dev", "test"])
    p.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--tuned", default=None, help="folder or Hub id of the fine-tuned model")
    p.add_argument("--rerank", default=None, help="cross-encoder id, applied to the hybrid top 50")
    p.add_argument("--index-out", default=None, help="save the tuned model's corpus embeddings here (for the demo)")
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    from sentence_transformers import SentenceTransformer

    corpus = load_corpus(a.data_dir)
    split = load_split(a.data_dir, a.split, corpus)
    doc_ids, docs = list(corpus), list(corpus.values())
    nq = len(split.queries)
    rows, runs = [], {}

    def record(name, run, seconds):
        runs[name] = run
        rows.append({"name": name, "metrics": evaluate(run, split.qrels), "ms_per_query": 1000 * seconds / nq})
        print(f"{name:32s} {rows[-1]['metrics']}")

    bm25 = BM25().fit(doc_ids, docs)
    t = time.time(); record("BM25", bm25.search(split.queries, 100), time.time() - t)

    models = [("Base: " + a.base, a.base)] + ([("Fine-tuned (FinSeek)", a.tuned)] if a.tuned else [])
    for name, mid in models:
        enc = SentenceTransformer(mid)
        dense = DenseRetriever(enc, query_prefix=query_prefix_for(a.base)).fit(doc_ids, docs)
        t = time.time(); record(name, dense.search(split.queries, 100), time.time() - t)
        if mid == a.tuned and a.index_out:
            dense.save(a.index_out)

    best_dense = "Fine-tuned (FinSeek)" if a.tuned else "Base: " + a.base
    t = time.time(); record(f"Hybrid: BM25 + {best_dense.split(':')[0].split(' (')[0]}",
                            rrf([runs["BM25"], runs[best_dense]]), time.time() - t)
    if a.rerank:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(a.rerank)
        hybrid = rows[-1]["name"]
        t = time.time(); record(hybrid + " + reranker", rerank(runs[hybrid], split.queries, corpus, ce),
                                time.time() - t)

    pq = {n: per_query(r, split.qrels) for n, r in runs.items()}
    qs = list(split.qrels)

    def compare(a_name, b_name):
        x = [pq[a_name][q]["ndcg@10"] for q in qs]
        y = [pq[b_name][q]["ndcg@10"] for q in qs]
        pval = paired_randomization_test(x, y)
        d = 100 * (sum(y) - sum(x)) / len(qs)
        return f"{b_name} vs {a_name}: nDCG@10 {d:+.2f} points, paired randomization p = {pval:.4f} ({len(qs)} questions)"

    tests = []
    if a.tuned:
        tests.append(compare("Base: " + a.base, "Fine-tuned (FinSeek)"))
    tests.append(compare("BM25", best_dense))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"split": a.split, "questions": nq, "systems": rows,
                                                  "tests": tests}, indent=2))
    (out / "summary.md").write_text(f"FiQA-2018 {a.split} split, {nq} questions, {len(corpus):,} answers.\n\n"
                                    + summary_table(rows, tests))
    print((out / "summary.md").read_text())
    return rows


if __name__ == "__main__":
    main()
