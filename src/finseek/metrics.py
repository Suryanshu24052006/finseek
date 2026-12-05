"""Ranking metrics, written out so every number in the README can be explained line by line.

A run maps query id -> {doc id: score}; higher score = ranked higher.
"""
from __future__ import annotations

import math

import numpy as np

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]


def ranked(docs: dict[str, float], k: int) -> list[str]:
    return [d for d, _ in sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def ndcg_at_k(docs: dict[str, float], rel: dict[str, int], k: int = 10) -> float:
    top = ranked(docs, k)
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(top))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(docs: dict[str, float], rel: dict[str, int], k: int = 100) -> float:
    if not rel:
        return 0.0
    return len(set(ranked(docs, k)) & set(rel)) / len(rel)


def mrr_at_k(docs: dict[str, float], rel: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked(docs, k)):
        if d in rel:
            return 1.0 / (i + 1)
    return 0.0


def per_query(run: Run, qrels: Qrels) -> dict[str, dict[str, float]]:
    """Every metric for every query in qrels (a missing query scores 0)."""
    out = {}
    for q, rel in qrels.items():
        docs = run.get(q, {})
        out[q] = {"ndcg@10": ndcg_at_k(docs, rel, 10), "recall@10": recall_at_k(docs, rel, 10),
                  "recall@100": recall_at_k(docs, rel, 100), "mrr@10": mrr_at_k(docs, rel, 10)}
    return out


def evaluate(run: Run, qrels: Qrels) -> dict[str, float]:
    pq = per_query(run, qrels)
    names = next(iter(pq.values())).keys()
    return {m: round(100 * float(np.mean([v[m] for v in pq.values()])), 2) for m in names}


def paired_randomization_test(a: list[float], b: list[float], n: int = 10_000, seed: int = 0) -> float:
    """Two-sided p-value for 'system B differs from system A' on the same queries.

    Randomly swaps each query's pair of scores and counts how often the shuffled mean
    difference is at least as large as the observed one.
    """
    a, b = np.asarray(a), np.asarray(b)
    diff = b - a
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n, len(diff)))
    return float((np.abs((signs * diff).mean(1)) >= observed - 1e-12).mean())
