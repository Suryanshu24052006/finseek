"""Training triples (question, relevant answer, hard negative).

A hard negative is an answer BM25 ranks highly for the question but that is NOT marked
relevant. Training against these forces the model past keyword overlap. The top few BM25
hits are skipped because unlabelled relevant answers (false negatives) cluster there.
"""
from __future__ import annotations

import random

from .metrics import Qrels, Run


def mine_triples(queries: dict[str, str], qrels: Qrels, corpus: dict[str, str], bm25_run: Run | None,
                 skip_top: int = 2, pool: int = 30, seed: int = 0) -> list[tuple[str, str, str | None]]:
    rng = random.Random(seed)
    doc_ids = list(corpus)
    triples = []
    for q, rel in qrels.items():
        if q not in queries:
            continue
        candidates = []
        if bm25_run is not None:
            ranking = sorted(bm25_run.get(q, {}).items(), key=lambda kv: -kv[1])
            candidates = [d for d, _ in ranking[skip_top:pool] if d not in rel]
        for pos in sorted(rel):
            if candidates:
                neg = rng.choice(candidates)
            elif bm25_run is None:
                neg = None  # in-batch negatives only
            else:
                neg = rng.choice([d for d in doc_ids if d not in rel])
            triples.append((queries[q], corpus[pos], corpus[neg] if neg else None))
    rng.shuffle(triples)
    return triples
