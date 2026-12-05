import json
from pathlib import Path

import numpy as np
import pytest

TOPICS = {
    "mortgage": "refinance mortgage rate home loan interest bank",
    "index": "index fund expense ratio passive etf diversified",
    "tax": "capital gains tax brokerage sell shares holding period",
    "credit": "credit card score utilization limit payment history",
    "retire": "401k ira retirement employer match rollover",
}


@pytest.fixture()
def fiqa_dir(tmp_path: Path) -> Path:
    """A tiny corpus in the BEIR layout: two answers per topic, one question per topic per split."""
    d = tmp_path / "fiqa"
    (d / "qrels").mkdir(parents=True)
    rng = np.random.default_rng(0)
    corpus, queries, qrels = [], [], {"train": [], "dev": [], "test": []}
    for i, (name, words) in enumerate(TOPICS.items()):
        w = words.split()
        for j in range(2):
            corpus.append({"_id": f"d{i}{j}", "title": "", "text": " ".join(rng.permutation(w)) + f" answer {j}"})
        for s, split in enumerate(qrels):
            qid = f"q{i}{s}"
            queries.append({"_id": qid, "text": f"question about {w[s]} and {w[s + 1]}"})
            qrels[split].append((qid, f"d{i}0", 1))
    (d / "corpus.jsonl").write_text("\n".join(json.dumps(c) for c in corpus))
    (d / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries))
    for split, rows in qrels.items():
        (d / "qrels" / f"{split}.tsv").write_text("query-id\tcorpus-id\tscore\n" +
                                                  "\n".join(f"{q}\t{c}\t{s}" for q, c, s in rows))
    return d


class HashEncoder:
    """Deterministic bag-of-words encoder standing in for a neural model in fast tests."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


@pytest.fixture()
def hash_encoder():
    return HashEncoder()
