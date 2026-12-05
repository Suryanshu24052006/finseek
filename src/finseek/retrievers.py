"""Three retrievers behind one interface: search(queries) -> run.

BM25 is implemented directly on a sparse term matrix (no extra dependency), dense search is a
normalised dot product over precomputed embeddings, and hybrid search fuses rankings with
reciprocal rank fusion (RRF).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from .metrics import Run

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, scores.shape[1])
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-part, axis=1, kind="stable")
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(part, order, axis=1)


class BM25:
    """Okapi BM25: score(q, d) = sum over query terms of idf * tf (k1 + 1) / (tf + k1 (1 - b + b |d| / avgdl))."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vec = CountVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b\w+\b")

    def fit(self, doc_ids: list[str], docs: list[str]) -> "BM25":
        self.doc_ids = list(doc_ids)
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float32)
        n = tf.shape[0]
        dl = np.asarray(tf.sum(1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = self.k1 * (1 - self.b + self.b * dl / max(dl.mean(), 1e-9))
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        data = tf.data * (self.k1 + 1) / (tf.data + norm[rows]) * idf[tf.indices]
        self.weights = sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape).T.tocsr()
        return self

    def search(self, queries: dict[str, str], k: int = 100, batch: int = 256) -> Run:
        qids = list(queries)
        run: Run = {}
        for s in range(0, len(qids), batch):
            chunk = qids[s:s + batch]
            q = self.vec.transform([queries[i] for i in chunk])
            q.data[:] = 1.0  # each distinct query term counts once
            scores = (q @ self.weights).toarray()
            idx, val = _top_k(scores, k)
            for i, qid in enumerate(chunk):
                run[qid] = {self.doc_ids[j]: float(v) for j, v in zip(idx[i], val[i]) if v > 0}
        return run


class DenseRetriever:
    """Embeds the corpus once with any encoder that has .encode(texts, ...) (e.g. SentenceTransformer)."""

    def __init__(self, encoder, query_prefix: str = "", batch_size: int = 128):
        self.encoder, self.query_prefix, self.batch_size = encoder, query_prefix, batch_size

    def _encode(self, texts: list[str]) -> np.ndarray:
        emb = self.encoder.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=len(texts) > 5000)
        return np.asarray(emb, dtype=np.float32)

    def fit(self, doc_ids: list[str], docs: list[str]) -> "DenseRetriever":
        self.doc_ids = list(doc_ids)
        self.emb = self._encode(list(docs))
        return self

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "embeddings.npy", self.emb.astype(np.float16))
        (folder / "doc_ids.txt").write_text("\n".join(self.doc_ids), encoding="utf-8")

    def load(self, folder: str | Path) -> "DenseRetriever":
        folder = Path(folder)
        self.emb = np.load(folder / "embeddings.npy").astype(np.float32)
        self.doc_ids = (folder / "doc_ids.txt").read_text(encoding="utf-8").split("\n")
        return self

    def search(self, queries: dict[str, str], k: int = 100, batch: int = 512) -> Run:
        qids = list(queries)
        q = self._encode([self.query_prefix + queries[i] for i in qids])
        run: Run = {}
        for s in range(0, len(qids), batch):
            idx, val = _top_k(q[s:s + batch] @ self.emb.T, k)
            for i, qid in enumerate(qids[s:s + batch]):
                run[qid] = {self.doc_ids[j]: float(v) for j, v in zip(idx[i], val[i])}
        return run


def rrf(runs: list[Run], k: int = 60, top: int = 100) -> Run:
    """Reciprocal rank fusion: score(d) = sum over runs of 1 / (k + rank of d in that run)."""
    fused: Run = {}
    for q in set().union(*runs):
        scores: dict[str, float] = {}
        for run in runs:
            ranking = sorted(run.get(q, {}).items(), key=lambda kv: (-kv[1], kv[0]))
            for r, (d, _) in enumerate(ranking):
                scores[d] = scores.get(d, 0.0) + 1.0 / (k + r + 1)
        fused[q] = dict(sorted(scores.items(), key=lambda kv: -kv[1])[:top])
    return fused


def rerank(run: Run, queries: dict[str, str], corpus: dict[str, str], cross_encoder, depth: int = 50) -> Run:
    """Re-score the top `depth` documents of each query with a cross-encoder (query and passage read together)."""
    out: Run = {}
    for q, docs in run.items():
        top = sorted(docs, key=lambda d: -docs[d])[:depth]
        scores = cross_encoder.predict([(queries[q], corpus[d]) for d in top], show_progress_bar=False)
        out[q] = {d: float(s) for d, s in zip(top, scores)}
    return out
