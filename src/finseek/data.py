"""FiQA-2018 in the BEIR folder format.

  <dir>/corpus.jsonl    {"_id", "title", "text"}         57,638 forum answers
  <dir>/queries.jsonl   {"_id", "text"}                  6,648 questions
  <dir>/qrels/{train,dev,test}.tsv   query-id  corpus-id  score

Split sizes (questions with at least one relevant answer): train 5,500, dev 500, test 648.
`scripts/download_fiqa.py` fetches the official BEIR zip.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Split:
    corpus: dict[str, str]                  # doc id -> text (title prepended when present)
    queries: dict[str, str]                 # query id -> text, only queries that have qrels
    qrels: dict[str, dict[str, int]]        # query id -> {doc id: relevance}


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(data_dir: str | Path) -> dict[str, str]:
    corpus = {}
    for d in _read_jsonl(Path(data_dir) / "corpus.jsonl"):
        title = (d.get("title") or "").strip()
        text = (d.get("text") or "").strip()
        corpus[str(d["_id"])] = f"{title}. {text}" if title else text
    return corpus


def load_qrels(data_dir: str | Path, split: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(Path(data_dir) / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            if int(score) > 0:
                qrels.setdefault(str(qid), {})[str(did)] = int(score)
    return qrels


def load_split(data_dir: str | Path, split: str, corpus: dict[str, str] | None = None) -> Split:
    if split not in ("train", "dev", "test"):
        raise ValueError("split must be train, dev or test")
    corpus = corpus if corpus is not None else load_corpus(data_dir)
    qrels = load_qrels(data_dir, split)
    all_q = {str(d["_id"]): d["text"] for d in _read_jsonl(Path(data_dir) / "queries.jsonl")}
    queries = {q: all_q[q] for q in qrels if q in all_q}
    return Split(corpus, queries, {q: qrels[q] for q in queries})
