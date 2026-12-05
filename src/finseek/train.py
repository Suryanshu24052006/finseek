"""Fine-tune a small embedding model on FiQA questions with contrastive loss.

Loss: MultipleNegativesRankingLoss. For each question in a batch the model must score its
relevant answer above (a) every other answer in the batch and (b) its BM25 hard negative.

Example (Colab T4, about 10 minutes):
  python -m finseek.train --data-dir data/fiqa --base BAAI/bge-small-en-v1.5 --out models/finseek-bge-small
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .data import load_corpus, load_split
from .metrics import evaluate
from .mining import mine_triples
from .retrievers import BGE_QUERY_PREFIX, BM25, DenseRetriever


def _st_imports():
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments)
    try:  # sentence-transformers 6+
        from sentence_transformers.sentence_transformer import losses
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers
    except ImportError:  # sentence-transformers 3.x - 5.x
        from sentence_transformers import losses
        from sentence_transformers.training_args import BatchSamplers
    return SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses, BatchSamplers


def query_prefix_for(model_name: str) -> str:
    return BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/fiqa")
    p.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--out", default="models/finseek-bge-small")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=64, help="bigger = more in-batch negatives")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--negatives", choices=["bm25", "in-batch"], default="bm25")
    p.add_argument("--max-seq-length", type=int, default=256)
    p.add_argument("--max-train", type=int, default=None, help="cap training triples (quick runs)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    import torch
    from datasets import Dataset
    SentenceTransformer, Trainer, Args, losses, BatchSamplers = _st_imports()

    corpus = load_corpus(a.data_dir)
    train, dev = load_split(a.data_dir, "train", corpus), load_split(a.data_dir, "dev", corpus)
    doc_ids, docs = list(corpus), list(corpus.values())

    bm25_run = None
    if a.negatives == "bm25":
        t = time.time()
        bm25_run = BM25().fit(doc_ids, docs).search(train.queries, k=30)
        print(f"BM25 hard-negative pool built in {time.time() - t:.0f}s")
    triples = mine_triples(train.queries, train.qrels, corpus, bm25_run, seed=a.seed)[:a.max_train]
    prefix = query_prefix_for(a.base)
    cols = {"anchor": [prefix + q for q, _, _ in triples], "positive": [d for _, d, _ in triples]}
    if a.negatives == "bm25":
        cols["negative"] = [n for _, _, n in triples]
    ds = Dataset.from_dict(cols)
    print(f"{len(ds):,} training triples from {len(train.queries):,} questions")

    model = SentenceTransformer(a.base)
    model.max_seq_length = a.max_seq_length

    def dev_scores(m) -> dict:
        r = DenseRetriever(m, query_prefix=prefix).fit(doc_ids, docs)
        return evaluate(r.search(dev.queries, k=100), dev.qrels)

    before = dev_scores(model)
    print("dev before fine-tuning:", before)

    args = Args(output_dir=str(Path(a.out) / "checkpoints"), num_train_epochs=a.epochs,
                per_device_train_batch_size=a.batch_size, learning_rate=a.lr, warmup_ratio=a.warmup,
                fp16=torch.cuda.is_available(), batch_sampler=BatchSamplers.NO_DUPLICATES,
                save_strategy="no", logging_steps=20, report_to="none", seed=a.seed)
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      loss=losses.MultipleNegativesRankingLoss(model))
    t = time.time()
    trainer.train()
    minutes = (time.time() - t) / 60

    after = dev_scores(model)
    print("dev after fine-tuning: ", after)
    out = Path(a.out)
    model.save(str(out))
    info = {"config": vars(a), "train_triples": len(ds), "train_minutes": round(minutes, 1),
            "dev_before": before, "dev_after": after}
    (out / "finseek_train.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    main()
