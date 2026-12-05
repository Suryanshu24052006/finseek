"""End-to-end run of train.py and evaluate.py with a tiny randomly initialised model built on
the spot, so the real training code is exercised without downloading anything."""
import json

import pytest

st = pytest.importorskip("sentence_transformers")


def _tiny_model(folder, corpus_words):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab = {w: i for i, w in enumerate(specials + sorted(corpus_words))}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=128)
    BertModel(cfg).save_pretrained(folder)
    fast.save_pretrained(folder)
    return str(folder)


def test_train_then_evaluate(tmp_path, fiqa_dir):
    from finseek import evaluate, train
    words = set()
    for f in ("corpus.jsonl", "queries.jsonl"):
        for line in (fiqa_dir / f).read_text().splitlines():
            words |= set(json.loads(line)["text"].lower().replace(".", " ").split())
    base = _tiny_model(tmp_path / "tiny", words)
    info = train.main(["--data-dir", str(fiqa_dir), "--base", base, "--out", str(tmp_path / "tuned"),
                       "--epochs", "1", "--batch-size", "4", "--max-seq-length", "32"])
    assert info["train_triples"] == 5 and "ndcg@10" in info["dev_after"]
    rows = evaluate.main(["--data-dir", str(fiqa_dir), "--base", base, "--tuned", str(tmp_path / "tuned"),
                          "--out", str(tmp_path / "res"), "--index-out", str(tmp_path / "index")])
    names = [r["name"] for r in rows]
    assert names[0] == "BM25" and "Fine-tuned (FinSeek)" in names and names[-1].startswith("Hybrid")
    assert (tmp_path / "res" / "summary.md").exists() and (tmp_path / "index" / "embeddings.npy").exists()
