import math

import pytest

from finseek.data import load_split
from finseek.metrics import evaluate, mrr_at_k, ndcg_at_k, paired_randomization_test, recall_at_k
from finseek.mining import mine_triples
from finseek.rag import build_messages, check_citations
from finseek.retrievers import BM25, DenseRetriever, rrf


def test_loader_reads_beir_layout(fiqa_dir):
    s = load_split(fiqa_dir, "test")
    assert len(s.corpus) == 10 and len(s.queries) == 5
    assert all(len(r) == 1 for r in s.qrels.values())
    with pytest.raises(ValueError):
        load_split(fiqa_dir, "val")


def test_metrics_by_hand():
    docs = {"a": 3.0, "b": 2.0, "c": 1.0}
    rel = {"b": 1, "z": 1}
    assert mrr_at_k(docs, rel, 10) == 0.5
    assert recall_at_k(docs, rel, 10) == 0.5
    assert math.isclose(ndcg_at_k(docs, rel, 10), (1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert ndcg_at_k({"b": 1.0, "z": 0.5}, rel) == 1.0


def test_bm25_and_dense_find_the_right_answer(fiqa_dir, hash_encoder):
    s = load_split(fiqa_dir, "test")
    ids, docs = list(s.corpus), list(s.corpus.values())
    for r in (BM25().fit(ids, docs), DenseRetriever(hash_encoder).fit(ids, docs)):
        m = evaluate(r.search(s.queries, k=10), s.qrels)
        assert m["recall@10"] == 100.0 and m["mrr@10"] >= 50.0


def test_bm25_prefers_rarer_terms():
    r = BM25().fit(["x", "y"], ["market market market crash", "market"])
    top = r.search({"q": "crash"}, k=2)["q"]
    assert list(top) == ["x"]


def test_dense_index_round_trip(tmp_path, fiqa_dir, hash_encoder):
    s = load_split(fiqa_dir, "test")
    r = DenseRetriever(hash_encoder).fit(list(s.corpus), list(s.corpus.values()))
    r.save(tmp_path / "idx")
    r2 = DenseRetriever(hash_encoder).load(tmp_path / "idx")
    assert r.search(s.queries, 3).keys() == r2.search(s.queries, 3).keys()


def test_rrf_rewards_agreement():
    fused = rrf([{"q": {"a": 9, "b": 8, "c": 7}}, {"q": {"b": 5, "c": 4, "a": 1}}])
    assert list(fused["q"])[0] == "b"


def test_mining_never_uses_a_positive_as_negative(fiqa_dir):
    s = load_split(fiqa_dir, "train")
    run = BM25().fit(list(s.corpus), list(s.corpus.values())).search(s.queries, k=10)
    triples = mine_triples(s.queries, s.qrels, s.corpus, run, skip_top=0)
    assert len(triples) == 5
    for q, pos, neg in triples:
        assert neg is not None and neg != pos


def test_citation_check():
    assert check_citations("Index funds are cheap [1][3].", 5)["ok"]
    assert not check_citations("Index funds are cheap.", 5)["ok"]
    assert check_citations("See [7].", 5)["invalid"] == [7]
    msgs = build_messages("why?", ["alpha", "beta"])
    assert "[2] beta" in msgs[1]["content"]


def test_randomization_test():
    a = [0.2] * 50
    assert paired_randomization_test(a, [0.9] * 50) < 0.01
    assert paired_randomization_test(a, a) == 1.0
