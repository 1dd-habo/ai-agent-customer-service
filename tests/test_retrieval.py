"""真实 Lite 临时库使用手算向量，验证字段选择、排名、元数据和租户过滤。"""

import math

import pytest

from app.rag.embedding import Embedding
from app.rag.ingest import prepare_document
from app.rag.product_store import ProductStore
from app.rag.retrieval import hybrid_search, retrieve


def vector(first, second, term, weight):
    return Embedding(dense=[first, second] + [0.0] * 1022, sparse={term: weight}, tokens=3)


@pytest.fixture
def corpus(tmp_path):
    with ProductStore(tmp_path / "retrieval.db") as store:
        docs = []
        for name, tenant, vec in [
            ("a", "demo", vector(1, 0, 17, 0.25)),
            ("b", "demo", vector(0.6, 0.8, 17, 0.75)),
            ("c", "other", vector(1, 0, 17, 1)),
        ]:
            path = tmp_path / f"{name}.txt"
            path.write_text(f"样本 {name}", encoding="utf8")
            doc = prepare_document(path, tenant_id=tenant)
            docs.append(doc)
            store.replace_document(doc, [vec])
        yield store, docs


def test_separate_fields_and_scores(corpus):
    store, docs = corpus
    query = vector(1, 0, 17, 0.5)
    dense = retrieve(store, "demo", query, route="dense", top_k=2)
    sparse = retrieve(store, "demo", query, route="sparse", top_k=2)
    assert [h.score for h in dense] == pytest.approx([1, 0.6])
    assert [h.score for h in sparse] == pytest.approx([0.375, 0.125])
    assert [h.source for h in dense] == ["a.txt", "b.txt"]
    assert [h.source for h in sparse] == ["b.txt", "a.txt"]
    for hit, doc in zip(sparse, [docs[1], docs[0]], strict=True):
        assert hit.model_dump(exclude={"score"}) == doc.children[0].model_dump(
            include={"document_id", "chunk_id", "parent_id", "source", "page", "content"}
        )


@pytest.mark.parametrize("route", ["dense", "sparse"])
def test_k_and_scope(corpus, route):
    store, _ = corpus
    query = vector(1, 0, 17, 0.5)
    assert len(retrieve(store, "demo", query, route=route, top_k=1)) == 1
    assert not retrieve(store, "absent", query, route=route)
    with pytest.raises(ValueError):
        retrieve(store, "demo", query, route=route, top_k=0)
    with pytest.raises(ValueError):
        retrieve(store, " ", query, route=route)


def test_disjoint_sparse_terms(corpus):
    store, _ = corpus
    assert not retrieve(store, "demo", vector(1, 0, 99, 1), route="sparse")


def test_native_weight_changes_winner(corpus):
    store, docs = corpus
    query = vector(1, 0, 17, 0.5)
    for dw, winner in [(0.8, 0), (0.2, 1)]:
        result = hybrid_search(
            store, "demo", query, top_k=2, candidate_k=2, dense_weight=dw, sparse_weight=1 - dw
        )
        assert result.hits[0].chunk_id == docs[winner].children[0].chunk_id
        assert len(result.hits) == 2
        assert result.dense == retrieve(store, "demo", query, route="dense", top_k=2)
        assert result.sparse == retrieve(store, "demo", query, route="sparse", top_k=2)
        for h in result.hits:
            assert h.source in ("a.txt", "b.txt")
            assert h.dense_score == next(x.score for x in result.dense if x.chunk_id == h.chunk_id)
            assert h.sparse_score == next(
                x.score for x in result.sparse if x.chunk_id == h.chunk_id
            )
            expected = dw * (1 + h.dense_score) / 2 + (1 - dw) * (
                0.5 + math.atan(h.sparse_score) / math.pi
            )
            assert h.fusion_score == pytest.approx(expected, abs=1e-6)


def test_hybrid_missing_route_and_empty_tenant(corpus):
    store, _ = corpus
    query = vector(1, 0, 99, 1)
    result = hybrid_search(store, "demo", query, top_k=1, candidate_k=2)
    assert not result.sparse and len(result.hits) == 1
    assert result.hits[0].sparse_score is None
    assert result.hits[0].fusion_score == pytest.approx(0.5)
    assert not hybrid_search(store, "absent", query).hits


def test_hybrid_candidate_cutoff(corpus):
    store, _ = corpus
    query = vector(1, 0, 17, 0.5)
    result = hybrid_search(
        store, "demo", query, top_k=1, candidate_k=1, dense_weight=0.1, sparse_weight=0.9
    )
    assert result.hits[0].source == "b.txt"
    assert result.hits[0].dense_score is None
    assert result.hits[0].sparse_score == pytest.approx(0.375)


def test_hybrid_invalid_options(corpus):
    store, _ = corpus
    for options in (
        {"top_k": 0},
        {"candidate_k": 2},
        {"dense_weight": 0.8},
        {"dense_weight": -0.1, "sparse_weight": 1.1},
    ):
        with pytest.raises(ValueError):
            hybrid_search(store, "demo", vector(1, 0, 17, 1), **options)
