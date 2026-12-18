"""纯排序与阈值契约测试，使用手工分数。真实 GPU 测试由 check_reranker 独立执行。"""

import pytest

from app.rag.reranker import RerankConfig, rank_candidates, rerank_batch
from app.rag.retrieval import HybridHit


def candidates():
    return [
        HybridHit(
            chunk_id=str(i),
            document_id="doc",
            parent_id="parent",
            source="x.pdf",
            page=i,
            content=f"片段{i}",
            fusion_score=1 / i,
            dense_score=0.6,
            sparse_score=None,
        )
        for i in (1, 2, 3)
    ]


def test_rank_changes_and_metadata_preserved():
    before = candidates()
    result = rank_candidates(before, [-1, 2, 1], top_n=2, threshold=0)
    assert [h.chunk_id for h in result.hits] == ["2", "3"]
    assert [h.hybrid_rank for h in result.ranked] == [2, 3, 1]
    assert [h.rerank_rank for h in result.ranked] == [1, 2, 3]
    for hit in result.ranked:
        assert (
            hit.model_dump(include=set(HybridHit.model_fields))
            == before[hit.hybrid_rank - 1].model_dump()
        )
    assert result.hits[0].rerank_score == pytest.approx(0.880797, abs=1e-6)


def test_threshold_retains_rejected_scores():
    result = rank_candidates(candidates(), [-8, -10, -11], top_n=2, threshold=0.01)
    assert result.status == "insufficient" and "资料不足" in result.message
    assert result.hits == [] and len(result.ranked) == 3
    assert 0 < result.ranked[0].rerank_score < 0.01


def test_threshold_boundary_and_stable_ties():
    result = rank_candidates(candidates(), [0, 0, -1000], top_n=3, threshold=0.5)
    assert [h.chunk_id for h in result.hits] == ["1", "2"]
    assert result.status == "candidates" and result.message is None


def test_empty_recall_skips_worker(tmp_path):
    cfg = RerankConfig(reranker_path=tmp_path, _env_file=None)
    results, stats = rerank_batch([("无匹配", [])], cfg)
    assert stats is None and results[0].status == "insufficient"


@pytest.mark.parametrize(
    "logits,n,threshold",
    [([1], 1, 0), ([0, 0, float("nan")], 1, 0), ([1, 2, 3], 0, 0), ([1, 2, 3], 2, 1.2)],
)
def test_invalid_scores_or_options(logits, n, threshold):
    with pytest.raises(ValueError):
        rank_candidates(candidates(), logits, top_n=n, threshold=threshold)
