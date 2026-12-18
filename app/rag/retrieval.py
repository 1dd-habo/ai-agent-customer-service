"""商品检索。保留独立召回，并通过 Milvus 原生接口执行加权融合。"""

from math import isclose
from typing import Literal

from pydantic import BaseModel
from pymilvus import AnnSearchRequest, WeightedRanker

from app.rag.embedding import Embedding
from app.rag.product_store import COLLECTION, ProductStore, _where

Route = Literal["dense", "sparse"]
METRICS = {"dense": "COSINE", "sparse": "IP"}


class Evidence(BaseModel):
    chunk_id: str
    parent_id: str
    document_id: str
    content: str
    source: str
    page: int | None


class RetrievalHit(Evidence):
    score: float


class HybridHit(Evidence):
    dense_score: float | None
    sparse_score: float | None
    fusion_score: float


class HybridResult(BaseModel):
    dense: list[RetrievalHit]
    sparse: list[RetrievalHit]
    hits: list[HybridHit]


def retrieve(
    store: ProductStore, tenant_id: str, query: Embedding, *, route: Route, top_k: int = 3
) -> list[RetrievalHit]:
    """指定向量字段及对应度量。无共同词项时 Sparse 可能不足 K 条。"""
    if route not in METRICS or top_k < 1:
        raise ValueError("请指定 dense 或 sparse 和正整数 top_k")
    fields = list(Evidence.model_fields)
    vector = query.dense if route == "dense" else query.sparse
    rows = store.client.search(
        collection_name=COLLECTION,
        data=[vector],
        anns_field=route,
        filter=_where(tenant_id, None),
        limit=top_k,
        output_fields=fields,
        search_params={"metric_type": METRICS[route]},
    )
    return [RetrievalHit(**r["entity"], score=r["distance"]) for r in rows[0]]


def hybrid_search(
    store: ProductStore,
    tenant_id: str,
    query: Embedding,
    *,
    top_k: int = 3,
    candidate_k: int = 5,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
) -> HybridResult:
    """原生融合。独立检索仅用于提供可核验的路由分数，不参与融合计算。"""
    if not 1 <= top_k <= candidate_k:
        raise ValueError("要求 1 <= top_k <= candidate_k")
    if not (
        0 <= dense_weight <= 1
        and 0 <= sparse_weight <= 1
        and isclose(dense_weight + sparse_weight, 1.0)
    ):
        raise ValueError("两路权重须在 [0,1] 内且总和为 1")
    expr = _where(tenant_id, None)
    requests = [
        AnnSearchRequest(
            data=[vector],
            anns_field=name,
            param={"metric_type": METRICS[name]},
            limit=candidate_k,
            expr=expr,
        )
        for name, vector in (("dense", query.dense), ("sparse", query.sparse))
    ]
    native = store.client.hybrid_search(
        collection_name=COLLECTION,
        reqs=requests,
        ranker=WeightedRanker(float(dense_weight), float(sparse_weight)),
        limit=top_k,
        output_fields=list(Evidence.model_fields),
    )[0]
    dense = retrieve(store, tenant_id, query, route="dense", top_k=candidate_k)
    sparse = retrieve(store, tenant_id, query, route="sparse", top_k=candidate_k)
    d = {hit.chunk_id: hit.score for hit in dense}
    s = {hit.chunk_id: hit.score for hit in sparse}
    hits = []
    for row in native:
        data = row["entity"]
        key = data["chunk_id"]
        hits.append(
            HybridHit(
                **data,
                dense_score=d.get(key),
                sparse_score=s.get(key),
                fusion_score=row["distance"],
            )
        )
    return HybridResult(dense=dense, sparse=sparse, hits=hits)
