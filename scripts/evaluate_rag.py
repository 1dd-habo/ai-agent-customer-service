"""逐题实测 ASGI，独立批量评估 Top-5。运行需要本地 GPU、商品库和付费模型。"""

import asyncio
import json
import unicodedata
from datetime import datetime
from functools import wraps
from time import perf_counter

import httpx
from langchain_core.callbacks import get_usage_metadata_callback

from app.core.config import Settings
from app.main import app
from app.rag import sales_tool
from app.rag.embedding import ROOT, BGEConfig, encode
from app.rag.product_store import ProductStore
from app.rag.reranker import RerankConfig, rerank_batch
from app.rag.retrieval import hybrid_search
from scripts.index_products import documents, verify
from scripts.rag_metrics import catalog, grade

DIR = ROOT / "evaluation"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


async def measure(cases, report):
    # 在构图前给工具加计时器，原样执行，结束时恢复。只用于单进程顺序测试。
    search = sales_tool.search_products

    @wraps(search)
    def timed(query):
        start = perf_counter()
        try:
            return search(query)
        finally:
            item["retrieval_s"] = perf_counter() - start

    sales_tool.search_products = timed
    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            for i, case in enumerate(cases, 1):
                item = {"query": case["query"], "retrieval_s": None}
                with get_usage_metadata_callback() as usage:
                    start = perf_counter()
                    response = await client.post(
                        "/api/v1/chat", json={"session_id": f"eval-{i}", "message": case["query"]}
                    )
                    item.update(
                        response_s=perf_counter() - start,
                        http=response.status_code,
                        body=response.json(),
                        usage=usage.usage_metadata,
                    )
                report["results"].append(item)
                save(DIR / "partial.json", report)
                print(i, item["query"], item["body"].get("answer"), list(item["usage"]), flush=True)
    finally:
        sales_tool.search_products = search


def top5(report):
    # 与 Sales 一致的 NFKC 规范化。独立诊断使用批量推理，不计入线上请求耗时。
    queries = [
        " ".join(unicodedata.normalize("NFKC", r["query"]).split()) for r in report["results"]
    ]
    groups = []
    started = perf_counter()
    batch = encode(queries)
    report["batch_encode_s"] = perf_counter() - started
    with ProductStore() as store:
        for item, vector in zip(report["results"], batch.vectors, strict=True):
            start = perf_counter()
            hits = hybrid_search(store, "demo", vector, top_k=5, candidate_k=5).hits
            item["search5_s"] = perf_counter() - start
            groups.append((queries[len(groups)], hits[:3]))
            item["top5"] = [
                {"chunk_id": hit.chunk_id, "source": hit.source, "score": hit.fusion_score}
                for hit in hits
            ]

    ranked, _ = rerank_batch(groups, RerankConfig())
    for item, res in zip(report["results"], ranked, strict=True):
        item["reranked"] = [
            dict(
                chunk_id=h.chunk_id,
                hybrid_rank=h.hybrid_rank,
                score=h.rerank_score,
                selected=h in res.hits,
            )
            for h in res.ranked
        ]


async def main():
    cfg = Settings()
    if not cfg.rag_enabled or cfg.llm_mode != "real":
        raise RuntimeError("需要 real 和 RAG_ENABLED=true")
    cases = json.loads((DIR / "cases.json").read_text(encoding="utf8"))
    catalog(cases)
    with ProductStore() as store:
        verify(store, documents())
    rc = RerankConfig()
    report = dict(
        started=datetime.now().astimezone().isoformat(),
        model=cfg.llm_model,
        encoder=BGEConfig().model_path.name,
        reranker=rc.reranker_path.name,
        threshold=rc.reranker_threshold,
        top_n=rc.reranker_top_n,
        results=[],
    )
    await measure(cases, report)
    top5(report)
    save(DIR / "partial.json", report)

    report["summary"] = grade(cases, report["results"])
    save(DIR / "results.json", report)
    print(report["summary"])


if __name__ == "__main__":
    asyncio.run(main())
