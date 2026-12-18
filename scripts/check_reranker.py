"""真实 GPU 链路验收。编码子进程结束后才启动精排进程。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.rag.embedding import encode
from app.rag.ingest import prepare_document
from app.rag.product_store import ProductStore
from app.rag.reranker import RerankConfig, rerank_batch
from app.rag.retrieval import hybrid_search
from scripts.check_retrieval import QUESTIONS

DEMO = QUESTIONS + [
    "整箱能装几套？",
    "XQ-X1 怎么重新配对？",
    "星桥 X1 的模拟音频认证代号是什么？",
    "星桥 X1 的质保期限是几年？",
]
SIMILAR = ["星桥 X2 耳机单只电池容量是多少？", "星桥 X3 的蓝牙版本是多少？"]


def compare_products(root, docs, vectors, queries):
    """临时库只包含三份明确区分型号的虚构规格，不向正式库写入。"""
    from milvus_lite.server_manager import server_manager_instance

    path = root / "control.db"
    try:
        with ProductStore(path) as store:
            for doc, vec in zip(docs, vectors, strict=True):
                store.replace_document(doc, [vec])
            return [
                hybrid_search(store, "control", q, top_k=3, candidate_k=5).hits for q in queries
            ]
    finally:
        # Windows 删除临时目录前需显式释放本进程独占的 Lite 后台服务。
        server_manager_instance.release_server(str(path))


def run(config, custom=None):
    primary = custom or DEMO
    queries = primary if custom else primary + SIMILAR
    with TemporaryDirectory() as folder:
        root = Path(folder)
        docs = []
        if not custom:
            for sku, cap, bt in [("X1", 45, "5.3"), ("X2", 65, "5.2"), ("X3", 50, "5.4")]:
                path = root / f"{sku}.txt"
                path.write_text(
                    f"星桥 {sku} 蓝牙耳机，单只电池容量 {cap} mAh，蓝牙版本 {bt}。", encoding="utf8"
                )
                docs.append(prepare_document(path, tenant_id="control"))
        start = perf_counter()
        batch = encode(queries + [d.children[0].content for d in docs])
        encode_wall = perf_counter() - start
        with ProductStore() as store:
            groups = [
                hybrid_search(store, "demo", q, top_k=3, candidate_k=5).hits
                for q in batch.vectors[: len(primary)]
            ]
        if docs:
            groups += compare_products(
                root,
                docs,
                batch.vectors[len(queries) :],
                batch.vectors[len(primary) : len(queries)],
            )
    pairs = list(zip(queries, groups, strict=True))
    start = perf_counter()
    results, metrics = rerank_batch(pairs, config)
    elapsed = perf_counter() - start
    report = dict(
        top_n=config.reranker_top_n,
        threshold=config.reranker_threshold,
        hybrid_top_k=3,
        candidate_k=5,
        dense_weight=0.5,
        sparse_weight=0.5,
        encode_wall_s=round(encode_wall, 3),
        rerank_wall_s=round(elapsed, 3),
        reranker=metrics.model_dump(exclude={"logits"}) if metrics else None,
        results=[],
    )
    print({k: v for k, v in report.items() if k != "results"})
    for i, (q, result) in enumerate(zip(queries, results, strict=True)):
        item = dict(
            query=q, corpus="demo" if i < len(primary) else "control", **result.model_dump()
        )
        report["results"].append(item)
        print(
            q,
            result.status,
            [(h.chunk_id[:5], h.hybrid_rank, round(h.rerank_score, 5)) for h in result.ranked],
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", action="append")
    parser.add_argument("--top-n", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    options = {}
    if args.top_n is not None:
        options["reranker_top_n"] = args.top_n
    if args.threshold is not None:
        options["reranker_threshold"] = args.threshold
    report = run(RerankConfig(**options), args.query)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
