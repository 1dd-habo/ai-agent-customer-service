"""用真实 BGE-M3 对已有商品集合执行两路独立检索，打印排名并可导出完整记录。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from app.rag.embedding import encode
from app.rag.product_store import ProductStore
from app.rag.retrieval import METRICS, retrieve

QUESTIONS = [
    "蓝牙耳机 MOQ 是多少？",
    "产品支持哪些认证？",
    "蓝牙版本是多少？",
    "产品电池容量是多少？",
    "最低采购数量是多少？",
    "交货周期需要多久？",
    "这款耳机采用第几代蓝牙协议？",
    "一只耳机能存多少毫安时的电？",
    "耳机充满电能连续播放多久？",
    "耳机的防水等级是 IPX 几？",
]


def run(queries, top_k, route):
    start = perf_counter()
    batch = encode(queries)
    report = {
        "top_k": top_k,
        "encode_wall_s": round(perf_counter() - start, 3),
        **batch.model_dump(exclude={"vectors"}),
        "results": [],
    }
    with ProductStore() as store:
        for text, embedding in zip(queries, batch.vectors, strict=True):
            item = {"query": text, "query_nnz": len(embedding.sparse)}
            print(text)
            for name, metric in METRICS.items():
                if route not in ("both", name):
                    continue
                start = perf_counter()
                hits = retrieve(store, "demo", embedding, route=name, top_k=top_k)
                ms = round((perf_counter() - start) * 1000, 3)
                item[name] = {
                    "metric": metric,
                    "elapsed_ms": ms,
                    "hits": [dict(rank=i, **h.model_dump()) for i, h in enumerate(hits, 1)],
                }
                print(
                    name,
                    ms,
                    "ms",
                    [(h.chunk_id[:8], h.source, h.page, round(h.score, 5)) for h in hits],
                )
            report["results"].append(item)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", action="append", help="可重复指定，默认使用十个示例问题")
    parser.add_argument("--route", choices=["dense", "sparse", "both"], default="both")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("top-k 必须为正数")
    report = run(args.query or QUESTIONS, args.top_k, args.route)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
