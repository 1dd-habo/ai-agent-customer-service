"""复用一次真实查询编码，比较不同权重的 Milvus 原生混合结果。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from app.rag.embedding import encode
from app.rag.product_store import ProductStore
from app.rag.retrieval import hybrid_search
from scripts.check_retrieval import QUESTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", action="append")
    parser.add_argument(
        "--weights", type=float, nargs=2, action="append", metavar=("DENSE", "SPARSE")
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    weights = args.weights or [(0.8, 0.2), (0.5, 0.5), (0.2, 0.8)]
    queries = args.query or QUESTIONS + ["整箱能装几套？", "XQ-X1 怎么重新配对？"]
    batch = encode(queries)
    report = {
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "score_source": "Milvus hybrid_search distance; raw scores from separate search calls",
        "encoding": batch.model_dump(exclude={"vectors"}),
        "results": [],
    }
    with ProductStore() as store:
        for text, query in zip(queries, batch.vectors, strict=True):
            print(text)
            item = {"query": text, "runs": []}
            for dw, sw in weights:
                start = perf_counter()
                result = hybrid_search(
                    store,
                    "demo",
                    query,
                    top_k=args.top_k,
                    candidate_k=args.candidate_k,
                    dense_weight=dw,
                    sparse_weight=sw,
                )
                elapsed = round(1000 * (perf_counter() - start), 3)
                if not item["runs"]:
                    for route in ("dense", "sparse"):
                        print(
                            route,
                            [(h.chunk_id[:8], round(h.score, 5)) for h in getattr(result, route)],
                        )
                print(dw, sw, [(h.chunk_id[:8], round(h.fusion_score, 5)) for h in result.hits])
                item["runs"].append(
                    dict(
                        dense_weight=dw,
                        sparse_weight=sw,
                        elapsed_ms_including_diagnostics=elapsed,
                        **result.model_dump(),
                    )
                )
            report["results"].append(item)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
