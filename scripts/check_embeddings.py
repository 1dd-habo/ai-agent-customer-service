"""离线验收：同一次调用编码 4.1 的子块和中英文问题，不写数据库。"""

import argparse
from pathlib import Path
from time import perf_counter

from app.rag.embedding import ROOT, encode
from app.rag.ingest import prepare_document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="可选，本地导出真实向量 JSON")
    args = parser.parse_args()
    root = ROOT / "data" / "knowledge"
    chunks = [
        c
        for name in ("x1-manual.pdf", "x1-policy.txt", "x1-spec.docx")
        for c in prepare_document(root / name, tenant_id="demo").children
    ]
    questions = ["星桥 X1 的最低起订量是多少？", "How long does the X1 battery last?"]
    start = perf_counter()
    batch = encode([c.content for c in chunks] + questions)
    print(
        "chunks",
        len(chunks),
        "questions",
        len(questions),
        "elapsed_s",
        round(perf_counter() - start, 3),
    )
    print(batch.model_dump(exclude={"vectors"}))
    for i, item in enumerate(batch.vectors):
        label = chunks[i].source if i < len(chunks) else "query"
        print(label, "tokens", item.tokens, "dense", len(item.dense), "sparse", len(item.sparse))
    print("query sparse top 5", sorted(batch.vectors[-2].sparse.items(), key=lambda x: -x[1])[:5])
    if args.output:
        import json

        data = {
            "chunks": [c.model_dump() for c in chunks],
            "questions": questions,
            "batch": batch.model_dump(),
        }
        args.output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
