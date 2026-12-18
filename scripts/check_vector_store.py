"""用独立演示集合验证进程间持久化，仅读写虚构样例和四维手工向量。"""

import argparse
import math
from pathlib import Path

from app.rag.ingest import prepare_document
from app.rag.milvus_store import MilvusLiteStore
from app.rag.models import ChunkSettings
from app.rag.vector_store import VectorRecord, VectorStore


def samples() -> list[VectorRecord]:
    root = Path(__file__).resolve().parents[1] / "data" / "knowledge"
    docs = [
        prepare_document(
            root / name, tenant_id="demo", sizes=ChunkSettings(parent_size=1024, child_size=256)
        )
        for name in ("x1-manual.pdf", "x1-spec.docx", "x1-policy.txt")
    ]
    return [
        VectorRecord(chunk=doc.children[0], revision=doc.revision, vector=vec)
        for doc, vec in zip(docs, [[1, 0, 0, 0], [0.6, 0.8, 0, 0], [0, 1, 0, 0]], strict=True)
    ]


def check(store: VectorStore, write: bool) -> None:
    records = samples()
    for item in records:
        key = ("demo", item.chunk.chunk_id)
        if write:
            if store.get(*key) is None:
                store.insert(item)
            else:
                store.update(item)
        saved = store.get(*key)
        if not saved or saved.chunk != item.chunk or saved.revision != item.revision:
            raise RuntimeError("未找到匹配的持久化切片，请检查路径、配置或先执行 write")
        if not all(
            math.isclose(a, b, abs_tol=1e-6) for a, b in zip(saved.vector, item.vector, strict=True)
        ):
            raise RuntimeError("持久化向量数值不匹配")
    hits = store.search("demo", [1, 0, 0, 0], top_k=3)
    for hit in hits:
        print(f"{hit.record.chunk.source} page={hit.record.chunk.page} cosine={hit.score:.4f}")
    if [h.record.chunk.chunk_id for h in hits] != [r.chunk.chunk_id for r in records]:
        raise RuntimeError("排序与手工向量预期不符")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["write", "verify"])
    args = parser.parse_args()
    with MilvusLiteStore(dimension=4, collection="demo_dense_4d") as db:
        print(args.action, db.path)
        check(db, args.action == "write")
