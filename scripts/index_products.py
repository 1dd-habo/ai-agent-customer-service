"""重新编码并导入 demo 样本，或独立进程检查持久化数据。"""

import argparse
from collections import Counter

from app.rag.embedding import ROOT, Embedding, encode
from app.rag.ingest import prepare_document
from app.rag.product_store import ProductStore


def documents():
    root = ROOT / "data" / "knowledge"
    return [
        prepare_document(root / name, root=root, tenant_id="demo")
        for name in ("x1-manual.pdf", "x1-policy.txt", "x1-spec.docx")
    ]


def verify(store, docs, expected=None):
    for doc in docs:
        rows = store.rows(doc.tenant_id, doc.document_id)
        children = {c.chunk_id: c for c in doc.children}
        parents = {p.chunk_id: p for p in doc.parents}
        if Counter(r["chunk_id"] for r in rows) != Counter(children.keys()):
            raise RuntimeError(f"{doc.source} 存在重复、缺失或旧版本切片")
        for row in rows:
            chunk = children[row["chunk_id"]]
            parent = parents[chunk.parent_id]
            if (
                any(row[k] != v for k, v in chunk.model_dump().items())
                or row["revision"] != doc.revision
                or row["parent_content"] != parent.content
                or row["parent_start"] != parent.start
            ):
                raise RuntimeError("元数据回读不一致")
            vector = Embedding.model_validate(row)
            if expected is not None and vector != expected[chunk.chunk_id]:
                raise RuntimeError("模型向量写入前后不一致")
        print(
            doc.source,
            doc.document_id,
            "rows",
            len(rows),
            "dense",
            len(rows[0]["dense"]),
            "nnz",
            sorted(len(r["sparse"]) for r in rows),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["import", "verify", "delete"])
    parser.add_argument("--document-id")
    args = parser.parse_args()
    docs = documents()
    if args.document_id:
        docs = [d for d in docs if d.document_id == args.document_id]
    if not docs or (args.action == "delete" and not args.document_id):
        parser.error("需要有效的 demo 文档 ID")
    expected = None
    if args.action == "import":
        children = [c for d in docs for c in d.children]
        batch = encode([c.content for c in children])
        expected = dict(zip((c.chunk_id for c in children), batch.vectors, strict=True))
        print(batch.model_dump(exclude={"vectors"}))
    with ProductStore() as store:
        if args.action == "delete":
            print("deleted", store.delete_document("demo", args.document_id))
            return
        if expected is not None:
            for doc in docs:
                store.replace_document(doc, [expected[c.chunk_id] for c in doc.children])
        verify(store, docs, expected)


if __name__ == "__main__":
    main()
