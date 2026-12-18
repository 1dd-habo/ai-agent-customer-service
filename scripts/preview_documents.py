"""本地检查单个文档或目录。默认打印摘要，--json 输出完整结构。"""

import argparse
from pathlib import Path

from pydantic import TypeAdapter

from app.rag.ingest import prepare_document
from app.rag.models import ChunkSettings, DocumentPreview


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("data/knowledge"))
    parser.add_argument("--tenant", default="demo")
    parser.add_argument("--parent-size", type=int)
    parser.add_argument("--child-size", type=int)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    root = args.path if args.path.is_dir() else args.path.parent
    paths = (
        sorted(
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".pdf", ".docx", ".txt"}
            and not p.name.startswith("~$")
        )
        if args.path.is_dir()
        else [args.path]
    )
    if not paths:
        parser.error("目录中未发现支持的文档")
    try:
        sizes = ChunkSettings(
            **{
                k: v
                for k, v in vars(args).items()
                if k in {"parent_size", "child_size"} and v is not None
            }
        )
        docs = [prepare_document(p, root=root, tenant_id=args.tenant, sizes=sizes) for p in paths]
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(TypeAdapter(list[DocumentPreview]).dump_json(docs, indent=2).decode())
        return
    for doc in docs:
        print(
            f"{doc.source}  pages={doc.page_count or '-'}  "
            f"parents={len(doc.parents)}  children={len(doc.children)}  "
            f"pending_ocr={doc.pending_ocr}"
        )


if __name__ == "__main__":
    main()
