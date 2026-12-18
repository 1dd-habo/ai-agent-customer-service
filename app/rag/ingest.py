"""从本地文件构建可检查的切片结果，不写向量库。"""

from pathlib import Path

from app.rag.loader import OCR, load_pages
from app.rag.models import Chunk, ChunkSettings, DocumentPreview
from app.rag.splitter import identifier, spans


def prepare_document(
    path: Path,
    *,
    tenant_id: str,
    root: Path | None = None,
    sizes: ChunkSettings | None = None,
    ocr: OCR | None = None,
) -> DocumentPreview:
    """root 是租户知识库根目录。相同相对路径更新后保留文档身份。"""
    tenant_id = tenant_id.strip()
    if not tenant_id:
        raise ValueError("tenant_id 不能为空")
    root = (root or path.parent).resolve()
    path = path.resolve()
    source = path.relative_to(root).as_posix()
    sizes = sizes or ChunkSettings()
    pages = load_pages(path.read_bytes(), path.suffix, ocr)
    document_id = identifier(tenant_id, source)
    revision = identifier([(p.page, p.method, p.content) for p in pages])
    parents, children, pending = [], [], []
    for page in pages:
        if page.method == "needs_ocr":
            pending.append(page.page)
            continue
        meta = dict(
            document_id=document_id,
            source=source,
            page=page.page,
            tenant_id=tenant_id,
            method=page.method,
        )
        for start, end in spans(page.content, sizes.parent_size):
            pid = identifier(document_id, revision, "parent", page.page, start, end)
            text = page.content[start:end]
            parents.append(
                Chunk(
                    **meta,
                    level="parent",
                    chunk_id=pid,
                    parent_id=None,
                    start=start,
                    end=end,
                    content=text,
                )
            )
            for left, right in spans(text, sizes.child_size):
                children.append(
                    Chunk(
                        **meta,
                        level="child",
                        parent_id=pid,
                        chunk_id=identifier(pid, "child", left, right),
                        start=start + left,
                        end=start + right,
                        content=text[left:right],
                    )
                )
    return DocumentPreview(
        document_id=document_id,
        source=source,
        tenant_id=tenant_id,
        revision=revision,
        sizes=sizes,
        page_count=len(pages) if path.suffix.lower() == ".pdf" else None,
        pending_ocr=pending,
        parents=parents,
        children=children,
    )
