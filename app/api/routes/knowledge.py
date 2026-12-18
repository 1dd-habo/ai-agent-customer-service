"""只读示例预览，不允许请求方提供服务器路径或租户标识。"""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException

from app.rag.ingest import prepare_document
from app.rag.loader import DocumentError
from app.rag.models import DocumentPreview

router = APIRouter(prefix="/knowledge", tags=["Knowledge"])
DEMO_ROOT = Path(__file__).resolve().parents[3] / "data" / "knowledge"
Sample = Literal["x1-manual.pdf", "x1-spec.docx", "x1-policy.txt"]


@router.get("/preview/{sample}")
def preview(sample: Sample) -> DocumentPreview:
    """解析一份虚构样本，返回父子块和待 OCR 页。不会调用模型或写入数据库。"""
    try:
        return prepare_document(DEMO_ROOT / sample, root=DEMO_ROOT, tenant_id="demo")
    except (DocumentError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=500, detail="无法解析示例文件，请检查文档与切片配置"
        ) from exc
