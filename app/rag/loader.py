"""按文档格式提取正文；无文本层的 PDF 页交给可选 OCR 适配器。"""

import re
import unicodedata
from collections.abc import Callable
from io import BytesIO
from zipfile import BadZipFile

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.rag.models import DocumentPage

# 参数为整份 PDF 字节和从 1 开始的物理页码，由适配器决定怎样渲染。
OCR = Callable[[bytes, int], str]


class DocumentError(ValueError):
    """不支持的格式、不可读或无正文的文档。"""


def clean_text(text: str) -> str:
    """保留型号大小写、数字单位、段落和表格分隔符。"""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\u200b\ufeff]", "", text)
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _word_text(raw: bytes) -> str:
    # 按正文顺序访问段落和表格，避免把所有表格挪到文末。
    lines = []
    for block in Document(BytesIO(raw)).iter_inner_content():
        if isinstance(block, Paragraph):
            lines.append(block.text)
        elif isinstance(block, Table):
            for row in block.rows:
                lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(lines)


def _pdf_pages(raw: bytes, ocr: OCR | None) -> list[DocumentPage]:
    reader = PdfReader(BytesIO(raw))
    if reader.is_encrypted:
        raise DocumentError("请提供已解密的 PDF")
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        method = "text"
        if not text:
            text = clean_text(ocr(raw, number)) if ocr else ""
            method = "ocr" if text else "needs_ocr"
        pages.append(DocumentPage(page=number, content=text, method=method))
    if not pages:
        raise DocumentError("PDF 没有页面")
    return pages


def load_pages(raw: bytes, suffix: str, ocr: OCR | None = None) -> list[DocumentPage]:
    suffix = suffix.lower()
    try:
        if suffix == ".pdf":
            return _pdf_pages(raw, ocr)
        if suffix == ".docx":
            text = _word_text(raw)
        elif suffix == ".txt":
            encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            text = raw.decode(encoding)
        else:
            raise DocumentError("仅支持 .pdf、.docx、.txt，旧版 .doc 请先另存为 .docx")
    except UnicodeDecodeError as exc:
        raise DocumentError("文本解码失败，请转换为 UTF-8") from exc
    except (BadZipFile, XMLSyntaxError, KeyError, PyPdfError) as exc:
        raise DocumentError("文档损坏或格式与扩展名不一致") from exc
    content = clean_text(text)
    if not content:
        raise DocumentError("文档没有可提取的正文")
    # DOCX 与 TXT 没有稳定的物理页码，使用文档内字符区间定位。
    return [DocumentPage(page=None, content=content)]
