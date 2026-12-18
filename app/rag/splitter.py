"""先切父块，再在父块内切子块。区间均相对于清洗后的原页或全文。"""

import hashlib
import json
import re
from collections.abc import Iterator


def identifier(*parts: object) -> str:
    data = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def spans(text: str, limit: int) -> Iterator[tuple[int, int]]:
    """优先在窗口后半段按行、句子和词边界断开，无法断开时硬切。"""
    if limit < 1:
        raise ValueError("切片长度必须大于零")
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            lower = start + limit // 2
            # 末块过短时尽量把最后两块分得均衡些。
            target = (start + len(text)) // 2 if len(text) - end < limit // 4 else end
            for pattern in (r"\n\n", r"\n", r"[。！？；!?]|\.(?=\s)", r"\s"):
                candidates = [lower + m.end() for m in re.finditer(pattern, text[lower:end])]
                if candidates:
                    end = min(candidates, key=lambda pos: abs(target - pos))
                    break
        segment = text[start:end]
        if segment.strip():
            yield start + len(segment) - len(segment.lstrip()), start + len(segment.rstrip())
        start = end
