"""用 BGE 交叉编码器重排 Hybrid 候选，保留阈值筛选前的完整排序。"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.rag.embedding import ROOT
from app.rag.retrieval import HybridHit


class RerankConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env.bge", env_prefix="BGE_", extra="ignore")
    python: Path = Path(sys.executable)
    reranker_path: Path
    reranker_top_n: int = Field(default=3, ge=1)
    reranker_threshold: float = Field(default=0.01, ge=0, le=1)


class ModelScores(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    logits: list[float]
    device: str
    dtype: str
    load_seconds: float
    inference_seconds: float
    peak_gpu_mib: float
    peak_ram_mib: float | None


class RankedHit(HybridHit):
    hybrid_rank: int
    rerank_rank: int
    logit: float
    rerank_score: float


class RerankResult(BaseModel):
    status: Literal["candidates", "insufficient"]
    message: str | None
    ranked: list[RankedHit]
    hits: list[RankedHit]


def rank_candidates(
    candidates: list[HybridHit], logits: list[float], *, top_n: int, threshold: float
) -> RerankResult:
    """以原始 logit 排序，同分沿用融合顺序。Sigmoid 分数仅表示相关性。"""
    if top_n < 1 or not 0 <= threshold <= 1:
        raise ValueError("需要正数 Top-N 和 [0,1] 范围的阈值")
    if len(candidates) != len(logits) or not all(math.isfinite(x) for x in logits):
        raise ValueError("模型输出数量不符或分数非法")
    order = sorted(range(len(logits)), key=lambda i: -logits[i])
    ranked = []
    for rank, i in enumerate(order, 1):
        z = math.exp(-abs(logits[i]))
        score = 1 / (1 + z) if logits[i] >= 0 else z / (1 + z)
        ranked.append(
            RankedHit(
                **candidates[i].model_dump(),
                hybrid_rank=i + 1,
                rerank_rank=rank,
                logit=logits[i],
                rerank_score=score,
            )
        )
    hits = [h for h in ranked[:top_n] if h.rerank_score >= threshold]
    return RerankResult(
        ranked=ranked,
        hits=hits,
        message=None if hits else "资料不足，请补充商品信息或转人工核实。",
        status="candidates" if hits else "insufficient",
    )


def rerank_batch(
    groups: list[tuple[str, list[HybridHit]]], config: RerankConfig
) -> tuple[list[RerankResult], ModelScores | None]:
    """一次加载处理多组请求。空召回直接返回资料不足，避免启动模型。"""
    pairs = [[query, h.content] for query, hits in groups for h in hits]
    scores = None
    logits = []
    if pairs:
        path = (ROOT / config.reranker_path).resolve()
        if not (path / "config.json").is_file():
            raise FileNotFoundError("请配置本地 BGE_RERANKER_PATH")
        process = subprocess.run(
            [
                str(config.python),
                "-B",
                str(Path(__file__).with_name("rerank_worker.py")),
                str(path),
            ],
            input=json.dumps(pairs),
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "PYTHONUTF8": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
            },
            check=True,
            timeout=300,
        )
        scores = ModelScores.model_validate_json(process.stdout)
        logits = scores.logits
        if len(logits) != len(pairs):
            raise ValueError("模型返回分数数量与候选数不符")
    offset = 0
    results = []
    for _, hits in groups:
        results.append(
            rank_candidates(
                hits,
                logits[offset : offset + len(hits)],
                top_n=config.reranker_top_n,
                threshold=config.reranker_threshold,
            )
        )
        offset += len(hits)
    return results, scores
