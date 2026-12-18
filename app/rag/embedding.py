"""离线批量编码入口。让模型进程独立使用 GPU 环境，不改变 API 已锁定的依赖。"""

import json
import os
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class BGEConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env.bge", env_prefix="BGE_", extra="ignore")
    model_path: Path
    python: Path = Path(sys.executable)


class Embedding(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    dense: list[float] = Field(min_length=1024, max_length=1024)
    sparse: dict[int, float] = Field(min_length=1)
    tokens: int = Field(gt=0, le=512)

    @field_validator("dense")
    @classmethod
    def normalized(cls, value):
        if abs(sum(x * x for x in value) - 1) > 0.01:
            raise ValueError("Dense 向量未归一化")
        return value

    @field_validator("sparse")
    @classmethod
    def positive_weights(cls, value):
        if any(k < 0 or v <= 0 for k, v in value.items()):
            raise ValueError("无效的模型词项或权重")
        return value


class EncodingBatch(BaseModel):
    vectors: list[Embedding]
    device: str
    dtype: str
    load_seconds: float
    encode_seconds: float
    peak_gpu_mib: float
    peak_ram_mib: float | None


def encode(texts: list[str], config: BGEConfig | None = None) -> EncodingBatch:
    """一个批次只加载一次。输出顺序与输入一致，空文本或超长输入直接报错。"""
    if not texts or any(not t.strip() for t in texts):
        raise ValueError("请输入非空文本")
    cfg = config or BGEConfig()
    path = (ROOT / cfg.model_path).resolve()
    for name in ("pytorch_model.bin", "sparse_linear.pt", "config.json", "tokenizer.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"本地 BGE-M3 缺少 {name}")
    result = subprocess.run(
        [str(cfg.python), "-B", str(Path(__file__).with_name("bge_worker.py")), str(path)],
        input=json.dumps(texts),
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
    batch = EncodingBatch.model_validate_json(result.stdout)
    if len(batch.vectors) != len(texts):
        raise ValueError("编码条数与输入不符")
    return batch
