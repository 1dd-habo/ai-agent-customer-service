"""只测数据契约与本地校验。模型推理由 scripts.check_embeddings 单独实测。"""

import pytest
from pydantic import ValidationError

from app.rag.embedding import BGEConfig, Embedding, encode


def test_wire_format():
    vector = Embedding(dense=[1.0] + [0.0] * 1023, sparse={23: 0.75}, tokens=2)
    restored = Embedding.model_validate_json(vector.model_dump_json())
    assert restored.sparse == {23: 0.75} and restored.dense == vector.dense


@pytest.mark.parametrize(
    "change",
    [
        {"dense": [1.0]},
        {"dense": [0.0] * 1024},
        {"sparse": {}},
        {"sparse": {1: float("nan")}},
        {"sparse": {1: -1}},
        {"tokens": 513},
    ],
)
def test_invalid_model_outputs(change):
    with pytest.raises(ValidationError):
        Embedding.model_validate(
            dict(dense=[1.0] + [0.0] * 1023, sparse={1: 0.2}, tokens=2) | change
        )


def test_offline_preconditions(tmp_path):
    config = BGEConfig(model_path=tmp_path, _env_file=None)
    with pytest.raises(ValueError):
        encode(["  "], config)
    with pytest.raises(FileNotFoundError, match="pytorch_model.bin"):
        encode(["X1"], config)
