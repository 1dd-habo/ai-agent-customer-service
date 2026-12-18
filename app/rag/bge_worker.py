"""独立 Python 进程，标准输入输出只传 JSON，不加载其他模型。"""

import json
import sys
from contextlib import redirect_stdout
from time import perf_counter


def run(path, texts):
    import psutil
    import torch
    from FlagEmbedding import BGEM3FlagModel

    if not torch.cuda.is_available():
        raise RuntimeError("此编码进程需要已验证的 CUDA 环境")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model = BGEM3FlagModel(
        path, devices="cuda:0", use_fp16=True, normalize_embeddings=True, trust_remote_code=False
    )
    lengths = [len(ids) for ids in model.tokenizer(texts, truncation=False)["input_ids"]]
    if max(lengths) > 512:
        raise ValueError("输入超过 512 tokens，请先缩短切片")
    torch.cuda.synchronize()
    ready = perf_counter()
    with torch.inference_mode():
        output = model.encode(
            texts,
            batch_size=1,
            max_length=512,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
    torch.cuda.synchronize()
    end = perf_counter()
    param = next(model.model.parameters())
    if not param.is_cuda or param.dtype != torch.float16:
        raise RuntimeError("模型未按 CUDA FP16 执行")
    vectors = [
        dict(dense=vec.tolist(), sparse={int(k): float(v) for k, v in weights.items()}, tokens=n)
        for vec, weights, n in zip(
            output["dense_vecs"], output["lexical_weights"], lengths, strict=True
        )
    ]
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    return dict(
        vectors=vectors,
        device=str(param.device),
        dtype=str(param.dtype),
        load_seconds=round(ready - start, 3),
        encode_seconds=round(end - ready, 3),
        peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        peak_ram_mib=round(peak / 2**20, 1) if peak else None,
    )


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        result = run(sys.argv[1], json.load(sys.stdin))
    print(json.dumps(result, allow_nan=False))
