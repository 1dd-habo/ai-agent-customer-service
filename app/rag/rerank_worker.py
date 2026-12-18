"""单独进程加载 BGE Cross-Encoder。仅返回相关性和资源测量，不生成答案。"""

import json
import sys
from contextlib import redirect_stdout
from time import perf_counter


def run(path, pairs):
    import psutil
    import torch
    from FlagEmbedding import FlagReranker

    if not torch.cuda.is_available():
        raise RuntimeError("精排需要可用的 CUDA 环境")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model = FlagReranker(path, devices="cuda:0", use_fp16=True, trust_remote_code=False)
    torch.cuda.synchronize()
    ready = perf_counter()
    with torch.inference_mode():
        logits = model.compute_score(pairs, batch_size=1, max_length=512, normalize=False)
    torch.cuda.synchronize()
    end = perf_counter()
    param = next(model.model.parameters())
    if not param.is_cuda or param.dtype != torch.float16:
        raise RuntimeError("模型未按 CUDA FP16 执行")
    if isinstance(logits, (float, int)):
        logits = [logits]
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    return dict(
        logits=[float(n) for n in logits],
        device=str(param.device),
        dtype=str(param.dtype),
        load_seconds=round(ready - start, 3),
        inference_seconds=round(end - ready, 3),
        peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        peak_ram_mib=round(peak / 2**20, 1) if peak else None,
    )


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        result = run(sys.argv[1], json.load(sys.stdin))
    print(json.dumps(result, allow_nan=False))
