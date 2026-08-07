"""Benchmark the SM86 batch-one W8A16 GEMV against BF16 cuBLAS projections."""

from __future__ import annotations

import json
from statistics import median

import torch
import torch.nn.functional as F

from benchmark.common import assert_gpu_idle
from qwen_cuda_runtime import ops


QWEN_DECODE_SHAPES = {
    "qkv": (1024, 4096),
    "attention_output": (2048, 1024),
    "gate_up": (1024, 6144),
    "down": (3072, 1024),
    "lm_head": (1024, 151936),
}


def quantize_groups(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Create signed INT8 values and FP32 scales for 128-value weight groups."""
    output_features, input_features = weight.shape
    grouped = weight.float().view(output_features, input_features // 128, 128)
    scales = grouped.abs().amax(dim=2).clamp_min(1e-8).div(127)
    quantized = torch.round(grouped / scales[:, :, None]).clamp(-127, 127)
    return quantized.to(torch.int8).view_as(weight).contiguous(), scales.contiguous()


def measure_cuda(operation, warmup: int = 10, repeats: int = 30) -> float:
    """Return median end-to-end operator latency in milliseconds."""
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return median(samples)


def run_case(input_features: int, output_features: int) -> dict[str, float]:
    """Measure one projection and report output error introduced by quantization."""
    input = torch.randn(1, input_features, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(
        output_features, input_features, device="cuda", dtype=torch.bfloat16
    ) / input_features**0.5
    quantized, scales = quantize_groups(weight)
    reference = F.linear(input, weight)
    actual = ops.w8a16_gemv(input, quantized, scales)
    error = (actual.float() - reference.float()).abs()
    cublas_ms = measure_cuda(lambda: F.linear(input, weight))
    w8a16_ms = measure_cuda(lambda: ops.w8a16_gemv(input, quantized, scales))
    return {
        "cublas_bf16_ms": cublas_ms,
        "w8a16_ms": w8a16_ms,
        "speedup": cublas_ms / w8a16_ms,
        "mean_absolute_error": error.mean().item(),
        "max_absolute_error": error.max().item(),
    }


def main() -> None:
    """Run every Qwen3-0.6B decode projection on an otherwise idle GPU."""
    assert_gpu_idle()
    torch.manual_seed(31)
    cases = []
    for name, (input_features, output_features) in QWEN_DECODE_SHAPES.items():
        cases.append(
            {
                "projection": name,
                "input_features": input_features,
                "output_features": output_features,
                **run_case(input_features, output_features),
            }
        )
        torch.cuda.empty_cache()
    print("RESULT_JSON=" + json.dumps({"dtype": "w8a16", "cases": cases}))


if __name__ == "__main__":
    main()
