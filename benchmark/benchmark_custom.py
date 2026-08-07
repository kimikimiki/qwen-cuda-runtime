"""Benchmark qwen-cuda-runtime with the same token IDs used for vLLM."""

from __future__ import annotations

import argparse
from time import perf_counter

import torch

from benchmark.common import assert_gpu_idle, summarize, synthetic_prompt, write_result
from qwen_cuda_runtime.engine import CUDAGraphDecodeRunner
from qwen_cuda_runtime.model import QwenForCausalLM
from qwen_cuda_runtime.runtime import PagedKVCache


def parse_args() -> argparse.Namespace:
    """Parse benchmark lengths, repeat count, and output path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-lengths", type=int, nargs="+", default=[128, 1024])
    parser.add_argument("--output-length", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default="benchmark/results/custom.json")
    parser.add_argument("--backend", choices=["native", "production"], default="production")
    parser.add_argument(
        "--weight-quantization",
        choices=["none", "lm_head_int8"],
        default="none",
    )
    return parser.parse_args()


@torch.inference_mode()
def run_case(
    model: QwenForCausalLM,
    cache: PagedKVCache,
    graph_runner: CUDAGraphDecodeRunner,
    input_length: int,
    output_length: int,
) -> dict[str, float]:
    """Measure synchronized prefill and graph-replayed decode for one shape."""
    prompt = torch.tensor(
        [synthetic_prompt(input_length, model.config.vocab_size)],
        dtype=torch.long,
        device=model.device,
    )
    cache.reset()
    torch.cuda.synchronize(model.device)
    total_start = perf_counter()
    prefill_start = perf_counter()
    logits = model.prefill(prompt, cache)
    first_token = logits.argmax(-1)
    torch.cuda.synchronize(model.device)
    prefill_seconds = perf_counter() - prefill_start

    decode_start = perf_counter()
    graph_runner.generate(first_token, input_length, output_length)
    torch.cuda.synchronize(model.device)
    decode_seconds = perf_counter() - decode_start
    return {
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "total_seconds": perf_counter() - total_start,
        "decode_tokens_per_second": max(0, output_length - 1) / decode_seconds,
    }


def main() -> None:
    """Load once, warm each shape, then collect repeated custom-runtime samples."""
    args = parse_args()
    assert_gpu_idle()
    max_seq_len = max(args.input_lengths) + args.output_length + 16
    model = QwenForCausalLM.from_pretrained(
        args.model,
        attention_backend=args.backend,
        weight_quantization=args.weight_quantization,
    )
    cache = PagedKVCache.allocate(model.config, 1, max_seq_len, device=model.device)
    graph_runner = CUDAGraphDecodeRunner(model, cache)
    graph_runner.capture()

    cases = []
    for input_length in args.input_lengths:
        run_case(model, cache, graph_runner, input_length, args.output_length)
        samples = [
            run_case(model, cache, graph_runner, input_length, args.output_length)
            for _ in range(args.repeats)
        ]
        case = {
            "input_length": input_length,
            "output_length": args.output_length,
            **summarize(samples, args.output_length),
            "median_prefill_seconds": sorted(sample["prefill_seconds"] for sample in samples)[
                len(samples) // 2
            ],
            "median_decode_seconds": sorted(sample["decode_seconds"] for sample in samples)[
                len(samples) // 2
            ],
            "median_decode_tokens_per_second": sorted(
                sample["decode_tokens_per_second"] for sample in samples
            )[len(samples) // 2],
            "samples": samples,
        }
        cases.append(case)
    result = {
        "runtime": "qwen-cuda-runtime",
        "model": args.model,
        "dtype": "bfloat16",
        "batch_size": 1,
        "cuda_graph": True,
        "attention_backend": args.backend,
        "weight_quantization": args.weight_quantization,
        "cases": cases,
    }
    write_result(result, args.output)


if __name__ == "__main__":
    main()
