"""Benchmark vLLM offline generation under the same batch-one token workload."""

from __future__ import annotations

import argparse
import os
from time import perf_counter

import torch

# vLLM's V2 runner requires UVA, which the current WSL CUDA driver does not expose.
os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")

from vllm import LLM, SamplingParams

from benchmark.common import assert_gpu_idle, summarize, synthetic_prompt, write_result


def parse_args() -> argparse.Namespace:
    """Parse benchmark lengths, repeat count, and output path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-lengths", type=int, nargs="+", default=[128, 1024])
    parser.add_argument("--output-length", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default="benchmark/results/vllm.json")
    return parser.parse_args()


def run_case(llm: LLM, prompt: list[int], params: SamplingParams) -> dict[str, float]:
    """Measure one fully synchronous vLLM offline request."""
    start = perf_counter()
    outputs = llm.generate(prompt, params, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    produced = len(outputs[0].outputs[0].token_ids)
    if produced != params.max_tokens:
        raise RuntimeError(f"vLLM produced {produced} tokens, expected {params.max_tokens}")
    return {"total_seconds": elapsed}


def main() -> None:
    """Initialize vLLM once, warm each shape, then collect repeated samples."""
    args = parse_args()
    assert_gpu_idle()
    max_model_len = max(args.input_lengths) + args.output_length + 16
    llm = LLM(
        model=args.model,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=max_model_len,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=False,
        disable_log_stats=True,
        seed=0,
    )
    params = SamplingParams(
        temperature=0.0,
        max_tokens=args.output_length,
        min_tokens=args.output_length,
        ignore_eos=True,
        detokenize=False,
    )

    cases = []
    for input_length in args.input_lengths:
        prompt = synthetic_prompt(input_length)
        run_case(llm, prompt, params)
        samples = [run_case(llm, prompt, params) for _ in range(args.repeats)]
        cases.append(
            {
                "input_length": input_length,
                "output_length": args.output_length,
                **summarize(samples, args.output_length),
                "samples": samples,
            }
        )
    result = {
        "runtime": "vllm",
        "model": args.model,
        "dtype": "bfloat16",
        "batch_size": 1,
        "cases": cases,
    }
    write_result(result, args.output)


if __name__ == "__main__":
    main()
