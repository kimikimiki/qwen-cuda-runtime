"""Combine two benchmark JSON files into a compact Markdown comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse custom/vLLM input files and the Markdown output path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom", default="benchmark/results/custom.json")
    parser.add_argument("--vllm", default="benchmark/results/vllm.json")
    parser.add_argument("--output", default="benchmark/results/comparison.md")
    return parser.parse_args()


def main() -> None:
    """Join cases by shape and report throughput ratio using median timings."""
    args = parse_args()
    custom = json.loads(Path(args.custom).read_text(encoding="utf-8"))
    vllm = json.loads(Path(args.vllm).read_text(encoding="utf-8"))
    vllm_cases = {
        (case["input_length"], case["output_length"]): case for case in vllm["cases"]
    }
    lines = [
        "| Input | Output | qwen-cuda-runtime tok/s | vLLM tok/s | Ratio |",
        "|---:|---:|---:|---:|---:|",
    ]
    for case in custom["cases"]:
        key = (case["input_length"], case["output_length"])
        reference = vllm_cases[key]
        custom_rate = case["output_tokens_per_second"]
        vllm_rate = reference["output_tokens_per_second"]
        lines.append(
            f"| {key[0]} | {key[1]} | {custom_rate:.2f} | {vllm_rate:.2f} | "
            f"{custom_rate / vllm_rate:.3f}x |"
        )
    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

