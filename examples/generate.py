"""Generate one answer with the local Qwen CUDA runtime."""

from __future__ import annotations

import argparse

from qwen_cuda_runtime import InferenceEngine


def parse_args() -> argparse.Namespace:
    """Parse the model path, prompt, and generation length."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local Hugging Face Qwen3 directory")
    parser.add_argument("--prompt", default="用三句话解释什么是 CUDA warp。")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--eager", action="store_true", help="Disable the CUDA Graph fast path")
    parser.add_argument("--backend", choices=["auto", "native", "production"], default="auto")
    parser.add_argument(
        "--weight-quantization", choices=["none", "lm_head_int8"], default="none"
    )
    return parser.parse_args()


def main() -> None:
    """Load the runtime, generate a greedy answer, and print phase throughput."""
    args = parse_args()
    engine = InferenceEngine.from_pretrained(
        args.model,
        max_seq_len=args.max_seq_len,
        use_cuda_graph=not args.eager,
        attention_backend=args.backend,
        weight_quantization=args.weight_quantization,
    )
    result = engine.generate(args.prompt, args.max_new_tokens, ignore_eos=args.eager is False)
    print(result.text)
    print(
        f"prefill={result.prefill_seconds * 1000:.2f} ms, "
        f"decode={result.decode_tokens_per_second:.2f} token/s"
    )


if __name__ == "__main__":
    main()
