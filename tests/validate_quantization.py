"""Measure W8A16's incremental quality change against the exact BF16 runtime."""

from __future__ import annotations

import argparse
import gc
import json

import torch
from transformers import AutoTokenizer

from qwen_cuda_runtime.model import QwenForCausalLM
from qwen_cuda_runtime.runtime import PagedKVCache


PROMPTS = (
    "Explain why CUDA memory coalescing matters.",
    "用三句话解释什么是注意力机制。",
    "Write a Python function that computes Fibonacci numbers.",
    "Solve step by step: 37 * 48 =",
    "Compare FP16 and BF16 for neural network inference.",
)


def parse_args() -> argparse.Namespace:
    """Parse the local model path, quantization mode, and generation length."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--weight-quantization", choices=["lm_head_int8"], required=True
    )
    parser.add_argument("--decode-steps", type=int, default=32)
    return parser.parse_args()


@torch.inference_mode()
def run_prompts(
    model: QwenForCausalLM,
    tokenized_prompts: list[torch.Tensor],
    decode_steps: int,
    teacher_tokens: list[list[int]] | None = None,
) -> list[dict[str, object]]:
    """Collect predictions, optionally feeding an exact token at every decode step."""
    cache = PagedKVCache.allocate(model.config, 1, 512, device="cuda")
    results = []
    for prompt_index, prompt in enumerate(tokenized_prompts):
        cache.reset()
        logits = model.prefill(prompt, cache)
        first_logits = logits[0].float().cpu()
        prediction = logits.argmax(-1)
        predictions = [int(prediction.item())]
        for step in range(decode_steps - 1):
            if teacher_tokens is None:
                decode_input = prediction
            else:
                decode_input = torch.tensor(
                    [teacher_tokens[prompt_index][step]], device="cuda", dtype=torch.long
                )
            prediction = model.decode(decode_input.view(1, 1), cache).argmax(-1)
            predictions.append(int(prediction.item()))
        results.append({"logits": first_logits, "tokens": predictions})
    return results


def main() -> None:
    """Compare exact and quantized runs, print metrics, and enforce quality gates."""
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenized_prompts = [
        tokenizer(prompt, return_tensors="pt").input_ids.cuda() for prompt in PROMPTS
    ]

    exact_model = QwenForCausalLM.from_pretrained(
        args.model, attention_backend="production", weight_quantization="none"
    )
    exact = run_prompts(exact_model, tokenized_prompts, args.decode_steps)
    del exact_model
    gc.collect()
    torch.cuda.empty_cache()

    quantized_model = QwenForCausalLM.from_pretrained(
        args.model,
        attention_backend="production",
        weight_quantization=args.weight_quantization,
    )
    exact_tokens = [case["tokens"] for case in exact]
    quantized = run_prompts(
        quantized_model, tokenized_prompts, args.decode_steps, exact_tokens
    )

    token_matches = 0
    top1_matches = 0
    mean_errors = []
    max_errors = []
    total_tokens = len(PROMPTS) * args.decode_steps
    for exact_case, quantized_case in zip(exact, quantized):
        exact_logits = exact_case["logits"]
        quantized_logits = quantized_case["logits"]
        difference = (quantized_logits - exact_logits).abs()
        mean_errors.append(float(difference.mean()))
        max_errors.append(float(difference.max()))
        top1_matches += int(exact_logits.argmax() == quantized_logits.argmax())
        token_matches += sum(
            left == right
            for left, right in zip(exact_case["tokens"], quantized_case["tokens"])
        )

    result = {
        "weight_quantization": args.weight_quantization,
        "prompts": len(PROMPTS),
        "decode_steps": args.decode_steps,
        "top1_match_rate": top1_matches / len(PROMPTS),
        "teacher_forced_top1_match_rate": token_matches / total_tokens,
        "mean_first_step_absolute_error": sum(mean_errors) / len(mean_errors),
        "max_first_step_absolute_error": max(max_errors),
    }
    print(json.dumps(result, indent=2))
    if (
        result["top1_match_rate"] < 1.0
        or result["teacher_forced_top1_match_rate"] < 0.99
    ):
        raise SystemExit("Quantization failed the model-level quality threshold")


if __name__ == "__main__":
    main()
