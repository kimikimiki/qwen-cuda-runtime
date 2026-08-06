"""Compare custom-runtime logits and greedy tokens with Hugging Face Qwen3."""

from __future__ import annotations

import argparse
import gc
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_cuda_runtime.model import QwenForCausalLM
from qwen_cuda_runtime.runtime import PagedKVCache


def parse_args() -> argparse.Namespace:
    """Parse the local checkpoint and validation sequence lengths."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--backend", choices=["native", "production"], default="native")
    parser.add_argument(
        "--weight-quantization",
        choices=["none", "lm_head_int8"],
        default="none",
    )
    return parser.parse_args()


def main() -> None:
    """Run each model separately to fit a 6 GB GPU and print comparable metrics."""
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = tokenizer("CUDA kernel optimization begins with measurement.", return_tensors="pt").input_ids.cuda()

    reference = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).cuda().eval()
    with torch.inference_mode():
        reference_output = reference.generate(
            prompt,
            max_new_tokens=args.decode_steps,
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=True,
        )
    reference_tokens = reference_output.sequences[0, prompt.size(1) :].cpu()
    reference_logits = reference_output.scores[0][0].float().cpu()
    del reference_output, reference
    gc.collect()
    torch.cuda.empty_cache()

    model = QwenForCausalLM.from_pretrained(
        args.model,
        attention_backend=args.backend,
        weight_quantization=args.weight_quantization,
    )
    cache = PagedKVCache.allocate(model.config, 1, 512, device="cuda")
    with torch.inference_mode():
        logits = model.prefill(prompt, cache)
        custom_logits = logits[0].float().cpu()
        token = logits.argmax(-1)
        custom_tokens = [int(token.item())]
        for _ in range(args.decode_steps - 1):
            token = model.decode(token.view(1, 1), cache).argmax(-1)
            custom_tokens.append(int(token.item()))

    difference = custom_logits - reference_logits
    result = {
        "top1_match": int(custom_logits.argmax()) == int(reference_logits.argmax()),
        "first_step_max_abs_error": float(difference.abs().max()),
        "first_step_mean_abs_error": float(difference.abs().mean()),
        "token_match_count": sum(
            left == right for left, right in zip(custom_tokens, reference_tokens.tolist())
        ),
        "decode_steps": args.decode_steps,
        "attention_backend": args.backend,
        "weight_quantization": args.weight_quantization,
        "reference_tokens": reference_tokens.tolist(),
        "custom_tokens": custom_tokens,
    }
    print(json.dumps(result, indent=2))
    if not result["top1_match"] or result["token_match_count"] < args.decode_steps - 1:
        raise SystemExit("Custom model failed the greedy-token validation threshold")


if __name__ == "__main__":
    main()
