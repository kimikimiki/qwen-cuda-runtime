"""High-level text generation and CUDA Graph orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from transformers import AutoTokenizer

from . import ops
from .model import QwenForCausalLM
from .runtime.cache import PagedKVCache


@dataclass(frozen=True)
class GenerationResult:
    """Return generated text, token IDs, and separately measured phase timings."""

    text: str
    token_ids: list[int]
    prefill_seconds: float
    decode_seconds: float

    @property
    def decode_tokens_per_second(self) -> float:
        """Compute decode throughput without counting the first prefill-produced token."""
        decode_tokens = max(0, len(self.token_ids) - 1)
        return decode_tokens / self.decode_seconds if self.decode_seconds > 0 else 0.0


class CUDAGraphDecodeRunner:
    """Capture a batch-one decode step whose token and sequence length stay on GPU."""

    def __init__(self, model: QwenForCausalLM, cache: PagedKVCache) -> None:
        """Prepare static graph inputs and a device-side token history."""
        if cache.batch_size != 1:
            raise ValueError("The CUDA Graph fast path currently supports batch_size=1")
        self.model = model
        self.cache = cache
        self.input_ids = torch.zeros((1, 1), dtype=torch.long, device=model.device)
        self.token_history = torch.zeros(
            cache.max_seq_len, dtype=torch.long, device=model.device
        )
        self.graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self.logits: dict[str, Tensor] = {}
        self.next_tokens: dict[str, Tensor] = {}
        self._captured = False

    @torch.inference_mode()
    def capture(self) -> None:
        """Capture separate short/long native graphs, then restore empty state."""
        if self._captured:
            return
        modes = ["short", "long"] if self.model.attention_backend == "native" else ["auto"]
        for mode in modes:
            self.model.set_native_attention_mode(mode)
            self.cache.reset()
            for _ in range(3):
                self.model.decode(self.input_ids, self.cache)
            torch.cuda.synchronize(self.model.device)
            self.cache.reset()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                logits = self.model.decode(self.input_ids, self.cache)
                next_token = torch.argmax(logits, dim=-1)
                # The decode step has advanced context_lens to the next output slot.
                write_index = self.cache.context_lens.to(torch.long)
                self.token_history.scatter_(0, write_index, next_token)
                self.input_ids.copy_(next_token.view(1, 1))
            self.graphs[mode] = graph
            self.logits[mode] = logits
            self.next_tokens[mode] = next_token

        self.model.set_native_attention_mode("auto")
        self.cache.reset()
        self.token_history.zero_()
        self.input_ids.zero_()
        self._captured = True

    @torch.inference_mode()
    def generate(self, first_token: Tensor, prompt_length: int, new_tokens: int) -> Tensor:
        """Replay without host synchronization and return all generated token IDs."""
        if not self._captured:
            self.capture()
        if new_tokens <= 0:
            return torch.empty(0, dtype=torch.long)
        if prompt_length + new_tokens > self.cache.max_seq_len:
            raise ValueError("prompt plus output exceeds allocated cache length")
        self.input_ids.copy_(first_token.view(1, 1))
        self.token_history[prompt_length].copy_(first_token.view(()))
        for step in range(new_tokens - 1):
            if self.model.attention_backend == "native":
                context = prompt_length + step + 1
                mode = "short" if context <= ops.NATIVE_SHORT_CONTEXT_TOKENS else "long"
            else:
                mode = "auto"
            self.graphs[mode].replay()
        return self.token_history[prompt_length : prompt_length + new_tokens].cpu()


class InferenceEngine:
    """Own a model, tokenizer, paged cache, and optional CUDA Graph decode runner."""

    def __init__(
        self,
        model: QwenForCausalLM,
        tokenizer,
        max_seq_len: int = 2048,
        page_size: int = 16,
        use_cuda_graph: bool = True,
    ) -> None:
        """Allocate batch-one runtime state for low-latency generation."""
        self.model = model
        self.tokenizer = tokenizer
        self.cache = PagedKVCache.allocate(
            model.config,
            batch_size=1,
            max_seq_len=max_seq_len,
            page_size=page_size,
            device=model.device,
        )
        self.graph_runner = (
            CUDAGraphDecodeRunner(model, self.cache) if use_cuda_graph else None
        )

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        max_seq_len: int = 2048,
        page_size: int = 16,
        use_cuda_graph: bool = True,
        device: str | torch.device = "cuda",
        attention_backend: str = "auto",
        weight_quantization: str = "none",
    ) -> "InferenceEngine":
        """Load local weights and tokenizer, then create an inference engine."""
        model = QwenForCausalLM.from_pretrained(
            model_path,
            device=device,
            attention_backend=attention_backend,
            weight_quantization=weight_quantization,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        return cls(model, tokenizer, max_seq_len, page_size, use_cuda_graph)

    def encode_chat(self, prompt: str) -> Tensor:
        """Apply Qwen's chat template and return a batch-one CUDA token tensor."""
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = self.tokenizer(text, return_tensors="pt").input_ids
        return encoded.to(self.model.device)

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        ignore_eos: bool = False,
    ) -> GenerationResult:
        """Greedily generate text and report synchronized prefill/decode timings."""
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        input_ids = self.encode_chat(prompt)
        if input_ids.size(1) + max_new_tokens > self.cache.max_seq_len:
            raise ValueError("prompt plus output exceeds max_seq_len")

        if self.graph_runner is not None and ignore_eos:
            self.graph_runner.capture()
        self.cache.reset()
        torch.cuda.synchronize(self.model.device)
        start = perf_counter()
        logits = self.model.prefill(input_ids, self.cache)
        first_token = torch.argmax(logits, dim=-1)
        torch.cuda.synchronize(self.model.device)
        prefill_seconds = perf_counter() - start

        if self.graph_runner is not None and ignore_eos:
            start = perf_counter()
            token_tensor = self.graph_runner.generate(
                first_token, input_ids.size(1), max_new_tokens
            )
            torch.cuda.synchronize(self.model.device)
            decode_seconds = perf_counter() - start
            token_ids = token_tensor.tolist()
        else:
            token_ids = [int(first_token.item())]
            current = first_token.view(1, 1)
            torch.cuda.synchronize(self.model.device)
            start = perf_counter()
            for _ in range(max_new_tokens - 1):
                current = torch.argmax(self.model.decode(current, self.cache), dim=-1)
                token_id = int(current.item())
                token_ids.append(token_id)
                if not ignore_eos and token_id == self.model.config.eos_token_id:
                    break
                current = current.view(1, 1)
            torch.cuda.synchronize(self.model.device)
            decode_seconds = perf_counter() - start

        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return GenerationResult(text, token_ids, prefill_seconds, decode_seconds)
