"""Small, dependency-light configuration object for Qwen3 inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class QwenConfig:
    """Describe the subset of Qwen3 configuration needed by this runtime."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    eos_token_id: int
    bos_token_id: int
    torch_dtype: torch.dtype = torch.bfloat16

    @property
    def query_size(self) -> int:
        """Return the flattened query width produced by Q projection."""
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        """Return the flattened key or value width produced by one projection."""
        return self.num_key_value_heads * self.head_dim

    @property
    def attention_scale(self) -> float:
        """Return the standard scaled-dot-product attention multiplier."""
        return self.head_dim**-0.5

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> "QwenConfig":
        """Load and validate a Hugging Face Qwen3 `config.json`."""
        path = Path(model_path) / "config.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("model_type") != "qwen3":
            raise ValueError(f"Expected model_type='qwen3', got {data.get('model_type')!r}")
        if data.get("attention_bias", False):
            raise ValueError("This inference runtime currently supports bias-free Qwen3 checkpoints")
        dtype_name = str(data.get("torch_dtype", "bfloat16")).replace("torch.", "")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype_name)
        if dtype is None:
            raise ValueError(f"Only bfloat16 and float16 checkpoints are supported, got {dtype_name}")
        return cls(
            hidden_size=data["hidden_size"],
            intermediate_size=data["intermediate_size"],
            num_hidden_layers=data["num_hidden_layers"],
            num_attention_heads=data["num_attention_heads"],
            num_key_value_heads=data["num_key_value_heads"],
            head_dim=data.get("head_dim", data["hidden_size"] // data["num_attention_heads"]),
            vocab_size=data["vocab_size"],
            max_position_embeddings=data["max_position_embeddings"],
            rms_norm_eps=data.get("rms_norm_eps", 1e-6),
            rope_theta=float(data.get("rope_theta", 1_000_000.0)),
            eos_token_id=data["eos_token_id"],
            bos_token_id=data["bos_token_id"],
            torch_dtype=dtype,
        )

