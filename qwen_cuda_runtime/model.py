"""Inference-only Qwen3 model expressed with PyTorch modules and registered CUDA ops."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from . import ops
from .config import QwenConfig
from .runtime.cache import PagedKVCache


def quantize_weight_groups(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize each 128-value weight group to signed INT8 with an FP32 scale."""
    output_features, input_features = weight.shape
    grouped = weight.float().view(output_features, input_features // 128, 128)
    scales = grouped.abs().amax(dim=2).clamp_min(1e-8).div(127)
    quantized = torch.round(grouped / scales[:, :, None]).clamp(-127, 127)
    return quantized.to(torch.int8).view_as(weight).contiguous(), scales.contiguous()


class PackedLinear(nn.Module):
    """A bias-free inference linear whose packed weight is loaded explicitly."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        """Allocate an uninitialized packed weight on the target device."""
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype),
            requires_grad=False,
        )

    def forward(self, input: Tensor) -> Tensor:
        """Call PyTorch linear so CUDA dispatch reaches cuBLAS Tensor Cores."""
        return F.linear(input, self.weight)


class QwenMLP(nn.Module):
    """Qwen3 SwiGLU feed-forward network with packed gate/up projection."""

    def __init__(self, config: QwenConfig, device: torch.device | str) -> None:
        """Allocate the two GEMM weights needed by the packed MLP."""
        super().__init__()
        self.gate_up_proj = PackedLinear(
            config.hidden_size,
            config.intermediate_size * 2,
            device,
            config.torch_dtype,
        )
        self.down_proj = PackedLinear(
            config.intermediate_size,
            config.hidden_size,
            device,
            config.torch_dtype,
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Run packed gate/up GEMM, fused activation, then down projection."""
        gate_up = self.gate_up_proj(hidden_states)
        return self.down_proj(ops.silu_mul(gate_up))


class QwenAttention(nn.Module):
    """Grouped-query attention with packed QKV and paged decode cache access."""

    def __init__(
        self, config: QwenConfig, device: torch.device | str, attention_backend: str
    ) -> None:
        """Allocate packed projections and per-head Q/K normalization weights."""
        super().__init__()
        self.config = config
        self.attention_backend = attention_backend
        self.native_attention_mode = "auto"
        self.qkv_proj = PackedLinear(
            config.hidden_size,
            config.query_size + config.kv_size * 2,
            device,
            config.torch_dtype,
        )
        self.o_proj = PackedLinear(
            config.query_size,
            config.hidden_size,
            device,
            config.torch_dtype,
        )
        self.q_norm = nn.Parameter(
            torch.empty(config.head_dim, dtype=config.torch_dtype, device=device),
            requires_grad=False,
        )
        self.k_norm = nn.Parameter(
            torch.empty(config.head_dim, dtype=config.torch_dtype, device=device),
            requires_grad=False,
        )

    def _project_qkv(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project once and expose contiguous raw Q/K/V head views."""
        batch, tokens, _ = hidden_states.shape
        packed = self.qkv_proj(hidden_states)
        query, key, value = packed.split(
            [self.config.query_size, self.config.kv_size, self.config.kv_size], dim=-1
        )
        query = query.contiguous().view(
            batch, tokens, self.config.num_attention_heads, self.config.head_dim
        )
        key = key.contiguous().view(
            batch, tokens, self.config.num_key_value_heads, self.config.head_dim
        )
        value = value.contiguous().view(
            batch, tokens, self.config.num_key_value_heads, self.config.head_dim
        )
        return query, key, value

    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        cos: Tensor,
        sin: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        block_table: Tensor,
        context_lens: Tensor,
        page_size: int,
        prefill: bool,
    ) -> Tensor:
        """Run Flash SDPA for prefill or paged online-softmax attention for decode."""
        query, key, value = self._project_qkv(hidden_states)
        query, rotated_key = ops.qk_norm_rope_cache(
            query,
            key,
            value,
            self.q_norm,
            self.k_norm,
            self.config.rms_norm_eps,
            cos,
            sin,
            positions,
            key_cache,
            value_cache,
            block_table,
            page_size,
        )
        if prefill:
            attention = ops.flash_attention(
                query.transpose(1, 2),
                rotated_key.transpose(1, 2),
                value.transpose(1, 2),
                self.config.attention_scale,
            ).transpose(1, 2)
        elif self.attention_backend == "production":
            attention = ops.production_paged_attention(
                query,
                key_cache,
                value_cache,
                block_table,
                context_lens,
                self.config.attention_scale,
            )
        else:
            attention = ops.paged_attention(
                query,
                key_cache,
                value_cache,
                block_table,
                context_lens,
                self.config.attention_scale,
                self.native_attention_mode,
            )
        return self.o_proj(attention.flatten(2))


class QwenDecoderLayer(nn.Module):
    """One Qwen3 attention/MLP block with vLLM-style packed projections."""

    def __init__(
        self, config: QwenConfig, device: torch.device | str, attention_backend: str
    ) -> None:
        """Allocate attention, MLP, and the two layer-normalization weights."""
        super().__init__()
        self.self_attn = QwenAttention(config, device, attention_backend)
        self.mlp = QwenMLP(config, device)
        self.input_layernorm = nn.Parameter(
            torch.empty(config.hidden_size, dtype=config.torch_dtype, device=device),
            requires_grad=False,
        )
        self.post_attention_layernorm = nn.Parameter(
            torch.empty(config.hidden_size, dtype=config.torch_dtype, device=device),
            requires_grad=False,
        )


class SafeTensorReader:
    """Resolve tensor names across one or more Hugging Face safetensor shards."""

    def __init__(self, model_path: str | Path) -> None:
        """Open all local shards and build a key-to-reader lookup table."""
        files = sorted(Path(model_path).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors files found under {model_path}")
        self._readers = [safe_open(str(path), framework="pt", device="cpu") for path in files]
        self._key_to_reader = {
            key: reader for reader in self._readers for key in reader.keys()
        }

    def get(self, name: str) -> Tensor:
        """Return one CPU tensor by its complete checkpoint name."""
        try:
            return self._key_to_reader[name].get_tensor(name)
        except KeyError as error:
            raise KeyError(f"Checkpoint tensor not found: {name}") from error


class QwenForCausalLM(nn.Module):
    """Pure PyTorch Qwen3 graph specialized for low-latency CUDA inference."""

    def __init__(
        self,
        config: QwenConfig,
        device: torch.device | str = "cuda",
        attention_backend: str = "auto",
        weight_quantization: str = "none",
    ) -> None:
        """Allocate model storage directly on the inference GPU."""
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if weight_quantization not in {"none", "lm_head_int8"}:
            raise ValueError("weight_quantization must be none or lm_head_int8")
        self.weight_quantization = weight_quantization
        if attention_backend not in {"auto", "native", "production"}:
            raise ValueError("attention_backend must be auto, native, or production")
        self.attention_backend = (
            "production"
            if attention_backend == "auto" and ops.production_backend_available()
            else "native"
            if attention_backend == "auto"
            else attention_backend
        )
        if self.attention_backend == "production" and not ops.production_backend_available():
            raise RuntimeError("The production backend requires the optional vLLM package")
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            device=self.device,
            dtype=config.torch_dtype,
        )
        self.embed_tokens.weight.requires_grad_(False)
        self.register_buffer("lm_head_int8", None, persistent=False)
        self.register_buffer("lm_head_scale", None, persistent=False)
        self.layers = nn.ModuleList(
            [
                QwenDecoderLayer(config, self.device, self.attention_backend)
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = nn.Parameter(
            torch.empty(config.hidden_size, dtype=config.torch_dtype, device=self.device),
            requires_grad=False,
        )
        cos, sin = self._build_rope_tables()
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _build_rope_tables(self) -> tuple[Tensor, Tensor]:
        """Precompute Qwen's full-rotation cosine and sine rows once on the GPU."""
        frequency_ids = torch.arange(0, self.config.head_dim, 2, device=self.device, dtype=torch.float32)
        inverse_frequency = 1.0 / (
            self.config.rope_theta ** (frequency_ids / self.config.head_dim)
        )
        positions = torch.arange(
            self.config.max_position_embeddings, device=self.device, dtype=torch.float32
        )
        frequencies = torch.outer(positions, inverse_frequency)
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        return (
            embedding.cos().to(self.config.torch_dtype).contiguous(),
            embedding.sin().to(self.config.torch_dtype).contiguous(),
        )

    def set_native_attention_mode(self, mode: str) -> None:
        """Select the native short or long kernel before eager execution or capture."""
        if mode not in {"auto", "short", "long"}:
            raise ValueError("native attention mode must be auto, short, or long")
        for layer in self.layers:
            layer.self_attn.native_attention_mode = mode

    @torch.no_grad()
    def _prepare_w8a16_weights(self) -> None:
        """Build the accepted group-quantized copy of the tied LM head."""
        self.lm_head_int8, self.lm_head_scale = quantize_weight_groups(
            self.embed_tokens.weight
        )

    def _compute_logits(self, hidden_states: Tensor) -> Tensor:
        """Use W8A16 for one-row logits when enabled, otherwise preserve BF16 cuBLAS."""
        if self.lm_head_int8 is not None and hidden_states.numel() == self.config.hidden_size:
            return ops.w8a16_gemv(hidden_states, self.lm_head_int8, self.lm_head_scale)
        return F.linear(hidden_states, self.embed_tokens.weight)

    @torch.inference_mode()
    def load_weights(self, model_path: str | Path) -> None:
        """Pack Hugging Face Q/K/V and gate/up tensors while copying weights to CUDA."""
        reader = SafeTensorReader(model_path)

        def copy(target: Tensor, source: Tensor) -> None:
            """Copy one checkpoint tensor into preallocated GPU storage."""
            target.copy_(source.to(device=self.device, dtype=target.dtype))

        copy(self.embed_tokens.weight, reader.get("model.embed_tokens.weight"))
        copy(self.norm, reader.get("model.norm.weight"))
        for index, layer in enumerate(self.layers):
            prefix = f"model.layers.{index}"
            attention = layer.self_attn
            copy(
                attention.qkv_proj.weight,
                torch.cat(
                    (
                        reader.get(f"{prefix}.self_attn.q_proj.weight"),
                        reader.get(f"{prefix}.self_attn.k_proj.weight"),
                        reader.get(f"{prefix}.self_attn.v_proj.weight"),
                    ),
                    dim=0,
                ),
            )
            copy(attention.o_proj.weight, reader.get(f"{prefix}.self_attn.o_proj.weight"))
            copy(attention.q_norm, reader.get(f"{prefix}.self_attn.q_norm.weight"))
            copy(attention.k_norm, reader.get(f"{prefix}.self_attn.k_norm.weight"))
            copy(
                layer.mlp.gate_up_proj.weight,
                torch.cat(
                    (
                        reader.get(f"{prefix}.mlp.gate_proj.weight"),
                        reader.get(f"{prefix}.mlp.up_proj.weight"),
                    ),
                    dim=0,
                ),
            )
            copy(layer.mlp.down_proj.weight, reader.get(f"{prefix}.mlp.down_proj.weight"))
            copy(layer.input_layernorm, reader.get(f"{prefix}.input_layernorm.weight"))
            copy(
                layer.post_attention_layernorm,
                reader.get(f"{prefix}.post_attention_layernorm.weight"),
            )
        if self.weight_quantization != "none":
            self._prepare_w8a16_weights()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        device: torch.device | str = "cuda",
        attention_backend: str = "auto",
        weight_quantization: str = "none",
    ) -> "QwenForCausalLM":
        """Construct a model, load local safetensors, and switch to evaluation mode."""
        model = cls(
            QwenConfig.from_pretrained(model_path),
            device=device,
            attention_backend=attention_backend,
            weight_quantization=weight_quantization,
        )
        model.load_weights(model_path)
        return model.eval()

    def _forward_hidden(
        self,
        input_ids: Tensor,
        positions: Tensor,
        cache: PagedKVCache,
        context_lens: Tensor,
        prefill: bool,
    ) -> Tensor:
        """Evaluate all decoder layers while carrying one in-place residual buffer."""
        hidden_states = self.embed_tokens(input_ids)
        residual = hidden_states
        hidden_states = ops.rms_norm(
            hidden_states,
            self.layers[0].input_layernorm,
            self.config.rms_norm_eps,
        )
        for index, layer in enumerate(self.layers):
            if index > 0:
                hidden_states = ops.fused_add_rms_norm(
                    hidden_states,
                    residual,
                    layer.input_layernorm,
                    self.config.rms_norm_eps,
                )
            key_cache, value_cache = cache.layer(index)
            attention_output = layer.self_attn(
                hidden_states,
                positions,
                self.rope_cos,
                self.rope_sin,
                key_cache,
                value_cache,
                cache.block_table,
                context_lens,
                cache.page_size,
                prefill,
            )
            hidden_states = ops.fused_add_rms_norm(
                attention_output,
                residual,
                layer.post_attention_layernorm,
                self.config.rms_norm_eps,
            )
            hidden_states = layer.mlp(hidden_states)
        return ops.fused_add_rms_norm(
            hidden_states, residual, self.norm, self.config.rms_norm_eps
        )

    @torch.inference_mode()
    def prefill(self, input_ids: Tensor, cache: PagedKVCache) -> Tensor:
        """Process an equal-length prompt batch and return last-token FP32 logits."""
        if input_ids.dim() != 2 or input_ids.size(0) != cache.batch_size:
            raise ValueError("input_ids must be [cache.batch_size, prompt_tokens]")
        tokens = input_ids.size(1)
        if tokens <= 0 or tokens > cache.max_seq_len:
            raise ValueError("prompt length is outside the allocated cache range")
        if torch.any(cache.context_lens != 0):
            raise ValueError("prefill requires a reset cache")
        positions = torch.arange(tokens, device=input_ids.device, dtype=torch.int64).expand(
            input_ids.size(0), -1
        ).contiguous()
        context_lens = torch.full_like(cache.context_lens, tokens)
        hidden_states = self._forward_hidden(
            input_ids, positions, cache, context_lens, prefill=True
        )
        cache.context_lens.fill_(tokens)
        return self._compute_logits(hidden_states[:, -1])

    @torch.inference_mode()
    def decode(self, input_ids: Tensor, cache: PagedKVCache) -> Tensor:
        """Append one token per request and return next-token FP32 logits."""
        if input_ids.shape != (cache.batch_size, 1):
            raise ValueError("decode input_ids must have shape [cache.batch_size, 1]")
        positions = cache.context_lens.to(torch.int64).view(cache.batch_size, 1)
        context_lens = cache.context_lens + 1
        hidden_states = self._forward_hidden(
            input_ids, positions, cache, context_lens, prefill=False
        )
        cache.context_lens.add_(1)
        return self._compute_logits(hidden_states[:, 0])
