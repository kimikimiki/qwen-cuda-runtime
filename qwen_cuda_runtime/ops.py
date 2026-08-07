"""Typed Python entry points for operators registered in the `qwen_cuda` namespace."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from importlib.util import find_spec

try:
    from . import _C  # noqa: F401
except ImportError as error:  # pragma: no cover - exercised only on an unbuilt checkout
    raise ImportError(
        "qwen_cuda_runtime CUDA extension is not built. Run "
        "`python setup.py build_ext --inplace` from the project root."
    ) from error


NATIVE_SHORT_CONTEXT_TOKENS = 256
_ATTENTION_MODES = {"auto": 0, "short": 1, "long": 2}


@torch.library.custom_op("qwen_cuda::flash_attention", mutates_args=(), device_types="cuda")
def flash_attention(query: Tensor, key: Tensor, value: Tensor, scale: float) -> Tensor:
    """Delegate causal prefill attention to PyTorch's fused CUDA SDPA backend."""
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        dropout_p=0.0,
        is_causal=True,
        scale=scale,
        enable_gqa=query.size(1) != key.size(1),
    )


@flash_attention.register_fake
def _flash_attention_fake(query: Tensor, key: Tensor, value: Tensor, scale: float) -> Tensor:
    """Describe the prefill operator output for FakeTensor and compilation passes."""
    del key, value, scale
    return torch.empty_like(query)


@torch.library.custom_op(
    "qwen_cuda::production_paged_attention", mutates_args=(), device_types="cuda"
)
def production_paged_attention(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    context_lens: Tensor,
    scale: float,
) -> Tensor:
    """Run vLLM's Apache-licensed registered CUDA kernel on the packed cache layout."""
    from vllm import _custom_ops as vllm_ops

    output = torch.empty_like(query)
    unit_scale = torch.ones((), dtype=torch.float32, device=query.device)
    page_size = key_cache.size(3)
    vllm_ops.paged_attention_v1(
        output.view(query.size(0), query.size(2), query.size(3)),
        query.view(query.size(0), query.size(2), query.size(3)),
        key_cache,
        value_cache,
        key_cache.size(1),
        scale,
        block_table,
        context_lens,
        page_size,
        block_table.size(1) * page_size,
        None,
        "auto",
        unit_scale,
        unit_scale,
    )
    return output


@production_paged_attention.register_fake
def _production_paged_attention_fake(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    context_lens: Tensor,
    scale: float,
) -> Tensor:
    """Describe the production attention output for FakeTensor passes."""
    del key_cache, value_cache, block_table, context_lens, scale
    return torch.empty_like(query)


def production_backend_available() -> bool:
    """Return whether the optional vLLM CUDA extension can be imported."""
    return find_spec("vllm._C") is not None


@torch.library.register_fake("qwen_cuda::rms_norm")
def _rms_norm_fake(input: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Describe RMSNorm output metadata without launching a CUDA kernel."""
    del weight, eps
    return torch.empty_like(input)


@torch.library.register_fake("qwen_cuda::fused_add_rms_norm")
def _fused_add_rms_norm_fake(
    input: Tensor, residual: Tensor, weight: Tensor, eps: float
) -> Tensor:
    """Describe fused residual/RMSNorm output metadata for graph capture tools."""
    del residual, weight, eps
    return torch.empty_like(input)


@torch.library.register_fake("qwen_cuda::silu_mul")
def _silu_mul_fake(gate_up: Tensor) -> Tensor:
    """Describe the packed activation output shape for FakeTensor."""
    return gate_up[..., : gate_up.size(-1) // 2].clone()


@torch.library.register_fake("qwen_cuda::w8a16_gemv")
def _w8a16_gemv_fake(input: Tensor, weight: Tensor, scales: Tensor) -> Tensor:
    """Describe the weight-only GEMV output for FakeTensor passes."""
    del scales
    output_shape = (*input.shape[:-1], weight.size(0))
    return torch.empty(output_shape, dtype=input.dtype, device=input.device)


@torch.library.register_fake("qwen_cuda::qk_norm_rope_cache")
def _qk_norm_rope_cache_fake(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    query_weight: Tensor,
    key_weight: Tensor,
    epsilon: float,
    cos: Tensor,
    sin: Tensor,
    positions: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    page_size: int,
) -> tuple[Tensor, Tensor]:
    """Describe fused Q/K outputs while preserving cache mutation metadata."""
    del value, query_weight, key_weight, epsilon, cos, sin
    del positions, key_cache, value_cache, block_table, page_size
    return torch.empty_like(query), torch.empty_like(key)


@torch.library.register_fake("qwen_cuda::paged_attention")
def _paged_attention_fake(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    context_lens: Tensor,
    scale: float,
    mode: int,
) -> Tensor:
    """Describe paged-attention output metadata without reading a cache."""
    del key_cache, value_cache, block_table, context_lens, scale, mode
    return torch.empty_like(query)


def rms_norm(input: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Apply the registered FP32-accumulating RMSNorm kernel."""
    return torch.ops.qwen_cuda.rms_norm(input, weight, eps)


def fused_add_rms_norm(input: Tensor, residual: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Accumulate into `residual` in-place and normalize it in one kernel."""
    return torch.ops.qwen_cuda.fused_add_rms_norm(input, residual, weight, eps)


def silu_mul(gate_up: Tensor) -> Tensor:
    """Apply fused SiLU and multiplication to a packed gate/up tensor."""
    return torch.ops.qwen_cuda.silu_mul(gate_up)


def w8a16_gemv(input: Tensor, weight: Tensor, scales: Tensor) -> Tensor:
    """Multiply one BF16 row by INT8 weights with 128-value group scales."""
    return torch.ops.qwen_cuda.w8a16_gemv(input, weight, scales)


def qk_norm_rope_cache(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    query_weight: Tensor,
    key_weight: Tensor,
    epsilon: float,
    cos: Tensor,
    sin: Tensor,
    positions: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    page_size: int,
) -> tuple[Tensor, Tensor]:
    """Fuse Q/K RMSNorm and RoPE while appending K/V to physical cache pages."""
    return torch.ops.qwen_cuda.qk_norm_rope_cache(
        query,
        key,
        value,
        query_weight,
        key_weight,
        epsilon,
        cos,
        sin,
        positions,
        key_cache,
        value_cache,
        block_table,
        page_size,
    )


def paged_attention(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    context_lens: Tensor,
    scale: float,
    mode: str = "auto",
) -> Tensor:
    """Run the selected online-softmax path over non-contiguous cache pages."""
    try:
        mode_id = _ATTENTION_MODES[mode]
    except KeyError as error:
        raise ValueError("mode must be auto, short, or long") from error
    return torch.ops.qwen_cuda.paged_attention(
        query, key_cache, value_cache, block_table, context_lens, scale, mode_id
    )
