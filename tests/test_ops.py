"""Numerical tests for every registered CUDA operator."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from qwen_cuda_runtime import ops


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def reference_rms_norm(input: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute the FP32 RMSNorm definition used as the test oracle."""
    normalized = input.float() * torch.rsqrt(input.float().square().mean(-1, keepdim=True) + eps)
    return (normalized * weight.float()).to(input.dtype)


@pytest.mark.parametrize("width", [128, 1024])
def test_rms_norm(width: int) -> None:
    """Check RMSNorm for both per-head and hidden-state widths."""
    torch.manual_seed(7)
    input = torch.randn(11, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    actual = ops.rms_norm(input, weight, 1e-6)
    expected = reference_rms_norm(input, weight, 1e-6)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def test_fused_add_rms_norm() -> None:
    """Verify both the normalized result and the in-place residual side effect."""
    torch.manual_seed(11)
    input = torch.randn(9, 1024, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(input)
    weight = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
    expected_residual = (input.float() + residual.float()).to(torch.bfloat16)
    expected = reference_rms_norm(expected_residual, weight, 1e-6)
    actual = ops.fused_add_rms_norm(input, residual, weight, 1e-6)
    torch.testing.assert_close(residual, expected_residual, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def test_silu_mul() -> None:
    """Compare packed SwiGLU activation against separate PyTorch operations."""
    torch.manual_seed(13)
    gate_up = torch.randn(19, 6144, device="cuda", dtype=torch.bfloat16)
    gate, up = gate_up.chunk(2, dim=-1)
    expected = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    actual = ops.silu_mul(gate_up)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_w8a16_gemv() -> None:
    """Check vectorized INT8 weights against explicit group dequantization."""
    torch.manual_seed(15)
    input = torch.randn(1, 1024, device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(-127, 128, (1024, 1024), device="cuda", dtype=torch.int8)
    scales = torch.rand(1024, 8, device="cuda", dtype=torch.float32) * 0.01
    dequantized = weight.float().view(1024, 8, 128) * scales[:, :, None]
    expected = F.linear(input.float(), dequantized.view(1024, 1024)).to(torch.bfloat16)
    actual = ops.w8a16_gemv(input, weight, scales)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=1e-1)


def rotate_half(input: torch.Tensor) -> torch.Tensor:
    """Return the Qwen/Llama half-rotation reference tensor."""
    first, second = input.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def test_qk_norm_rope_cache_and_paged_attention() -> None:
    """Validate fused Q/K normalization, cache writes, and decode attention."""
    torch.manual_seed(17)
    batch, tokens, query_heads, kv_heads, head_dim = 1, 19, 4, 2, 128
    page_size = 8
    pages = math.ceil(tokens / page_size)
    dtype = torch.bfloat16
    query = torch.randn(batch, tokens, query_heads, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(batch, tokens, kv_heads, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    query_weight = torch.randn(head_dim, device="cuda", dtype=dtype)
    key_weight = torch.randn(head_dim, device="cuda", dtype=dtype)
    positions = torch.arange(tokens, device="cuda", dtype=torch.long).view(1, -1)
    inverse = 1.0 / (10_000 ** (torch.arange(0, head_dim, 2, device="cuda") / head_dim))
    frequencies = torch.outer(torch.arange(tokens, device="cuda"), inverse)
    embedding = torch.cat((frequencies, frequencies), dim=-1)
    cos, sin = embedding.cos().to(dtype), embedding.sin().to(dtype)
    vector_width = 16 // torch.empty((), dtype=dtype).element_size()
    key_cache = torch.empty(
        pages,
        kv_heads,
        head_dim // vector_width,
        page_size,
        vector_width,
        device="cuda",
        dtype=dtype,
    )
    value_cache = torch.empty(
        pages, kv_heads, head_dim, page_size, device="cuda", dtype=dtype
    )
    block_table = torch.arange(pages, device="cuda", dtype=torch.int32).view(1, -1)

    rotated_query, rotated_key = ops.qk_norm_rope_cache(
        query,
        key,
        value,
        query_weight,
        key_weight,
        1e-6,
        cos,
        sin,
        positions,
        key_cache,
        value_cache,
        block_table,
        page_size,
    )
    normalized_query = reference_rms_norm(query, query_weight, 1e-6)
    normalized_key = reference_rms_norm(key, key_weight, 1e-6)
    expected_query = (
        normalized_query * cos[None, :, None, :]
        + rotate_half(normalized_query) * sin[None, :, None, :]
    )
    expected_key = (
        normalized_key * cos[None, :, None, :]
        + rotate_half(normalized_key) * sin[None, :, None, :]
    )
    torch.testing.assert_close(rotated_query, expected_query, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(rotated_key, expected_key, rtol=2e-2, atol=2e-2)
    unpacked_key = key_cache.permute(0, 3, 1, 2, 4).reshape(-1, kv_heads, head_dim)
    unpacked_value = value_cache.permute(0, 3, 1, 2).reshape(-1, kv_heads, head_dim)
    torch.testing.assert_close(unpacked_key[:tokens], expected_key[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(unpacked_value[:tokens], value[0], rtol=0, atol=0)

    decode_query = rotated_query[:, -1:].contiguous()
    context_lens = torch.tensor([tokens], device="cuda", dtype=torch.int32)
    actual = ops.paged_attention(
        decode_query,
        key_cache,
        value_cache,
        block_table,
        context_lens,
        head_dim**-0.5,
    )
    repeated_key = expected_key.repeat_interleave(query_heads // kv_heads, dim=2)
    repeated_value = value.repeat_interleave(query_heads // kv_heads, dim=2)
    scores = torch.einsum("bthd,bshd->bhts", decode_query.float(), repeated_key.float())
    probabilities = torch.softmax(scores * (head_dim**-0.5), dim=-1)
    expected = torch.einsum("bhts,bshd->bthd", probabilities, repeated_value.float()).to(dtype)
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
