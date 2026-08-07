#pragma once

#include <torch/extension.h>

/** Apply RMSNorm with FP32 reduction and an output dtype matching input. */
at::Tensor rms_norm_cuda(const at::Tensor& input, const at::Tensor& weight, double eps);

/** Add input into residual in-place, then return RMSNorm(residual). */
at::Tensor fused_add_rms_norm_cuda(
    const at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps);

/** Compute SiLU(gate) * up from a packed [gate, up] last dimension. */
at::Tensor silu_mul_cuda(const at::Tensor& gate_up);

/** Multiply one BF16 row by symmetric INT8 weights with 128-value group scales. */
at::Tensor w8a16_gemv_cuda(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& scales);

/** Fuse Q/K RMSNorm and RoPE, then append K/V into a paged cache. */
std::tuple<at::Tensor, at::Tensor> qk_norm_rope_cache_cuda(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& query_weight,
    const at::Tensor& key_weight,
    double epsilon,
    const at::Tensor& cos,
    const at::Tensor& sin,
    const at::Tensor& positions,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const at::Tensor& block_table,
    int64_t page_size);

/** Decode one token with online-softmax attention over a paged KV cache. */
at::Tensor paged_attention_cuda(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& block_table,
    const at::Tensor& context_lens,
    double scale,
    int64_t mode);
