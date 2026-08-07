#include "common.cuh"
#include "ops.h"

namespace qwen_cuda {

constexpr int kQwenHeadDim = 128;
constexpr int kValuesPerLane = kQwenHeadDim / kWarpSize;
constexpr int kWarpsPerBlock = 4;
constexpr unsigned kFullWarpMask = 0xffffffff;

/** Load one head into registers and return its FP32 inverse RMS. */
template <typename scalar_t>
__device__ __forceinline__ float load_head_and_inverse_rms(
    const scalar_t* __restrict__ input,
    int lane,
    float epsilon,
    float (&values)[kValuesPerLane]) {
  float square_sum = 0.0F;
#pragma unroll
  for (int item = 0; item < kValuesPerLane; ++item) {
    values[item] = to_float(input[lane + item * kWarpSize]);
    square_sum = fmaf(values[item], values[item], square_sum);
  }

  // Only lane zero owns the complete reduction; broadcast it before scaling.
  square_sum = warp_sum(square_sum);
  square_sum = __shfl_sync(kFullWarpMask, square_sum, 0);
  return rsqrtf(square_sum / static_cast<float>(kQwenHeadDim) + epsilon);
}

/** Apply RMSNorm and Qwen's half-vector RoPE to four lane-local values. */
template <typename scalar_t>
__device__ __forceinline__ void normalize_and_rotate(
    const float (&values)[kValuesPerLane],
    const scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ cos,
    const scalar_t* __restrict__ sin,
    int lane,
    float inverse_rms,
    scalar_t (&rotated)[kValuesPerLane]) {
  float normalized[kValuesPerLane];
#pragma unroll
  for (int item = 0; item < kValuesPerLane; ++item) {
    const int dim = lane + item * kWarpSize;
    normalized[item] = values[item] * inverse_rms * to_float(weight[dim]);
  }

  // Items 0/2 and 1/3 are exactly 64 elements apart for head_dim=128.
#pragma unroll
  for (int item = 0; item < kValuesPerLane; ++item) {
    const int dim = lane + item * kWarpSize;
    const int paired_item = item ^ 2;
    const float paired = item < 2 ? -normalized[paired_item] : normalized[paired_item];
    const float value = normalized[item] * to_float(cos[dim]) + paired * to_float(sin[dim]);
    rotated[item] = from_float<scalar_t>(value);
  }
}

/** Normalize and rotate one query head per warp. */
template <typename scalar_t>
__global__ void q_norm_rope_kernel(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ cos,
    const scalar_t* __restrict__ sin,
    const int64_t* __restrict__ positions,
    scalar_t* __restrict__ rotated_query,
    int tokens,
    int query_heads,
    int max_positions,
    int64_t total_heads,
    float epsilon) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t head_instance = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (head_instance >= total_heads) {
    return;
  }

  const int token = (head_instance / query_heads) % tokens;
  const int sample = head_instance / (static_cast<int64_t>(tokens) * query_heads);
  const int64_t position = positions[static_cast<int64_t>(sample) * tokens + token];
  if (position < 0 || position >= max_positions) {
    return;
  }

  const scalar_t* input = query + head_instance * kQwenHeadDim;
  const scalar_t* cos_row = cos + position * kQwenHeadDim;
  const scalar_t* sin_row = sin + position * kQwenHeadDim;
  scalar_t* output = rotated_query + head_instance * kQwenHeadDim;
  float values[kValuesPerLane];
  scalar_t rotated[kValuesPerLane];
  const float inverse_rms = load_head_and_inverse_rms(input, lane, epsilon, values);
  normalize_and_rotate(values, weight, cos_row, sin_row, lane, inverse_rms, rotated);

#pragma unroll
  for (int item = 0; item < kValuesPerLane; ++item) {
    output[lane + item * kWarpSize] = rotated[item];
  }
}

/** Normalize/rotate one key head and append the matching K/V cache entry. */
template <typename scalar_t>
__global__ void k_norm_rope_cache_kernel(
    const scalar_t* __restrict__ key,
    const scalar_t* __restrict__ value,
    const scalar_t* __restrict__ weight,
    const scalar_t* __restrict__ cos,
    const scalar_t* __restrict__ sin,
    const int64_t* __restrict__ positions,
    scalar_t* __restrict__ rotated_key,
    scalar_t* __restrict__ key_cache,
    scalar_t* __restrict__ value_cache,
    const int32_t* __restrict__ block_table,
    int tokens,
    int key_heads,
    int page_size,
    int max_pages,
    int max_positions,
    int cache_blocks,
    int cache_vector_width,
    int64_t total_heads,
    float epsilon) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t head_instance = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (head_instance >= total_heads) {
    return;
  }

  const int head = head_instance % key_heads;
  const int token = (head_instance / key_heads) % tokens;
  const int sample = head_instance / (static_cast<int64_t>(tokens) * key_heads);
  const int64_t position = positions[static_cast<int64_t>(sample) * tokens + token];
  if (position < 0 || position >= max_positions) {
    return;
  }

  const int logical_page = static_cast<int>(position / page_size);
  if (logical_page >= max_pages) {
    return;
  }
  const int physical_page = block_table[static_cast<int64_t>(sample) * max_pages + logical_page];
  if (physical_page < 0 || physical_page >= cache_blocks) {
    return;
  }

  const scalar_t* key_input = key + head_instance * kQwenHeadDim;
  const scalar_t* value_input = value + head_instance * kQwenHeadDim;
  const scalar_t* cos_row = cos + position * kQwenHeadDim;
  const scalar_t* sin_row = sin + position * kQwenHeadDim;
  scalar_t* key_output = rotated_key + head_instance * kQwenHeadDim;
  const int page_offset = position % page_size;
  float values[kValuesPerLane];
  scalar_t rotated[kValuesPerLane];
  const float inverse_rms = load_head_and_inverse_rms(key_input, lane, epsilon, values);
  normalize_and_rotate(values, weight, cos_row, sin_row, lane, inverse_rms, rotated);

  // Each lane writes four dimensions to both the contiguous prefill result and cache layouts.
#pragma unroll
  for (int item = 0; item < kValuesPerLane; ++item) {
    const int dim = lane + item * kWarpSize;
    const int64_t key_cache_index =
        (((((static_cast<int64_t>(physical_page) * key_heads + head) *
             (kQwenHeadDim / cache_vector_width) +
             dim / cache_vector_width) *
            page_size +
            page_offset) *
           cache_vector_width) +
         dim % cache_vector_width);
    const int64_t value_cache_index =
        (((static_cast<int64_t>(physical_page) * key_heads + head) * kQwenHeadDim + dim) *
         page_size) +
        page_offset;
    key_output[dim] = rotated[item];
    key_cache[key_cache_index] = rotated[item];
    value_cache[value_cache_index] = value_input[dim];
  }
}

/** Validate tensors shared by the fused Q/K normalization and cache operator. */
void check_qk_norm_rope_cache_inputs(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& query_weight,
    const at::Tensor& key_weight,
    const at::Tensor& cos,
    const at::Tensor& sin,
    const at::Tensor& positions,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& block_table,
    int64_t page_size) {
  for (const auto& named : {std::pair<const at::Tensor&, const char*>(query, "query"),
                            {key, "key"},
                            {value, "value"},
                            {query_weight, "query_weight"},
                            {key_weight, "key_weight"},
                            {cos, "cos"},
                            {sin, "sin"},
                            {positions, "positions"},
                            {key_cache, "key_cache"},
                            {value_cache, "value_cache"},
                            {block_table, "block_table"}}) {
    check_cuda_contiguous(named.first, named.second);
  }

  TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
              "query, key and value must have shape [batch, tokens, heads, head_dim]");
  TORCH_CHECK(key.sizes() == value.sizes(), "key and value shapes must match");
  TORCH_CHECK(query.size(0) == key.size(0) && query.size(1) == key.size(1) &&
                  query.size(3) == key.size(3),
              "query and key batch, token and head dimensions must match");
  TORCH_CHECK(query.size(3) == kQwenHeadDim,
              "the optimized Qwen3-0.6B path requires head_dim=128");
  TORCH_CHECK(query_weight.sizes() == at::IntArrayRef({kQwenHeadDim}) &&
                  key_weight.sizes() == at::IntArrayRef({kQwenHeadDim}),
              "Q/K RMSNorm weights must have shape [128]");
  TORCH_CHECK(cos.dim() == 2 && sin.sizes() == cos.sizes() &&
                  cos.size(1) == kQwenHeadDim,
              "cos and sin must have shape [max_positions, 128]");
  TORCH_CHECK(positions.dim() == 2 && positions.size(0) == query.size(0) &&
                  positions.size(1) == query.size(1) &&
                  positions.scalar_type() == at::ScalarType::Long,
              "positions must be int64 with shape [batch, tokens]");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == query.size(0) &&
                  block_table.scalar_type() == at::ScalarType::Int,
              "block_table must be int32 with shape [batch, max_pages]");
  TORCH_CHECK(query.scalar_type() == at::ScalarType::Half ||
                  query.scalar_type() == at::ScalarType::BFloat16,
              "the fused operator supports FP16 and BF16 only");
  TORCH_CHECK(query.scalar_type() == key.scalar_type() &&
                  key.scalar_type() == value.scalar_type() &&
                  value.scalar_type() == query_weight.scalar_type() &&
                  query_weight.scalar_type() == key_weight.scalar_type() &&
                  key_weight.scalar_type() == cos.scalar_type() &&
                  cos.scalar_type() == sin.scalar_type() &&
                  sin.scalar_type() == key_cache.scalar_type() &&
                  key_cache.scalar_type() == value_cache.scalar_type(),
              "all floating-point tensors must have the same dtype");
  TORCH_CHECK(page_size > 0, "page_size must be positive");
  TORCH_CHECK(key_cache.dim() == 5,
              "key_cache must be [blocks, kv_heads, head_dim/x, page_size, x]");
  TORCH_CHECK(value_cache.dim() == 4,
              "value_cache must be [blocks, kv_heads, head_dim, page_size]");
  const int cache_vector_width = 16 / key_cache.element_size();
  TORCH_CHECK(key_cache.size(0) == value_cache.size(0) &&
                  key_cache.size(1) == key.size(2) && value_cache.size(1) == key.size(2) &&
                  key_cache.size(2) * key_cache.size(4) == kQwenHeadDim &&
                  value_cache.size(2) == kQwenHeadDim && key_cache.size(3) == page_size &&
                  value_cache.size(3) == page_size && key_cache.size(4) == cache_vector_width,
              "packed cache layout does not match the key/value tensors");
}

}  // namespace qwen_cuda

/** Launch fused Q/K RMSNorm, RoPE, and paged KV-cache writes. */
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
    int64_t page_size) {
  qwen_cuda::check_qk_norm_rope_cache_inputs(
      query,
      key,
      value,
      query_weight,
      key_weight,
      cos,
      sin,
      positions,
      key_cache,
      value_cache,
      block_table,
      page_size);
  TORCH_CHECK(epsilon > 0.0, "epsilon must be positive");

  c10::cuda::CUDAGuard guard(query.device());
  auto rotated_query = at::empty_like(query);
  auto rotated_key = at::empty_like(key);
  const int batch = query.size(0);
  const int tokens = query.size(1);
  const int query_heads = query.size(2);
  const int key_heads = key.size(2);
  const int64_t total_query_heads = static_cast<int64_t>(batch) * tokens * query_heads;
  const int64_t total_key_heads = static_cast<int64_t>(batch) * tokens * key_heads;
  const int query_blocks =
      (total_query_heads + qwen_cuda::kWarpsPerBlock - 1) / qwen_cuda::kWarpsPerBlock;
  const int key_blocks =
      (total_key_heads + qwen_cuda::kWarpsPerBlock - 1) / qwen_cuda::kWarpsPerBlock;
  const int cache_vector_width = 16 / key_cache.element_size();
  const auto stream = at::cuda::getCurrentCUDAStream(query.get_device());

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      query.scalar_type(),
      "qwen_cuda_qk_norm_rope_cache",
      [&] {
        qwen_cuda::q_norm_rope_kernel<scalar_t>
            <<<query_blocks, qwen_cuda::kWarpsPerBlock * qwen_cuda::kWarpSize, 0, stream>>>(
                query.data_ptr<scalar_t>(),
                query_weight.data_ptr<scalar_t>(),
                cos.data_ptr<scalar_t>(),
                sin.data_ptr<scalar_t>(),
                positions.data_ptr<int64_t>(),
                rotated_query.data_ptr<scalar_t>(),
                tokens,
                query_heads,
                cos.size(0),
                total_query_heads,
                static_cast<float>(epsilon));
        qwen_cuda::k_norm_rope_cache_kernel<scalar_t>
            <<<key_blocks, qwen_cuda::kWarpsPerBlock * qwen_cuda::kWarpSize, 0, stream>>>(
                key.data_ptr<scalar_t>(),
                value.data_ptr<scalar_t>(),
                key_weight.data_ptr<scalar_t>(),
                cos.data_ptr<scalar_t>(),
                sin.data_ptr<scalar_t>(),
                positions.data_ptr<int64_t>(),
                rotated_key.data_ptr<scalar_t>(),
                key_cache.data_ptr<scalar_t>(),
                value_cache.data_ptr<scalar_t>(),
                block_table.data_ptr<int32_t>(),
                tokens,
                key_heads,
                page_size,
                block_table.size(1),
                cos.size(0),
                key_cache.size(0),
                cache_vector_width,
                total_key_heads,
                static_cast<float>(epsilon));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {rotated_query, rotated_key};
}
