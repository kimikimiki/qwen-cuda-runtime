#include "common.cuh"
#include "ops.h"

namespace qwen_cuda {

template <typename scalar_t>
/** Rotate one scalar using Qwen's half-vector RoPE pairing. */
__device__ __forceinline__ float rotate_value(
    const scalar_t* vector,
    const scalar_t* cos,
    const scalar_t* sin,
    int dim,
    int head_dim) {
  const int half = head_dim / 2;
  const float current = to_float(vector[dim]);
  const float paired = dim < half ? -to_float(vector[dim + half]) : to_float(vector[dim - half]);
  return current * to_float(cos[dim]) + paired * to_float(sin[dim]);
}

template <typename scalar_t>
/** Rotate all query heads into a contiguous output tensor. */
__global__ void rotate_query_kernel(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ cos,
    const scalar_t* __restrict__ sin,
    const int64_t* __restrict__ positions,
    scalar_t* __restrict__ output,
    int batch,
    int tokens,
    int heads,
    int head_dim,
    int max_positions) {
  const int64_t elements = static_cast<int64_t>(batch) * tokens * heads * head_dim;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int dim = index % head_dim;
    const int64_t token_head = index / head_dim;
    const int token = (token_head / heads) % tokens;
    const int sample = token_head / (static_cast<int64_t>(heads) * tokens);
    const int64_t position = positions[static_cast<int64_t>(sample) * tokens + token];
    if (position < 0 || position >= max_positions) {
      continue;
    }
    const scalar_t* cos_row = cos + position * head_dim;
    const scalar_t* sin_row = sin + position * head_dim;
    const scalar_t* vector = query + (index / head_dim) * head_dim;
    output[index] = from_float<scalar_t>(rotate_value(vector, cos_row, sin_row, dim, head_dim));
  }
}

template <typename scalar_t>
/** Rotate K and append packed K/V values to translated physical pages. */
__global__ void rotate_store_kv_kernel(
    const scalar_t* __restrict__ key,
    const scalar_t* __restrict__ value,
    const scalar_t* __restrict__ cos,
    const scalar_t* __restrict__ sin,
    const int64_t* __restrict__ positions,
    scalar_t* __restrict__ rotated_key,
    scalar_t* __restrict__ key_cache,
    scalar_t* __restrict__ value_cache,
    const int32_t* __restrict__ block_table,
    int batch,
    int tokens,
    int kv_heads,
    int head_dim,
    int page_size,
    int max_pages,
    int max_positions,
    int cache_blocks,
    int cache_vector_width) {
  const int64_t elements = static_cast<int64_t>(batch) * tokens * kv_heads * head_dim;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int dim = index % head_dim;
    const int64_t token_head = index / head_dim;
    const int head = token_head % kv_heads;
    const int token = (token_head / kv_heads) % tokens;
    const int sample = token_head / (static_cast<int64_t>(kv_heads) * tokens);
    const int64_t position = positions[static_cast<int64_t>(sample) * tokens + token];
    const int logical_page = static_cast<int>(position / page_size);
    if (position < 0 || position >= max_positions || logical_page >= max_pages) {
      continue;
    }
    const int physical_page = block_table[static_cast<int64_t>(sample) * max_pages + logical_page];
    if (physical_page < 0 || physical_page >= cache_blocks) {
      continue;
    }

    const int page_offset = position % page_size;
    const int64_t key_cache_index =
        (((((static_cast<int64_t>(physical_page) * kv_heads + head) *
             (head_dim / cache_vector_width) +
             dim / cache_vector_width) *
            page_size +
            page_offset) *
           cache_vector_width) +
         dim % cache_vector_width);
    const int64_t value_cache_index =
        (((static_cast<int64_t>(physical_page) * kv_heads + head) * head_dim + dim) *
         page_size) +
        page_offset;
    const scalar_t* cos_row = cos + position * head_dim;
    const scalar_t* sin_row = sin + position * head_dim;
    const scalar_t* key_vector = key + (index / head_dim) * head_dim;
    const scalar_t rotated =
        from_float<scalar_t>(rotate_value(key_vector, cos_row, sin_row, dim, head_dim));
    rotated_key[index] = rotated;
    key_cache[key_cache_index] = rotated;
    value_cache[value_cache_index] = value[index];
  }
}

}  // namespace qwen_cuda

std::tuple<at::Tensor, at::Tensor> rope_cache_cuda(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& cos,
    const at::Tensor& sin,
    const at::Tensor& positions,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const at::Tensor& block_table,
    int64_t page_size) {
  for (const auto& named : {std::pair<const at::Tensor&, const char*>(query, "query"),
                            {key, "key"},
                            {value, "value"},
                            {cos, "cos"},
                            {sin, "sin"},
                            {positions, "positions"},
                            {key_cache, "key_cache"},
                            {value_cache, "value_cache"},
                            {block_table, "block_table"}}) {
    qwen_cuda::check_cuda_contiguous(named.first, named.second);
  }
  TORCH_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
              "query, key and value must have shape [batch, tokens, heads, head_dim]");
  TORCH_CHECK(key.sizes() == value.sizes(), "key and value shapes must match");
  TORCH_CHECK(query.size(0) == key.size(0) && query.size(1) == key.size(1) &&
                  query.size(3) == key.size(3),
              "query and key batch, token and head dimensions must match");
  TORCH_CHECK(query.size(3) % 2 == 0, "head_dim must be even");
  TORCH_CHECK(cos.dim() == 2 && sin.sizes() == cos.sizes(), "cos and sin must be [positions, head_dim]");
  TORCH_CHECK(cos.size(1) == query.size(3), "RoPE table head_dim mismatch");
  TORCH_CHECK(positions.scalar_type() == at::ScalarType::Long, "positions must be int64");
  TORCH_CHECK(block_table.scalar_type() == at::ScalarType::Int, "block_table must be int32");
  TORCH_CHECK(query.scalar_type() == key.scalar_type() && key.scalar_type() == value.scalar_type() &&
                  value.scalar_type() == cos.scalar_type() && cos.scalar_type() == sin.scalar_type() &&
                  sin.scalar_type() == key_cache.scalar_type() &&
                  key_cache.scalar_type() == value_cache.scalar_type(),
              "all floating-point tensors must have the same dtype");
  TORCH_CHECK(key_cache.dim() == 5,
              "key_cache must have shape [blocks, kv_heads, head_dim/x, page_size, x]");
  TORCH_CHECK(value_cache.dim() == 4,
              "value_cache must have shape [blocks, kv_heads, head_dim, page_size]");
  const int cache_vector_width = 16 / key_cache.element_size();
  TORCH_CHECK(key_cache.size(0) == value_cache.size(0) &&
                  key_cache.size(1) == key.size(2) && value_cache.size(1) == key.size(2) &&
                  key_cache.size(2) * key_cache.size(4) == key.size(3) &&
                  value_cache.size(2) == key.size(3) && key_cache.size(3) == page_size &&
                  value_cache.size(3) == page_size && key_cache.size(4) == cache_vector_width,
              "packed cache layout does not match key/value layout");

  c10::cuda::CUDAGuard guard(query.device());
  auto output = at::empty_like(query);
  auto rotated_key = at::empty_like(key);
  const int batch = query.size(0);
  const int tokens = query.size(1);
  const int query_heads = query.size(2);
  const int kv_heads = key.size(2);
  const int head_dim = query.size(3);
  const int max_pages = block_table.size(1);
  constexpr int threads = 256;
  const int query_blocks = std::min<int64_t>((query.numel() + threads - 1) / threads, 4096);
  const int kv_blocks = std::min<int64_t>((key.numel() + threads - 1) / threads, 4096);
  const auto stream = at::cuda::getCurrentCUDAStream(query.get_device());

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      query.scalar_type(),
      "qwen_cuda_rope_cache",
      [&] {
        qwen_cuda::rotate_query_kernel<scalar_t><<<query_blocks, threads, 0, stream>>>(
            query.data_ptr<scalar_t>(),
            cos.data_ptr<scalar_t>(),
            sin.data_ptr<scalar_t>(),
            positions.data_ptr<int64_t>(),
            output.data_ptr<scalar_t>(),
            batch,
            tokens,
            query_heads,
            head_dim,
            cos.size(0));
        qwen_cuda::rotate_store_kv_kernel<scalar_t><<<kv_blocks, threads, 0, stream>>>(
            key.data_ptr<scalar_t>(),
            value.data_ptr<scalar_t>(),
            cos.data_ptr<scalar_t>(),
            sin.data_ptr<scalar_t>(),
            positions.data_ptr<int64_t>(),
            rotated_key.data_ptr<scalar_t>(),
            key_cache.data_ptr<scalar_t>(),
            value_cache.data_ptr<scalar_t>(),
            block_table.data_ptr<int32_t>(),
            batch,
            tokens,
            kv_heads,
            head_dim,
            page_size,
            max_pages,
            cos.size(0),
            key_cache.size(0),
            cache_vector_width);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, rotated_key};
}
