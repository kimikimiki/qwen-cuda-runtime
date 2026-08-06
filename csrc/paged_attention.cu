#include "common.cuh"
#include "ops.h"

namespace qwen_cuda {

constexpr int kPartitionTokens = 64;
constexpr int kSingleCtaTokens = 256;
constexpr int kAttentionWarps = 4;
constexpr int kMaxHeadDim = 256;
constexpr int kMaxQueryGroups = 4;

/** Translate a logical K coordinate into vLLM's vector-packed cache offset. */
__device__ __forceinline__ int64_t packed_key_index(
    int physical_page,
    int kv_head,
    int dim,
    int kv_heads,
    int head_dim,
    int page_size,
    int page_offset,
    int vector_width) {
  return (((((static_cast<int64_t>(physical_page) * kv_heads + kv_head) *
              (head_dim / vector_width) +
              dim / vector_width) *
             page_size +
             page_offset) *
            vector_width) +
          dim % vector_width);
}

/** Translate a logical V coordinate into its dimension-major cache offset. */
__device__ __forceinline__ int64_t packed_value_index(
    int physical_page,
    int kv_head,
    int dim,
    int kv_heads,
    int head_dim,
    int page_size,
    int page_offset) {
  return (((static_cast<int64_t>(physical_page) * kv_heads + kv_head) * head_dim + dim) *
          page_size) +
         page_offset;
}

/** Process one short-context KV head while reusing its data across GQA heads. */
template <typename scalar_t, int MaxValuesPerLane = 8>
__global__ void grouped_single_cta_attention_kernel(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ key_cache,
    const scalar_t* __restrict__ value_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ context_lens,
    scalar_t* __restrict__ output,
    int query_heads,
    int kv_heads,
    int head_dim,
    int vector_width,
    int page_size,
    int max_pages,
    float scale) {
  __shared__ float partial_output[kAttentionWarps * kMaxQueryGroups * kMaxHeadDim];
  __shared__ float partial_max[kAttentionWarps * kMaxQueryGroups];
  __shared__ float partial_sum[kAttentionWarps * kMaxQueryGroups];
  const int sample_kv_head = blockIdx.x;
  const int sample = sample_kv_head / kv_heads;
  const int kv_head = sample_kv_head % kv_heads;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  const int context = context_lens[sample];
  if (context <= 0 || context > kSingleCtaTokens) {
    return;
  }

  const int query_groups = query_heads / kv_heads;
  const int values_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;
  float query_values[kMaxQueryGroups][MaxValuesPerLane] = {{0.0F}};
  float accumulator[kMaxQueryGroups][MaxValuesPerLane] = {{0.0F}};
  float running_max[kMaxQueryGroups];
  float running_sum[kMaxQueryGroups];
#pragma unroll
  for (int group = 0; group < kMaxQueryGroups; ++group) {
    running_max[group] = -3.402823466e+38F;
    running_sum[group] = 0.0F;
    if (group >= query_groups) {
      continue;
    }
    const int query_head = kv_head * query_groups + group;
    const int64_t query_base =
        (static_cast<int64_t>(sample) * query_heads + query_head) * head_dim;
#pragma unroll
    for (int item = 0; item < MaxValuesPerLane; ++item) {
      const int dim = lane + item * kWarpSize;
      if (item < values_per_lane && dim < head_dim) {
        query_values[group][item] = to_float(query[query_base + dim]);
      }
    }
  }

  // Warps own disjoint tokens, so each cache element is read only once per CTA.
  for (int position = warp; position < context; position += kAttentionWarps) {
    const int logical_page = position / page_size;
    const int page_offset = position % page_size;
    const int physical_page =
        block_table[static_cast<int64_t>(sample) * max_pages + logical_page];
    float key_values[MaxValuesPerLane] = {0.0F};
    float value_values[MaxValuesPerLane] = {0.0F};
#pragma unroll
    for (int item = 0; item < MaxValuesPerLane; ++item) {
      const int dim = lane + item * kWarpSize;
      if (item < values_per_lane && dim < head_dim) {
        const int64_t key_index = packed_key_index(
            physical_page,
            kv_head,
            dim,
            kv_heads,
            head_dim,
            page_size,
            page_offset,
            vector_width);
        const int64_t value_index = packed_value_index(
            physical_page, kv_head, dim, kv_heads, head_dim, page_size, page_offset);
        key_values[item] = to_float(key_cache[key_index]);
        value_values[item] = to_float(value_cache[value_index]);
      }
    }

#pragma unroll
    for (int group = 0; group < kMaxQueryGroups; ++group) {
      if (group >= query_groups) {
        continue;
      }
      float partial_dot = 0.0f;
#pragma unroll
      for (int item = 0; item < MaxValuesPerLane; ++item) {
        if (item < values_per_lane) {
          partial_dot += query_values[group][item] * key_values[item];
        }
      }
      partial_dot = warp_sum(partial_dot);
      const float score = __shfl_sync(0xffffffff, partial_dot, 0) * scale;
      const float next_max = fmaxf(running_max[group], score);
      const float old_factor = __expf(running_max[group] - next_max);
      const float new_factor = __expf(score - next_max);
#pragma unroll
      for (int item = 0; item < MaxValuesPerLane; ++item) {
        if (item < values_per_lane) {
          accumulator[group][item] =
              accumulator[group][item] * old_factor + value_values[item] * new_factor;
        }
      }
      running_sum[group] = running_sum[group] * old_factor + new_factor;
      running_max[group] = next_max;
    }
  }

  // Materialize only four online-softmax partials, never the context-length logits.
#pragma unroll
  for (int group = 0; group < kMaxQueryGroups; ++group) {
    if (group >= query_groups) {
      continue;
    }
    const int partial_base =
        (warp * kMaxQueryGroups + group) * kMaxHeadDim;
#pragma unroll
    for (int item = 0; item < MaxValuesPerLane; ++item) {
      const int dim = lane + item * kWarpSize;
      if (item < values_per_lane && dim < head_dim) {
        partial_output[partial_base + dim] = accumulator[group][item];
      }
    }
    if (lane == 0) {
      const int stats_index = warp * kMaxQueryGroups + group;
      partial_max[stats_index] = running_max[group];
      partial_sum[stats_index] = running_sum[group];
    }
  }
  __syncthreads();

  // Warp zero merges the four stable softmax states and writes both GQA heads.
  if (warp == 0) {
#pragma unroll
    for (int group = 0; group < kMaxQueryGroups; ++group) {
      if (group >= query_groups) {
        continue;
      }
      float global_max = -3.402823466e+38F;
      float denominator = 0.0F;
      if (lane == 0) {
#pragma unroll
        for (int source_warp = 0; source_warp < kAttentionWarps; ++source_warp) {
          global_max = fmaxf(
              global_max, partial_max[source_warp * kMaxQueryGroups + group]);
        }
#pragma unroll
        for (int source_warp = 0; source_warp < kAttentionWarps; ++source_warp) {
          const int stats_index = source_warp * kMaxQueryGroups + group;
          denominator += partial_sum[stats_index] *
                         __expf(partial_max[stats_index] - global_max);
        }
      }
      global_max = __shfl_sync(0xffffffff, global_max, 0);
      denominator = __shfl_sync(0xffffffff, denominator, 0);
      const int query_head = kv_head * query_groups + group;
      const int64_t output_base =
          (static_cast<int64_t>(sample) * query_heads + query_head) * head_dim;
#pragma unroll
      for (int item = 0; item < MaxValuesPerLane; ++item) {
        const int dim = lane + item * kWarpSize;
        if (item < values_per_lane && dim < head_dim) {
          float numerator = 0.0F;
#pragma unroll
          for (int source_warp = 0; source_warp < kAttentionWarps; ++source_warp) {
            const int stats_index = source_warp * kMaxQueryGroups + group;
            const int partial_index =
                (source_warp * kMaxQueryGroups + group) * kMaxHeadDim + dim;
            numerator += partial_output[partial_index] *
                         __expf(partial_max[stats_index] - global_max);
          }
          output[output_base + dim] = from_float<scalar_t>(numerator / denominator);
        }
      }
    }
  }
}

template <typename scalar_t, int MaxValuesPerLane = 8, int MaxQueryGroups = 4>
/** Compute online-softmax partials while reusing K/V across GQA query heads. */
__global__ void partition_attention_kernel(
    const scalar_t* __restrict__ query,
    const scalar_t* __restrict__ key_cache,
    const scalar_t* __restrict__ value_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ partial_output,
    float* __restrict__ partition_max,
    float* __restrict__ partition_sum,
    int batch,
    int query_heads,
    int kv_heads,
    int head_dim,
    int vector_width,
    int page_size,
    int max_pages,
    int max_partitions,
    int single_cta_tokens,
    float scale) {
  const int partition = blockIdx.x % max_partitions;
  const int sample_kv_head = blockIdx.x / max_partitions;
  const int sample = sample_kv_head / kv_heads;
  const int kv_head = sample_kv_head % kv_heads;
  if (sample >= batch) {
    return;
  }
  const int query_groups = query_heads / kv_heads;
  const int lane = threadIdx.x;
  const int values_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;

  float query_values[MaxQueryGroups][MaxValuesPerLane] = {{0.0f}};
  float accumulator[MaxQueryGroups][MaxValuesPerLane] = {{0.0f}};
  float running_max[MaxQueryGroups];
  float running_sum[MaxQueryGroups];
#pragma unroll
  for (int group = 0; group < MaxQueryGroups; ++group) {
    running_max[group] = -3.402823466e+38F;
    running_sum[group] = 0.0f;
  }
#pragma unroll
  for (int group = 0; group < MaxQueryGroups; ++group) {
    if (group >= query_groups) {
      continue;
    }
    const int query_head = kv_head * query_groups + group;
    const int64_t query_base =
        (static_cast<int64_t>(sample) * query_heads + query_head) * head_dim;
#pragma unroll
    for (int item = 0; item < MaxValuesPerLane; ++item) {
      const int dim = lane + item * kWarpSize;
      if (item < values_per_lane && dim < head_dim) {
        query_values[group][item] = to_float(query[query_base + dim]);
      }
    }
  }

  const int context = context_lens[sample];
  if (context <= single_cta_tokens) {
    return;
  }
  const int partition_begin = partition * kPartitionTokens;
  const int partition_end = min(context, partition_begin + kPartitionTokens);
  if (partition_begin >= context) {
#pragma unroll
    for (int group = 0; group < MaxQueryGroups; ++group) {
      if (group >= query_groups) {
        continue;
      }
      const int query_head = kv_head * query_groups + group;
      const int sample_head = sample * query_heads + query_head;
      const int64_t partial_base =
          (static_cast<int64_t>(sample_head) * max_partitions + partition) * head_dim;
#pragma unroll
      for (int item = 0; item < MaxValuesPerLane; ++item) {
        const int dim = lane + item * kWarpSize;
        if (item < values_per_lane && dim < head_dim) {
          partial_output[partial_base + dim] = 0.0f;
        }
      }
      if (lane == 0) {
        const int64_t stats_index =
            static_cast<int64_t>(sample_head) * max_partitions + partition;
        partition_max[stats_index] = -3.402823466e+38F;
        partition_sum[stats_index] = 0.0f;
      }
    }
    return;
  }

  const int first_page = partition_begin / page_size;
  const int last_page = (partition_end + page_size - 1) / page_size;
  for (int logical_page = first_page; logical_page < last_page; ++logical_page) {
    const int physical_page = block_table[static_cast<int64_t>(sample) * max_pages + logical_page];
    const int token_begin = max(0, partition_begin - logical_page * page_size);
    const int token_end = min(page_size, partition_end - logical_page * page_size);
    for (int token = token_begin; token < token_end; ++token) {
      float key_values[MaxValuesPerLane] = {0.0f};
      float value_values[MaxValuesPerLane] = {0.0f};
#pragma unroll
      for (int item = 0; item < MaxValuesPerLane; ++item) {
        const int dim = lane + item * kWarpSize;
        if (item < values_per_lane && dim < head_dim) {
          const int64_t key_index = packed_key_index(
              physical_page,
              kv_head,
              dim,
              kv_heads,
              head_dim,
              page_size,
              token,
              vector_width);
          const int64_t value_index = packed_value_index(
              physical_page, kv_head, dim, kv_heads, head_dim, page_size, token);
          key_values[item] = to_float(key_cache[key_index]);
          value_values[item] = to_float(value_cache[value_index]);
        }
      }
#pragma unroll
      for (int group = 0; group < MaxQueryGroups; ++group) {
        if (group >= query_groups) {
          continue;
        }
        float partial_dot = 0.0f;
#pragma unroll
        for (int item = 0; item < MaxValuesPerLane; ++item) {
          if (item < values_per_lane) {
            partial_dot += query_values[group][item] * key_values[item];
          }
        }
        partial_dot = warp_sum(partial_dot);
        const float score = __shfl_sync(0xffffffff, partial_dot, 0) * scale;
        const float next_max = fmaxf(running_max[group], score);
        const float old_factor = __expf(running_max[group] - next_max);
        const float new_factor = __expf(score - next_max);
#pragma unroll
        for (int item = 0; item < MaxValuesPerLane; ++item) {
          if (item < values_per_lane) {
            accumulator[group][item] =
                accumulator[group][item] * old_factor + value_values[item] * new_factor;
          }
        }
        running_sum[group] = running_sum[group] * old_factor + new_factor;
        running_max[group] = next_max;
      }
    }
  }

#pragma unroll
  for (int group = 0; group < MaxQueryGroups; ++group) {
    if (group >= query_groups) {
      continue;
    }
    const int query_head = kv_head * query_groups + group;
    const int sample_head = sample * query_heads + query_head;
    const int64_t partial_base =
        (static_cast<int64_t>(sample_head) * max_partitions + partition) * head_dim;
#pragma unroll
    for (int item = 0; item < MaxValuesPerLane; ++item) {
      const int dim = lane + item * kWarpSize;
      if (item < values_per_lane && dim < head_dim) {
        partial_output[partial_base + dim] = accumulator[group][item];
      }
    }
    if (lane == 0) {
      const int64_t stats_index =
          static_cast<int64_t>(sample_head) * max_partitions + partition;
      partition_max[stats_index] = running_max[group];
      partition_sum[stats_index] = running_sum[group];
    }
  }
}

template <typename scalar_t, int MaxValuesPerLane = 8>
/** Merge split-KV online-softmax statistics into the final attention output. */
__global__ void reduce_partitions_kernel(
    const float* __restrict__ partial_output,
    const float* __restrict__ partition_max,
    const float* __restrict__ partition_sum,
    const int32_t* __restrict__ context_lens,
    scalar_t* __restrict__ output,
    int query_heads,
    int head_dim,
    int max_partitions,
    int single_cta_tokens) {
  const int sample_head = blockIdx.x;
  const int sample = sample_head / query_heads;
  if (context_lens[sample] <= single_cta_tokens) {
    return;
  }
  const int lane = threadIdx.x;
  float global_max = -3.402823466e+38F;
  if (lane == 0) {
    for (int partition = 0; partition < max_partitions; ++partition) {
      global_max = fmaxf(
          global_max,
          partition_max[static_cast<int64_t>(sample_head) * max_partitions + partition]);
    }
  }
  global_max = __shfl_sync(0xffffffff, global_max, 0);

  float denominator = 0.0f;
  if (lane == 0) {
    for (int partition = 0; partition < max_partitions; ++partition) {
      const int64_t stats_index = static_cast<int64_t>(sample_head) * max_partitions + partition;
      denominator += partition_sum[stats_index] * __expf(partition_max[stats_index] - global_max);
    }
  }
  denominator = __shfl_sync(0xffffffff, denominator, 0);

  const int values_per_lane = (head_dim + kWarpSize - 1) / kWarpSize;
#pragma unroll
  for (int item = 0; item < MaxValuesPerLane; ++item) {
    const int dim = lane + item * kWarpSize;
    if (item < values_per_lane && dim < head_dim) {
      float numerator = 0.0f;
      for (int partition = 0; partition < max_partitions; ++partition) {
        const int64_t stats_index = static_cast<int64_t>(sample_head) * max_partitions + partition;
        const int64_t partial_index = stats_index * head_dim + dim;
        numerator += partial_output[partial_index] *
                     __expf(partition_max[stats_index] - global_max);
      }
      output[static_cast<int64_t>(sample_head) * head_dim + dim] =
          from_float<scalar_t>(numerator / denominator);
    }
  }
}

}  // namespace qwen_cuda

/** Dispatch the selected native short or split-KV paged-attention path. */
at::Tensor paged_attention_cuda(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& block_table,
    const at::Tensor& context_lens,
    double scale,
    int64_t mode) {
  for (const auto& named : {std::pair<const at::Tensor&, const char*>(query, "query"),
                            {key_cache, "key_cache"},
                            {value_cache, "value_cache"},
                            {block_table, "block_table"},
                            {context_lens, "context_lens"}}) {
    qwen_cuda::check_cuda_contiguous(named.first, named.second);
  }
  TORCH_CHECK(query.dim() == 4 && query.size(1) == 1,
              "query must have shape [batch, 1, query_heads, head_dim]");
  TORCH_CHECK(key_cache.dim() == 5,
              "key_cache must have shape [blocks, kv_heads, head_dim/x, page_size, x]");
  TORCH_CHECK(value_cache.dim() == 4,
              "value_cache must have shape [blocks, kv_heads, head_dim, page_size]");
  const int kv_heads = key_cache.size(1);
  const int vector_width = key_cache.size(4);
  const int head_dim = key_cache.size(2) * vector_width;
  const int page_size = key_cache.size(3);
  TORCH_CHECK(query.size(3) == head_dim && value_cache.size(2) == head_dim,
              "query and cache head_dim must match");
  TORCH_CHECK(value_cache.size(0) == key_cache.size(0) && value_cache.size(1) == kv_heads &&
                  value_cache.size(3) == page_size,
              "key and value cache layouts do not match");
  TORCH_CHECK(query.size(2) % kv_heads == 0, "query heads must be divisible by KV heads");
  TORCH_CHECK(query.size(2) / kv_heads <= 4,
              "this kernel supports at most four query heads per KV head");
  TORCH_CHECK(query.size(3) <= 256 && query.size(3) % 32 == 0,
              "this kernel supports head_dim divisible by 32 and at most 256");
  TORCH_CHECK(query.scalar_type() == key_cache.scalar_type() &&
                  key_cache.scalar_type() == value_cache.scalar_type(),
              "query and cache must have the same dtype");
  TORCH_CHECK(block_table.scalar_type() == at::ScalarType::Int, "block_table must be int32");
  TORCH_CHECK(context_lens.scalar_type() == at::ScalarType::Int, "context_lens must be int32");
  TORCH_CHECK(context_lens.numel() == query.size(0), "one context length is required per batch item");
  TORCH_CHECK(mode >= 0 && mode <= 2, "attention mode must be auto=0, short=1, or long=2");

  c10::cuda::CUDAGuard guard(query.device());
  auto output = at::empty_like(query);
  const int sample_heads = query.size(0) * query.size(2);
  const int capacity = block_table.size(1) * page_size;
  const int max_partitions = (capacity + qwen_cuda::kPartitionTokens - 1) /
                             qwen_cuda::kPartitionTokens;
  const auto stream = at::cuda::getCurrentCUDAStream(query.get_device());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      query.scalar_type(),
      "qwen_cuda_paged_attention",
      [&] {
        if (mode != 2) {
          qwen_cuda::grouped_single_cta_attention_kernel<scalar_t>
              <<<query.size(0) * kv_heads,
                 qwen_cuda::kAttentionWarps * qwen_cuda::kWarpSize,
                 0,
                 stream>>>(
                    query.data_ptr<scalar_t>(),
                    key_cache.data_ptr<scalar_t>(),
                    value_cache.data_ptr<scalar_t>(),
                    block_table.data_ptr<int32_t>(),
                    context_lens.data_ptr<int32_t>(),
                    output.data_ptr<scalar_t>(),
                    query.size(2),
                    kv_heads,
                    head_dim,
                    vector_width,
                    page_size,
                    block_table.size(1),
                    static_cast<float>(scale));
        }
        if (mode == 1 || (mode == 0 && capacity <= qwen_cuda::kSingleCtaTokens)) {
          return;
        }
        const int skipped_tokens = mode == 2 ? 0 : qwen_cuda::kSingleCtaTokens;
        auto partial_output = at::empty(
            {sample_heads, max_partitions, query.size(3)},
            query.options().dtype(at::ScalarType::Float));
        auto partition_max =
            at::empty({sample_heads, max_partitions}, query.options().dtype(at::ScalarType::Float));
        auto partition_sum = at::empty_like(partition_max);
        qwen_cuda::partition_attention_kernel<scalar_t>
            <<<query.size(0) * kv_heads * max_partitions, 32, 0, stream>>>(
            query.data_ptr<scalar_t>(),
            key_cache.data_ptr<scalar_t>(),
            value_cache.data_ptr<scalar_t>(),
            block_table.data_ptr<int32_t>(),
            context_lens.data_ptr<int32_t>(),
            partial_output.data_ptr<float>(),
            partition_max.data_ptr<float>(),
            partition_sum.data_ptr<float>(),
            query.size(0),
            query.size(2),
            kv_heads,
            head_dim,
            vector_width,
            page_size,
            block_table.size(1),
            max_partitions,
            skipped_tokens,
            static_cast<float>(scale));
        qwen_cuda::reduce_partitions_kernel<scalar_t><<<sample_heads, 32, 0, stream>>>(
            partial_output.data_ptr<float>(),
            partition_max.data_ptr<float>(),
            partition_sum.data_ptr<float>(),
            context_lens.data_ptr<int32_t>(),
            output.data_ptr<scalar_t>(),
            query.size(2),
            query.size(3),
            max_partitions,
            skipped_tokens);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
