#include "common.cuh"
#include "ops.h"

namespace qwen_cuda {

constexpr int kGemvWarpsPerBlock = 8;
constexpr int kGemvValuesPerLoad = 4;
constexpr int kQuantGroupSize = 128;

/** Compute one output row from BF16 activations and group-scaled INT8 weights. */
__global__ void w8a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ input,
    const int8_t* __restrict__ weight,
    const float* __restrict__ group_scales,
    __nv_bfloat16* __restrict__ output,
    int output_features,
    int input_features) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int output_row = blockIdx.x * kGemvWarpsPerBlock + warp;
  if (output_row >= output_features) {
    return;
  }

  const int groups = input_features / kQuantGroupSize;
  constexpr int vectors_per_group = kQuantGroupSize / kGemvValuesPerLoad;
  const int32_t* packed_weight = reinterpret_cast<const int32_t*>(
      weight + static_cast<int64_t>(output_row) * input_features);
  const uint64_t* packed_input = reinterpret_cast<const uint64_t*>(input);
  float total = 0.0F;
  for (int group = 0; group < groups; ++group) {
    const int vector = group * vectors_per_group + lane;
    const int32_t weight_word = packed_weight[vector];
    const uint64_t input_word = packed_input[vector];
    const int8_t* weight_values = reinterpret_cast<const int8_t*>(&weight_word);
    const __nv_bfloat16* input_values =
        reinterpret_cast<const __nv_bfloat16*>(&input_word);
    float partial = 0.0F;
#pragma unroll
    for (int item = 0; item < kGemvValuesPerLoad; ++item) {
      partial = fmaf(
          static_cast<float>(weight_values[item]),
          __bfloat162float(input_values[item]),
          partial);
    }
    partial = warp_sum(partial);
    if (lane == 0) {
      total = fmaf(
          partial,
          group_scales[static_cast<int64_t>(output_row) * groups + group],
          total);
    }
  }

  if (lane == 0) {
    output[output_row] = __float2bfloat16(total);
  }
}

/** Validate the batch-one vector shape and 128-value quantization groups. */
void check_w8a16_gemv_inputs(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& scales) {
  check_cuda_contiguous(input, "input");
  check_cuda_contiguous(weight, "weight");
  check_cuda_contiguous(scales, "scales");
  TORCH_CHECK(input.dim() >= 2 && input.numel() == input.size(-1),
              "W8A16 GEMV requires exactly one flattened input row");
  TORCH_CHECK(weight.dim() == 2 && scales.dim() == 2,
              "weight must be [output, input] and scales must be [output, groups]");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16,
              "W8A16 GEMV currently requires BF16 activations");
  TORCH_CHECK(weight.scalar_type() == at::ScalarType::Char,
              "weight must contain signed INT8 values");
  TORCH_CHECK(scales.scalar_type() == at::ScalarType::Float,
              "group scales must be FP32");
  TORCH_CHECK(input.device() == weight.device() && weight.device() == scales.device(),
              "input, weight, and scales must share a CUDA device");
  TORCH_CHECK(input.size(-1) == weight.size(1) && scales.size(0) == weight.size(0) &&
                  scales.size(1) == input.size(-1) / kQuantGroupSize,
              "W8A16 dimensions do not match");
  TORCH_CHECK(input.size(-1) % kQuantGroupSize == 0,
              "input_features must be divisible by the 128-value quantization group");
}

}  // namespace qwen_cuda

/** Launch the batch-one W8A16 GEMV and preserve the input's leading dimensions. */
at::Tensor w8a16_gemv_cuda(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& scales) {
  qwen_cuda::check_w8a16_gemv_inputs(input, weight, scales);
  c10::cuda::CUDAGuard guard(input.device());
  auto output_sizes = input.sizes().vec();
  output_sizes.back() = weight.size(0);
  auto output = at::empty(output_sizes, input.options());
  const int blocks =
      (weight.size(0) + qwen_cuda::kGemvWarpsPerBlock - 1) /
      qwen_cuda::kGemvWarpsPerBlock;
  const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
  qwen_cuda::w8a16_gemv_kernel
      <<<blocks, qwen_cuda::kGemvWarpsPerBlock * qwen_cuda::kWarpSize, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
          weight.data_ptr<int8_t>(),
          scales.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
          weight.size(0),
          weight.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
