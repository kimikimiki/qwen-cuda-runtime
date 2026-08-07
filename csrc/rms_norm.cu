#include "common.cuh"
#include "ops.h"

namespace qwen_cuda {

template <typename scalar_t, bool AddResidual>
/** Normalize one row per CTA and optionally update its residual in-place. */
__global__ void rms_norm_kernel(
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ weight,
    scalar_t* __restrict__ output,
    int64_t rows,
    int cols,
    float eps) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }

  float square_sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    float value = to_float(input[index]);
    if constexpr (AddResidual) {
      value += to_float(residual[index]);
      residual[index] = from_float<scalar_t>(value);
    }
    square_sum += value * value;
  }

  square_sum = warp_sum(square_sum);
  __shared__ float warp_sums[8];
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) {
    warp_sums[warp] = square_sum;
  }
  __syncthreads();

  float block_sum = 0.0f;
  if (warp == 0) {
    block_sum = lane < blockDim.x / kWarpSize ? warp_sums[lane] : 0.0f;
    block_sum = warp_sum(block_sum);
    if (lane == 0) {
      warp_sums[0] = rsqrtf(block_sum / static_cast<float>(cols) + eps);
    }
  }
  __syncthreads();

  const float inverse_rms = warp_sums[0];
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const int64_t index = static_cast<int64_t>(row) * cols + col;
    const float value = AddResidual ? to_float(residual[index]) : to_float(input[index]);
    output[index] = from_float<scalar_t>(value * inverse_rms * to_float(weight[col]));
  }
}

/** Validate shape, dtype, device, and alias-safe residual requirements. */
void check_rms_inputs(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor* residual) {
  check_cuda_contiguous(input, "input");
  check_cuda_contiguous(weight, "weight");
  TORCH_CHECK(input.dim() >= 1, "input must have at least one dimension");
  TORCH_CHECK(weight.dim() == 1, "weight must be one-dimensional");
  TORCH_CHECK(input.size(-1) == weight.numel(), "weight size must match input's last dimension");
  TORCH_CHECK(input.scalar_type() == weight.scalar_type(), "input and weight must have the same dtype");
  if (residual != nullptr) {
    check_cuda_contiguous(*residual, "residual");
    TORCH_CHECK(residual->sizes() == input.sizes(), "residual shape must match input");
    TORCH_CHECK(residual->scalar_type() == input.scalar_type(), "residual dtype must match input");
  }
}

}  // namespace qwen_cuda

/** Launch standalone RMSNorm with FP32 reduction and dtype-preserving output. */
at::Tensor rms_norm_cuda(const at::Tensor& input, const at::Tensor& weight, double eps) {
  qwen_cuda::check_rms_inputs(input, weight, nullptr);
  c10::cuda::CUDAGuard guard(input.device());
  auto output = at::empty_like(input);
  const int cols = input.size(-1);
  const int64_t rows = input.numel() / cols;
  constexpr int threads = 256;
  const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      input.scalar_type(),
      "qwen_cuda_rms_norm",
      [&] {
        qwen_cuda::rms_norm_kernel<scalar_t, false><<<rows, threads, 0, stream>>>(
            input.data_ptr<scalar_t>(),
            nullptr,
            weight.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            rows,
            cols,
            static_cast<float>(eps));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

/** Launch fused residual addition and RMSNorm while updating residual in-place. */
at::Tensor fused_add_rms_norm_cuda(
    const at::Tensor& input,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps) {
  qwen_cuda::check_rms_inputs(input, weight, &residual);
  c10::cuda::CUDAGuard guard(input.device());
  auto output = at::empty_like(input);
  const int cols = input.size(-1);
  const int64_t rows = input.numel() / cols;
  constexpr int threads = 256;
  const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      input.scalar_type(),
      "qwen_cuda_fused_add_rms_norm",
      [&] {
        qwen_cuda::rms_norm_kernel<scalar_t, true><<<rows, threads, 0, stream>>>(
            input.data_ptr<scalar_t>(),
            residual.data_ptr<scalar_t>(),
            weight.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            rows,
            cols,
            static_cast<float>(eps));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
