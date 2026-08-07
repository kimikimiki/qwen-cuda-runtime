#include "common.cuh"
#include "ops.h"

namespace qwen_cuda {

template <typename scalar_t>
/** Evaluate packed SwiGLU elements with FP32 activation arithmetic. */
__global__ void silu_mul_kernel(
    const scalar_t* __restrict__ gate_up,
    scalar_t* __restrict__ output,
    int64_t elements,
    int width) {
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t row = index / width;
    const int col = index % width;
    const int64_t packed_offset = row * static_cast<int64_t>(width) * 2;
    const float gate = to_float(gate_up[packed_offset + col]);
    const float up = to_float(gate_up[packed_offset + width + col]);
    const float silu = gate / (1.0f + __expf(-gate));
    output[index] = from_float<scalar_t>(silu * up);
  }
}

}  // namespace qwen_cuda

/** Launch packed gate/up SwiGLU and return a half-width output tensor. */
at::Tensor silu_mul_cuda(const at::Tensor& gate_up) {
  qwen_cuda::check_cuda_contiguous(gate_up, "gate_up");
  TORCH_CHECK(gate_up.dim() >= 1, "gate_up must have at least one dimension");
  TORCH_CHECK(gate_up.size(-1) % 2 == 0, "gate_up's last dimension must be even");
  c10::cuda::CUDAGuard guard(gate_up.device());

  auto output_sizes = gate_up.sizes().vec();
  const int width = gate_up.size(-1) / 2;
  output_sizes.back() = width;
  auto output = at::empty(output_sizes, gate_up.options());
  const int64_t elements = output.numel();
  constexpr int threads = 256;
  const int blocks = std::min<int64_t>((elements + threads - 1) / threads, 4096);
  const auto stream = at::cuda::getCurrentCUDAStream(gate_up.get_device());

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      gate_up.scalar_type(),
      "qwen_cuda_silu_mul",
      [&] {
        qwen_cuda::silu_mul_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            gate_up.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), elements, width);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
