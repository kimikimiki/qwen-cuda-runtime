#include <torch/extension.h>
#include <torch/library.h>

#include "ops.h"

TORCH_LIBRARY(qwen_cuda, library) {
  library.def("rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
  library.def(
      "fused_add_rms_norm(Tensor input, Tensor(a!) residual, Tensor weight, float eps) -> Tensor");
  library.def("silu_mul(Tensor gate_up) -> Tensor");
  library.def(
      "rope_cache(Tensor query, Tensor key, Tensor value, Tensor cos, Tensor sin, "
      "Tensor positions, Tensor(a!) key_cache, Tensor(b!) value_cache, "
      "Tensor block_table, int page_size) -> (Tensor, Tensor)");
  library.def(
      "paged_attention(Tensor query, Tensor key_cache, Tensor value_cache, "
      "Tensor block_table, Tensor context_lens, float scale) -> Tensor");
}

TORCH_LIBRARY_IMPL(qwen_cuda, CUDA, library) {
  library.impl("rms_norm", &rms_norm_cuda);
  library.impl("fused_add_rms_norm", &fused_add_rms_norm_cuda);
  library.impl("silu_mul", &silu_mul_cuda);
  library.impl("rope_cache", &rope_cache_cuda);
  library.impl("paged_attention", &paged_attention_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.doc() = "Registered CUDA operators for qwen-cuda-runtime";
}
