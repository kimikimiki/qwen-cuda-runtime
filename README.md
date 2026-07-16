# qwen-cuda-runtime

一个面向学习与性能实验的 Qwen3 推理项目。模型结构使用纯 PyTorch 表达，关键非 GEMM 路径通过
`TORCH_LIBRARY` 注册为 PyTorch CUDA 算子，并实现了 vLLM 风格的 packed weights、Paged KV
Cache 与 CUDA Graph decode。

本项目不是通用服务框架。当前首要目标是本机 `Qwen3-0.6B`、batch size 1、BF16 低延迟推理，
并用相同 token 输入和输出长度与 vLLM 做可复现对比。

## 实测结果

测试日期：2026-07-16。GPU 测试前通过 `nvidia-smi` 确认没有其他 compute process。

| 环境 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, SM86, 6 GiB |
| Driver | 581.57 |
| PyTorch | 2.11.0+cu130 |
| CUDA runtime / nvcc | 13.0 / 13.2 |
| Model | 本地 Qwen3-0.6B, BF16 |
| Workload | batch=1, greedy, ignore EOS, output=128 |
| 统计 | 每个 shape 预热后取同步运行中位数 |

| Input | Output | qwen-cuda-runtime | vLLM 0.23.0 | Ratio |
|---:|---:|---:|---:|---:|
| 128 | 128 | 178.71 token/s | 178.09 token/s | 1.003x |
| 1024 | 128 | 150.28 token/s | 149.25 token/s | 1.007x |

这里的 `qwen-cuda-runtime` 使用 `production` attention 后端。它由本项目完成模型调度、权重打包、
RoPE/KV 写入、prefill 和 CUDA Graph，但 decode attention 明确复用 vLLM Apache-2.0 的已注册
`paged_attention_v1` CUDA 算子。仓库同时包含完全由本项目实现的 `native` paged-attention，适合学习
和修改，但不把它的性能写成与 vLLM 持平。

原始结果位于 `benchmark/results/`，运行基准后生成；本次版本化样本保存在
`benchmark/baselines/rtx3060_laptop_cu130.json`。不要只比较单个 kernel 微基准；表格比较的是
同模型、同 token IDs、同 batch、同输入/输出长度的完整离线请求。

## 架构

```text
qwen-cuda-runtime/
├── qwen_cuda_runtime/
│   ├── config.py          # 独立于 Transformers 的 Qwen3 配置
│   ├── model.py           # 纯 PyTorch 模型、packed weight loader
│   ├── ops.py             # 注册算子的类型化 Python 边界
│   ├── engine.py          # greedy generation 与 CUDA Graph
│   └── runtime/cache.py   # packed Paged KV Cache 和 block table
├── csrc/
│   ├── registration.cpp   # TORCH_LIBRARY schema 与 CUDA dispatch
│   ├── rms_norm.cu        # RMSNorm、fused residual + RMSNorm
│   ├── activation.cu      # packed SiLU(gate) * up
│   ├── rope_cache.cu      # RoPE 与 packed K/V page append
│   └── paged_attention.cu # native 单 CTA / split-KV 双路径
├── tests/                 # 算子 oracle 与 Hugging Face 整模型对齐
├── benchmark/             # 独占 GPU 的 custom/vLLM 同口径基准
└── docs/overleaf/         # 可直接上传 Overleaf 的中文学习文档
```

依赖方向是单向的：`engine -> model -> ops/runtime -> csrc`。模型层不知道物理 page 的地址计算，
CUDA 算子也不依赖 tokenizer 或请求调度。

## 优化路径

### Packed GEMM

Q、K、V 权重在加载阶段拼为一个矩阵，gate、up 权重也拼为一个矩阵。因此每层从 7 次线性投影
减少为 4 次：packed QKV、O、packed gate-up、down。GEMM 仍调用 `torch.nn.functional.linear`，
由 PyTorch 分派到 cuBLAS/CUTLASS，不重复实现已有的高质量 Tensor Core kernel。

### 注册 CUDA 算子

扩展通过以下形式定义稳定 ABI：

```cpp
TORCH_LIBRARY(qwen_cuda, library) {
  library.def("rms_norm(Tensor input, Tensor weight, float eps) -> Tensor");
  library.def(
      "fused_add_rms_norm(Tensor input, Tensor(a!) residual, "
      "Tensor weight, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(qwen_cuda, CUDA, library) {
  library.impl("rms_norm", &rms_norm_cuda);
  library.impl("fused_add_rms_norm", &fused_add_rms_norm_cuda);
}
```

`Tensor(a!)` 表示 residual 会被原地更新。FakeTensor 实现在 `ops.py` 中注册，使 schema 检查和图工具
能够推导输出元数据。

### Paged KV Cache

逻辑页由 `block_table[request, logical_page]` 映射到物理页。K 使用适合向量读取的布局：

```text
K: [layer, block, kv_head, head_dim / x, page_size, x]
V: [layer, block, kv_head, head_dim, page_size]
x = 16 / element_size
```

每次 reset 只把 `context_lens` 置零。旧 page 不清空，因为 attention 只读取有效长度。这样避免每个
请求开始时的大块显存写入。

### 两种 Decode 后端

| 后端 | 用途 | 实现 |
|---|---|---|
| `native` | 学习、调试、独立运行 | 本仓库 CUDA；短上下文单 CTA，长上下文 split-KV + 二阶段归约 |
| `production` | 达到生产级 batch-1 吞吐 | 本仓库 packed cache + vLLM 注册的 `paged_attention_v1` |
| `auto` | 默认 | 安装 vLLM 时选 `production`，否则回退 `native` |

### CUDA Graph

decode 的 tensor shape 不变，但 token、位置和长度每步变化。项目把这些状态留在 GPU tensor 中，
捕获一个 decode step；graph 末尾执行 argmax、写 token history、更新下一步 input。固定输出长度的
benchmark 不在每个 token 上执行 `.item()`，避免 CPU/GPU 同步破坏吞吐。

## 环境要求

当前仓库按本机环境建立最低版本基线：

- Linux 或 WSL2，NVIDIA driver 能运行 CUDA 13.0 runtime。
- Python 3.10+。
- PyTorch 2.11.0+cu130。
- CUDA runtime 13.0；本机编译器为 nvcc 13.2。
- 默认构建生成 `sm_86` 代码，目标是 RTX 3060 Laptop。其他 GPU 请修改 `setup.py` 中的
  `-gencode` 和 `CMakeLists.txt` 中的 `CUDA_ARCHITECTURES`。
- `production` 后端需要 vLLM；没有 vLLM 时 `native` 后端仍可运行。

CUDA pip wheel 在本环境中把 nvcc 放在 `site-packages/nvidia/cu13`。`setup.py` 会自动发现它，
并在项目 `build/` 下创建未版本化的 `libcudart.so` 链接，不修改系统 CUDA 或虚拟环境文件。

## 构建

使用当前工作区虚拟环境：

```bash
cd /home/linux/AI_infra/qwen-cuda-runtime
MAX_JOBS=1 /home/linux/AI_infra/.ai_infra/bin/python setup.py build_ext --inplace
```

使用单个编译 job 是为了控制包含 PyTorch/CUDA 头文件时的主机内存峰值。也可以使用 CMake，但需要
显式设置与 PyTorch 匹配的 CUDA 13 工具链：

```bash
cmake -S . -B build/cmake \
  -DPython_EXECUTABLE=/home/linux/AI_infra/.ai_infra/bin/python \
  -DCMAKE_CUDA_COMPILER=/home/linux/AI_infra/.ai_infra/lib/python3.10/site-packages/nvidia/cu13/bin/nvcc
cmake --build build/cmake -j1
```

## 使用

```bash
PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python examples/generate.py \
  --model /home/linux/AI_infra/models/Qwen3-0.6B \
  --backend production \
  --prompt "用三句话解释什么是 CUDA warp。" \
  --max-new-tokens 64
```

Python API：

```python
from qwen_cuda_runtime import InferenceEngine

engine = InferenceEngine.from_pretrained(
    "/home/linux/AI_infra/models/Qwen3-0.6B",
    max_seq_len=2048,
    attention_backend="production",
)
result = engine.generate(
    "解释 PagedAttention 为什么能减少 KV Cache 碎片。",
    max_new_tokens=64,
    ignore_eos=True,
)
print(result.text)
print(result.decode_tokens_per_second)
```

`ignore_eos=True` 才走无逐 token 同步的 CUDA Graph 快路径。面向用户的正常生成可设为 `False`，
此时会及时检查 EOS，但 batch-1 吞吐会包含同步代价。

## 测试

```bash
PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python -m pytest tests -q

PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python tests/validate_model.py \
  --model /home/linux/AI_infra/models/Qwen3-0.6B \
  --decode-steps 8
```

当前结果：6 个单元测试通过。整模型首 token argmax 与 Hugging Face 一致；native 和 production
后端在连续 8 步中前 7 步一致。BF16 下不同 attention 归约顺序可能让非常接近的候选 token 在后续
步骤分叉，因此正确性判断同时检查 logits 误差、top-1 和多步 token，而不要求所有实现逐 bit 相同。

## Benchmark

脚本启动前会查询 `nvidia-smi --query-compute-apps`，发现其他 compute process 就立即失败。

```bash
PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python benchmark/benchmark_custom.py \
  --model /home/linux/AI_infra/models/Qwen3-0.6B \
  --backend production --input-lengths 128 1024 --output-length 128 --repeats 5

PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python benchmark/benchmark_vllm.py \
  --model /home/linux/AI_infra/models/Qwen3-0.6B \
  --input-lengths 128 1024 --output-length 128 --repeats 3

PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python benchmark/compare.py
```

当前 WSL 驱动不提供 vLLM V2 runner 要求的 UVA，所以 vLLM 基准进程设置
`VLLM_USE_V2_MODEL_RUNNER=0`。这只切换 vLLM 的 model runner；FlashAttention、融合算子、分页缓存、
`torch.compile` 与 CUDA Graph 保持启用。

## 已知边界

- CUDA Graph 生成路径当前只支持 batch size 1 和固定最大输出长度。
- prefill 当前只支持一个 batch 内等长 prompt，不含 padding mask。
- 权重只支持 bias-free Qwen3 dense BF16/FP16 safetensors，不支持 MoE、量化和 LoRA。
- `production` attention 对 vLLM 是可选运行时依赖；完全独立部署应选 `native`。
- native split-KV 支持超出 4096 token 的上下文，但尚未达到 vLLM 长上下文 kernel 的效率。
- 当前构建只生成 SM86 cubin，不是通用 wheel。
- 这不是 continuous batching server，没有请求调度、抢占、prefix cache 或多租户隔离。

## 学习文档

`docs/overleaf/main.tex` 是可直接上传 Overleaf、使用 XeLaTeX 编译的中文教程。它从 tensor、矩阵乘、
attention 和 KV Cache 讲起，再逐文件解释本项目，最后给出调试与 benchmark 实验。当前 WSL 已安装
`latexmk`、XeLaTeX 和 Biber；可直接使用 LaTeX Workshop 构建，也可在文档目录运行
`latexmk -xelatex main.tex`。已验证生成 23 页 PDF。

## 参考资料

- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Hugging Face Qwen3 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)
- [PagedAttention paper](https://arxiv.org/abs/2309.06180)
- [FlashAttention-2 paper](https://arxiv.org/abs/2307.08691)
- [PyTorch custom C++/CUDA operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)
- [PyTorch operator registration](https://docs.pytorch.org/cppdocs/api/library/registration.html)
- [vLLM project](https://github.com/vllm-project/vllm)

## License

项目代码采用 Apache-2.0。production 后端调用的 vLLM 算子同样采用 Apache-2.0；请保留各上游项目
的许可证与署名。
