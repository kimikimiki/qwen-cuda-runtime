# qwen-cuda-runtime

一个面向学习与性能实验的 Qwen3 推理项目。模型结构使用纯 PyTorch 表达，关键非 GEMM 路径通过
`TORCH_LIBRARY` 注册为 PyTorch CUDA 算子，并实现了 vLLM 风格的 packed weights、Paged KV
Cache、双路径 CUDA Graph decode，以及质量门控的 LM-head W8A16。

本项目不是通用服务框架。当前首要目标是本机 `Qwen3-0.6B`、batch size 1、BF16 低延迟推理，
并用相同 token 输入和输出长度与 vLLM 做可复现对比。

## 实测结果

测试日期：2026-08-06。GPU 测试前通过 `nvidia-smi` 确认没有其他 compute process；唯一可见进程
为 WSL 图形显示使用的 Xwayland，不是 CUDA compute process。

| 环境 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, SM86, 6 GiB |
| Driver | 581.57 |
| PyTorch | 2.11.0+cu130 |
| CUDA runtime / nvcc | 13.0 / 13.2 |
| Model | 本地 Qwen3-0.6B, BF16 |
| Workload | batch=1, greedy, ignore EOS, output=128 |
| 统计 | 每个 shape 预热后取同步运行中位数 |

下表是完整请求输出吞吐，即 `128 / (prefill_seconds + decode_seconds)`。它不包含模型加载、
tokenization 和 detokenization，也不是多用户服务端的 aggregate throughput：

| Input | BF16 production | LM-head W8A16 | vLLM 0.23.0 BF16 | BF16 / vLLM | W8A16 / BF16 | W8A16 / vLLM |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 191.85 token/s | 211.75 token/s | 160.77 token/s | 1.193x | 1.104x | 1.317x |
| 1024 | 159.93 token/s | 173.22 token/s | 143.58 token/s | 1.114x | 1.083x | 1.206x |
| 4096 | 96.32 token/s | 100.64 token/s | 101.50 token/s | 0.949x | 1.045x | 0.992x |
| 8192 | 59.08 token/s | 60.64 token/s | 66.10 token/s | 0.894x | 1.026x | 0.917x |

三种比值不能混用：`BF16 / vLLM` 比较未量化 runtime 与 vLLM；`W8A16 / BF16` 才是启用
LM-head W8A16 带来的项目内增量；`W8A16 / vLLM` 比较最终可选配置与外部 baseline。因而 W8A16
自身在四个 prompt 长度上的完整请求加速分别为 `1.104x`、`1.083x`、`1.045x`、`1.026x`，不是
`1.317x` 到 `0.917x`。

这里的 `production` attention 后端由本项目完成模型调度、权重打包、
RoPE/KV 写入、prefill 和 CUDA Graph，但 decode attention 明确复用 vLLM Apache-2.0 的已注册
`paged_attention_v1` CUDA 算子。仓库同时包含完全由本项目实现的 `native` paged-attention，适合学习
和修改，但不把它的性能写成与 vLLM 持平。4K 已基本持平，8K 仍落后约 8.3%，主要差距位于长
prompt prefill；表格保留这个不利结果。

`LM-head W8A16` 只量化 tied LM head，每 128 个输入通道使用一个 FP32 scale。五类固定提示、每类
32 步的 teacher-forced top-1 一致率为 99.375%；自由生成仍可能因近似并列 token 分叉，因此它是
显式可选项，不是默认的“无损量化”。全层 W8A16 只有 96.25% teacher-forced 一致率，已从正式
代码删除。

原始结果位于 `benchmark/results/`，运行基准后生成；本次版本化样本保存在
`benchmark/baselines/rtx3060_laptop_cu130_optimized.json`。不要只比较单个 kernel 微基准；表格比较的是
同模型、同 token IDs、同 batch、同输入/输出长度的完整离线请求。

旧的 `rtx3060_laptop_cu130.json` 只测试 128/1024 prompt，最大运行长度约为 1168；新基线覆盖到
8192，`max_model_len=8336`。缓存、CUDA Graph 和 vLLM 运行配置不同，因此不能把两轮比值变化直接
归因于某个优化。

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
│   ├── rope_cache.cu      # fused Q/K RMSNorm + RoPE + packed cache append
│   ├── weight_only.cu     # LM-head group-scaled W8A16 GEMV
│   └── paged_attention.cu # native grouped short path / split-KV long path
├── tests/                 # 算子 oracle、整模型对齐与量化质量门控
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

项目实测过一个 `16x128` CTA 的 SM86 BF16 WMMA 方案，以及融合 gate/up+SwiGLU 的固定形状方案。
后者只有 cuBLAS+独立 SwiGLU 的约 70% 性能，因此没有保留慢 kernel。工程结论是按 shape 分派
成熟 Tensor Core 实现，而不是为了展示 WMMA 指令保留负优化代码。

### Q/K 与 Cache 融合

Qwen3 每层的 Q/K head 都要依次执行 RMSNorm、RoPE，K 还要写 paged cache。当前 kernel 以一个
warp 处理一个 128 维 head，在寄存器中完成 FP32 平方和归约、归一化和 half-vector RoPE，然后
直接写 contiguous prefill K 与 packed cache。原来的 Q RMSNorm、K RMSNorm、Q RoPE、K RoPE/cache
四次遍历被压缩为两个 kernel。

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
| `native` | 学习、调试、独立运行 | 本仓库 CUDA；短上下文 grouped-GQA CTA，长上下文 split-KV + 二阶段归约 |
| `production` | 达到生产级 batch-1 吞吐 | 本仓库 packed cache + vLLM 注册的 `paged_attention_v1` |
| `auto` | 默认 | 安装 vLLM 时选 `production`，否则回退 `native` |

### CUDA Graph

decode 的 tensor shape 不变，但 token、位置和长度每步变化。项目把这些状态留在 GPU tensor 中。
native 后端分别捕获 short/long 两张 graph，主机根据已知 token 位置选择 replay，避免每层同时发射
一个无效 kernel；graph 末尾执行 argmax、写 token history、更新下一步 input。固定输出长度的
benchmark 不在每个 token 上执行 `.item()`，避免 CPU/GPU 同步破坏吞吐。

### LM-head W8A16

batch-one decode 的线性层是内存带宽瓶颈，但全层量化没有通过质量门槛。最终仅对 151936x1024 的
tied LM head 建立 INT8 副本；BF16 embedding 原值仍用于输入和精确回退。一个 warp 负责一个词表
输出，使用 `int8x4` 与 `bf16x4` 合并加载；每 128 值归约后乘 FP32 group scale，最终写 BF16 logit。
该形状的 microbenchmark 为约 1.95x，完整请求收益随 attention 占比从短上下文的 10.4% 下降到
8K 上下文的 2.6%。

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
  --weight-quantization lm_head_int8 \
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
    weight_quantization="lm_head_int8",  # omit for exact BF16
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

PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python -m tests.validate_model \
  --model /home/linux/AI_infra/models/Qwen3-0.6B \
  --decode-steps 8

PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python -m tests.validate_quantization \
  --model /home/linux/AI_infra/models/Qwen3-0.6B \
  --weight-quantization lm_head_int8 --decode-steps 32
```

当前结果：7 个单元测试通过。整模型首 token argmax 与 Hugging Face 一致；native 和 production
后端在连续 8 步中前 7 步一致。BF16 下不同 attention 归约顺序可能让非常接近的候选 token 在后续
步骤分叉，因此正确性判断同时检查 logits 误差、top-1 和多步 token，而不要求所有实现逐 bit 相同。

## Benchmark

脚本启动前会查询 `nvidia-smi --query-compute-apps`，发现其他 compute process 就立即失败。

```bash
PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python -m benchmark.benchmark_custom \
  --model /home/linux/AI_infra/models/Qwen3-0.6B \
  --backend production --weight-quantization lm_head_int8 \
  --input-lengths 128 1024 4096 8192 --output-length 128 --repeats 5

PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python -m benchmark.benchmark_vllm \
  --model /home/linux/AI_infra/models/Qwen3-0.6B \
  --input-lengths 128 1024 4096 8192 --output-length 128 --repeats 5

PYTHONPATH=. /home/linux/AI_infra/.ai_infra/bin/python -m benchmark.benchmark_weight_only
```

当前 WSL 驱动不提供 vLLM V2 runner 要求的 UVA，所以 vLLM 基准进程设置
`VLLM_USE_V2_MODEL_RUNNER=0`。这只切换 vLLM 的 model runner；FlashAttention、融合算子、分页缓存、
`torch.compile` 与 CUDA Graph 保持启用。

## 已知边界

- CUDA Graph 生成路径当前只支持 batch size 1 和固定最大输出长度。
- prefill 当前只支持一个 batch 内等长 prompt，不含 padding mask。
- 权重只支持 bias-free Qwen3 dense BF16 safetensors；量化仅支持可选 LM-head W8A16，不支持 MoE、
  全层量化或 LoRA。
- `production` attention 对 vLLM 是可选运行时依赖；完全独立部署应选 `native`。
- native split-KV 支持超出 4096 token 的上下文，但尚未达到 vLLM 长上下文 kernel 的效率。
- 当前构建只生成 SM86 cubin，不是通用 wheel。
- 这不是 continuous batching server，没有请求调度、抢占、prefix cache 或多租户隔离。

## 学习文档

`docs/overleaf/main.tex` 是可直接上传 Overleaf、使用 XeLaTeX 编译的中文教程。它从 tensor、矩阵乘、
attention 和 KV Cache 讲起，再逐文件解释本项目，最后给出调试与 benchmark 实验。当前 WSL 已安装
`latexmk`、XeLaTeX 和 Biber；可直接使用 LaTeX Workshop 构建，也可在文档目录运行
`latexmk -xelatex main.tex`。已验证生成 83 页 PDF，共 17 章；公式、目录、交叉引用、代码清单、
TikZ/PGFPlots 图和参考文献均已完成本地编译检查。

`docs/blog/README.md` 指向一篇与学习文档同顺序的完整长文。文章从 tensor 和逐层 Qwen3 数学开始，
连续推导 Q/K 融合、Paged KV、online softmax、短长 PagedAttention、双 CUDA Graph、GEMM/Tensor
Core 与 LM-head W8A16，最后解释完整请求 benchmark、三种 ratio、失败实验和 8K 长上下文差距。
文中 12 张图均为可编辑的原生 SVG。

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
