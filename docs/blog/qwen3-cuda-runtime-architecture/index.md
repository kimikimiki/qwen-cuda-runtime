---
title: "从模型到运行时：为 Qwen3-0.6B 搭一套可优化的 CUDA 骨架"
published: 2026-05-12
description: "拆解 Qwen3-0.6B 的 GQA、QK Norm、RoPE、SwiGLU 与推理数据流，并用 PyTorch dispatcher、Paged KV Cache 和显存池搭建可复现的 CUDA 运行时。"
tags: ["CUDA", "Qwen3", "PyTorch", "LLM Inference"]
image: ""
---

一个大模型推理项目是否有深度，不取决于仓库里有多少 `.cu` 文件，而取决于它有没有回答三个问题：模型的真实数据流是什么，瓶颈为什么出现，框架边界是否允许我们替换一个算子而不重写整个系统。

这组文章实现的是一个专门面向 `Qwen3-0.6B`、batch size 1、BF16、RTX 3060 Laptop（SM86）的推理运行时。模型图由 PyTorch 表达，RMSNorm、SwiGLU、Q/K 融合、native Paged Attention 和 W8A16 通过 `TORCH_LIBRARY` 注册为 PyTorch CUDA 算子。目标不是再造一个通用 vLLM，而是把模型、调度、缓存和 kernel 的边界拆清楚，再对确定的瓶颈动刀。

![Qwen3-0.6B decoder 与运行时分层](./figures/qwen3-runtime.svg)

图中左侧是一个 decoder layer 的数据流，右侧是项目的单向依赖。接下来先解释模型，再解释为什么软件必须这样分层。

## 1. 固定问题，而不是先写通用框架

本项目读取本地 `Qwen3-0.6B` checkpoint，实际配置为：

| 参数 | 数值 |
|---|---:|
| hidden size | 1024 |
| intermediate size | 3072 |
| decoder layers | 28 |
| query heads | 16 |
| key/value heads | 8 |
| head dimension | 128 |
| vocabulary size | 151936 |
| dtype | BF16 |

因此 query 的宽度不是 hidden size，而是

$$
H_q = 16 \times 128 = 2048,
$$

key 和 value 的宽度分别为

$$
H_{kv} = 8 \times 128 = 1024.
$$

每个 KV head 服务两个 query head，GQA group size 为

$$
G = \frac{H_q/128}{H_{kv}/128} = \frac{16}{8} = 2.
$$

这些常数不是文档装饰。后续 `head_dim=128` 的 warp 映射、一个 KV head 复用两个 query head、packed QKV 的切分位置，都来自这里。把 shape 固定下来，才有资格删除无用分支。

Qwen3 技术报告给出了整个系列的 dense/MoE 规模与统一 thinking/non-thinking 模式；本文只实现其中的 0.6B dense 推理路径，不把 MoE、训练或动态 batch 混进同一个抽象。[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)

## 2. 一个 decoder layer 到底算什么

令输入为 $X \in \mathbb{R}^{B\times T\times 1024}$。加载 checkpoint 时，将 Q、K、V 权重沿输出维拼接：

$$
[Q,K,V] = X[W_Q;W_K;W_V]^T.
$$

一次 GEMM 的输出宽度为

$$
2048 + 1024 + 1024 = 4096.
$$

这不是把三次矩阵乘“数学融合”，而是减少三次独立 dispatch，让 cuBLAS 在更宽的 $N$ 维上工作。类似地，SwiGLU 的 gate/up 权重也拼成一个 $6144\times 1024$ 矩阵。

Qwen3 在 attention 前对每个 Q/K head 单独做 RMSNorm。对一个 128 维 head $x$：

$$
\operatorname{RMSNorm}(x)_i =
\frac{x_i}{\sqrt{\frac{1}{128}\sum_{j=0}^{127}x_j^2+\epsilon}}w_i.
$$

这里平方和、倒数平方根以及后续 attention 点积都用 FP32 累加，输入输出保持 BF16。BF16 的动态范围接近 FP32，但尾数较短；把归约也降到 BF16 会让误差随 head 维度累积。

RoPE 使用 half-vector pairing。若 $d=128$、$h=d/2$，则

$$
\operatorname{rotate}(x)_i =
\begin{cases}
-x_{i+h}, & i<h,\\
x_{i-h}, & i\ge h.
\end{cases}
$$

位置 $p$ 上的旋转结果为

$$
x'_i = x_i\cos(p\theta_i) + \operatorname{rotate}(x)_i\sin(p\theta_i).
$$

GQA attention 对 query head $r$ 使用 KV head $\lfloor r/G\rfloor$：

$$
O_r = \operatorname{softmax}\left(
\frac{Q_rK_{\lfloor r/G\rfloor}^T}{\sqrt{128}}
\right)V_{\lfloor r/G\rfloor}.
$$

MLP 使用 SwiGLU：

$$
\operatorname{MLP}(x)=W_{down}
\left(\operatorname{SiLU}(W_{gate}x)\odot W_{up}x\right).
$$

这些公式决定了可以融合什么。Q/K RMSNorm 与 RoPE 都在同一个 head 上逐元素工作，中间只需要一个平方和，因此适合融合；O projection 与后续 residual 的数据复用关系不同，强行塞进同一个 kernel 会破坏 cuBLAS 路径。

## 3. Prefill 和 decode 是两种完全不同的负载

prefill 一次处理 $T$ 个 token。线性层是矩阵乘矩阵，attention 计算量随 $T^2$ 增长；只要 $T$ 足够大，Tensor Core 有较好的 tile 利用率。

decode 每步只有一个 token。线性层退化为 GEMV：

$$
y_j = \sum_{k=0}^{K-1}x_kw_{jk}.
$$

BF16 权重每项 2 byte，每项贡献一次乘加，即 2 FLOP。忽略输入 cache 与输出写回，算术强度上界约为

$$
I_{GEMV}\approx\frac{2\ \text{FLOP}}{2\ \text{byte}}=1\ \text{FLOP/byte}.
$$

这是典型的显存带宽瓶颈。LM head 还要读取 $151936\times 1024$ 个权重值；上下文很短时，它比 attention 更昂贵。反过来，decode attention 每步要读取此前全部 KV，成本随 context length 线性增长。于是不存在一个覆盖所有长度的“万能优化”：短上下文先优化固定 GEMV 与 launch，长上下文先优化 KV 数据流和 prefill。

OneFlow 的 softmax 优化同样按列宽选择 warp、shared-memory block 或重复读取路径，而不是用一个 kernel 覆盖所有 shape。这种分段思想比某一条具体指令更重要。[OneFlow：如何实现一个高效的 Softmax CUDA kernel](https://www.oneflow.org/a/share/jishuboke/54.html)

## 4. 为什么分成 engine、model、ops、runtime、csrc

dlog 对 CUB 的拆解把 Device、Dispatch、Kernel、Agent、Block、Warp、Thread 分成不同职责。这里不照搬类名，但保留同一原则：接口与数据结构优先，策略不能和最底层指令揉在一起。[dlog：CUB 归约的分层设计](https://dlog.com.cn/posts/cuda09/cub/)

### 4.1 engine：只管请求状态与 graph

`engine.py` 持有静态 input、token history 和 CUDA Graph。它知道 prompt 长度与生成步数，但不知道物理 KV 地址。固定长度 benchmark 不在每个 token 上 `.item()`，argmax、history 写入和下一步 input 更新都留在 graph 中。

### 4.2 model：只表达 Qwen 数据流

`model.py` 负责 28 层 decoder、packed weight loader 与 prefill/decode 分支。模型层只看到 `key_cache`、`value_cache`、`block_table`，不计算 packed K 的字节偏移。

### 4.3 runtime：只拥有缓存与页表

`runtime/cache.py` 一次性分配所有 layer 的 KV storage 和 block table，后续 reset 只将 `context_lens` 置零。旧 page 不清空，因为 attention 只读取有效 context。这样既利用 PyTorch caching allocator，也避免请求间反复 `cudaMalloc/cudaFree` 和无意义的显存清零。

K/V layout 与 vLLM `paged_attention_v1` 兼容：

```cpp
// x = 16 / element_size. For BF16, x = 8.
// K: [layer, block, kv_head, head_dim / x, page_size, x]
// V: [layer, block, kv_head, head_dim, page_size]
```

逻辑页通过

$$
\text{physical page}=\text{block\_table}[request,\lfloor position/page\_size\rfloor]
$$

翻译到物理页。PagedAttention 原论文指出，非连续物理 block 换来的是低碎片和按需增长，但 kernel 需要承担页表读取与额外分支。[PagedAttention paper](https://arxiv.org/abs/2309.06180)

### 4.4 ops/csrc：稳定 schema 与 CUDA 实现

PyTorch 官方建议先定义 operator schema，再为 CUDA dispatch key 注册实现；若希望图工具理解算子，还要提供 FakeTensor kernel。[PyTorch Custom C++ and CUDA Operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)

```cpp
TORCH_LIBRARY(qwen_cuda, library) {
  library.def(
      "qk_norm_rope_cache(Tensor query, Tensor key, Tensor value, "
      "Tensor query_weight, Tensor key_weight, float epsilon, "
      "Tensor cos, Tensor sin, Tensor positions, "
      "Tensor(a!) key_cache, Tensor(b!) value_cache, "
      "Tensor block_table, int page_size) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(qwen_cuda, CUDA, library) {
  library.impl("qk_norm_rope_cache", &qk_norm_rope_cache_cuda);
}
```

`Tensor(a!)` 与 `Tensor(b!)` 明确 cache 会原地修改。这个 alias contract 不是形式主义；编译、functionalization 和 graph capture 都依赖它。

Python 侧只负责类型化边界：

```python
@torch.library.register_fake("qwen_cuda::qk_norm_rope_cache")
def _qk_norm_rope_cache_fake(
    query, key, value, query_weight, key_weight, epsilon,
    cos, sin, positions, key_cache, value_cache, block_table, page_size,
):
    """Describe fused outputs without touching cache storage."""
    return torch.empty_like(query), torch.empty_like(key)
```

## 5. native 与 production 后端为什么同时存在

`native` 完全使用本仓库的 CUDA Paged Attention，适合观察 warp 映射、online softmax 与 split-KV。`production` 复用 vLLM Apache-2.0 的 `paged_attention_v1`，同时保留本项目的模型图、Q/K 融合、cache、CUDA Graph 和 benchmark。

这不是回避自研。反而，双后端提供了两个不同基线：

- native 回答“自己的数据流优化是否真的有效”；
- production 回答“除 attention 外的调度和算子是否达到工业基线”；
- vLLM 完整请求回答“端到端是否接近成熟运行时”。

下一篇将只进入 attention 热路径：为什么四次 Q/K 遍历可以变成两个 kernel，为什么短 context 按 KV head 组织 CTA，而长 context 必须 split-KV，以及为什么最后要捕获两张 CUDA Graph。

## 参考资料

1. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
2. [PyTorch Custom C++ and CUDA Operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)
3. [PyTorch Operator Registration](https://docs.pytorch.org/cppdocs/api/library/registration.html)
4. [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
5. [dlog：CUDA 学习之路[9]，CUB 归约的分层设计](https://dlog.com.cn/posts/cuda09/cub/)
6. [OneFlow：如何实现一个高效的 Softmax CUDA kernel](https://www.oneflow.org/a/share/jishuboke/54.html)
