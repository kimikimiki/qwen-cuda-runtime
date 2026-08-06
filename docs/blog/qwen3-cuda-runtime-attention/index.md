---
title: "Qwen3 Attention 深挖：QK 融合、Grouped PagedAttention 与双 CUDA Graph"
published: 2026-05-29
description: "从 Q/K RMSNorm 与 RoPE 融合开始，推导 GQA online softmax、短长上下文 dispatch、split-KV 归约和双 CUDA Graph，并给出 RTX 3060 实测。"
tags: ["CUDA", "Attention", "PagedAttention", "Qwen3"]
image: ""
---

Qwen3-0.6B 的 decode attention 不大：16 个 query head、8 个 KV head、head dimension 128。正因为矩阵小，launch 次数、重复访存和并行度选择会直接反映到 token latency。把 FlashAttention 的大 tile 结论机械套到 batch-one decode 上，通常得不到正确答案。

这一篇从两个实际问题开始：Q/K 为什么被重复读，短 context 为什么不该按每个 query head 重读 KV。然后再处理长 context 的并行度和 CUDA Graph dispatch。

## 1. 第一条 roofline：少发 kernel，少写中间张量

原始数据流为：

$$
Q' = \operatorname{RoPE}(\operatorname{RMSNorm}(Q)),
$$

$$
K' = \operatorname{RoPE}(\operatorname{RMSNorm}(K)).
$$

若 RMSNorm 和 RoPE 分开，Q 与 K 分别要经历两次读取、一次中间写入和一次最终写入；K 还要追加到 paged cache。每个 token 的数学量不大，四次 kernel launch 在 28 层中重复，不能被大 GEMM 隐藏。

![Q/K RMSNorm、RoPE 与 Cache 写入融合](./figures/qk-fusion.svg)

### 1.1 一个 warp 为什么刚好处理一个 128 维 head

一个 warp 有 32 个 lane。让 lane $l$ 持有

$$
\{l,l+32,l+64,l+96\}
$$

四个元素，则 RoPE 的 half-vector 配对恰好是本 lane 的第 0/2 项和第 1/3 项。四个值先留在寄存器中，局部平方和用 FP32 累加，再用 shuffle 完成 warp 归约：

```cpp
float square_sum = 0.0F;
#pragma unroll
for (int item = 0; item < 4; ++item) {
  values[item] = to_float(input[lane + item * 32]);
  square_sum = fmaf(values[item], values[item], square_sum);
}
square_sum = warp_sum(square_sum);
square_sum = __shfl_sync(0xffffffff, square_sum, 0);
const float inverse_rms = rsqrtf(square_sum / 128.0F + epsilon);
```

归一化后不写 global memory，直接在寄存器中取配对值做 RoPE。Q kernel 最终只写 rotated Q；K/V kernel 同时写 contiguous rotated K、packed K cache 与 V cache。

### 1.2 为什么不保留通用 head dimension

这个映射依赖 $128/32=4$，half-vector 距离 64 也正好对应 `item ^ 2`。如果为了支持 80、96、256，把 lane-local pairing 改成动态索引和边界分支，当前唯一模型会为不存在的需求付费。

因此 schema 在 host 端显式拒绝其他 shape。代价是它不是通用 Qwen 库；收益是 kernel 的索引、寄存器数组和循环都能编译期展开。回退不是在 kernel 内写慢分支，而是由上层换实现。

实测融合后，128/1024/4096/8192 prompt 的 prefill 中位时间分别约改善 7.4%、8.2%、6.8%、4.8%。decode 只改善约 0.1% 到 1.1%，因为单 token 的 Q/K 数据量相对 28 层 GEMV 较小。这个结果说明融合有效，但也说明下一刀必须落在 attention 或权重流量，而不是继续堆 element-wise fusion。

## 2. 第二条 roofline：GQA 的 KV 只应读取一次

对 query head $r$，对应 KV head 为

$$
h_{kv}=\left\lfloor\frac{r}{G}\right\rfloor,\qquad G=2.
$$

朴素 kernel 以 query head 为 CTA 单位。这样两个相邻 query head 会把同一个 $K_{h_{kv}}$ 和 $V_{h_{kv}}$ 各读一次。短 context 版本还先把所有 logits 写到 shared memory，归一化后再第二遍读取 V。

优化后的 CTA 单位是 KV head。四个 warp 分担 token，CTA 内同时维护两个 query head 的 softmax 状态：

![Grouped-query online softmax CTA](./figures/grouped-online-softmax.svg)

每读取一个 K/V token，就计算两次 QK 点积，但 K/V 只读取一次。对一个 score $s_i$，维护 running max $m_i$、归一化分母 $l_i$ 和未归一化输出 $o_i$。稳定 online softmax 递推为

$$
m_i=\max(m_{i-1},s_i),
$$

$$
l_i=l_{i-1}e^{m_{i-1}-m_i}+e^{s_i-m_i},
$$

$$
o_i=o_{i-1}e^{m_{i-1}-m_i}+V_i e^{s_i-m_i}.
$$

最终结果是

$$
O=\frac{o_n}{l_n}.
$$

这与 materialize logits 后做 softmax 数学等价，但 global/shared storage 不随 context 增长。

### 2.1 四个 warp 的局部状态怎么合并

四个 warp 处理互不相交的 token 序列，各自产生 $(m_w,l_w,o_w)$。CTA 的全局最大值为

$$
m=\max_w m_w.
$$

合并分母与分子：

$$
l=\sum_w l_w e^{m_w-m},
$$

$$
o=\sum_w o_w e^{m_w-m}.
$$

shared memory 只保存 `4 warps x 2 query groups x 128 dims` 的 FP32 partial，以及每个 partial 的 max/sum。它的大小与 context 无关，也没有 context-sized logits buffer。

这里的 shared layout 按 `[warp][group][dim]` 连续存储。合并阶段只有 warp 0 读取固定 group 的相同 dim，lane 连续访问连续 dim，不需要额外 padding 或 swizzle；盲目加入 bank-conflict padding只会增大地址计算。

### 2.2 资源代价

GQA 复用不是免费午餐。每个 lane 要为两个 query head 保留 query fragment、running accumulator 和统计量，寄存器压力高于单 query-head kernel；CTA 还要保存四份 partial。对 Qwen3-0.6B 的 group size 2、head dimension 128，这个交换成立。若 group size 增长到 8，寄存器可能降低 occupancy，需要改成更小的 group tile 或多阶段 kernel。

## 3. 为什么 256 token 后切到 split-KV

短 kernel 一共只有 `batch x 8 KV heads` 个 CTA。context 增长后，每个 CTA 循环太久，而 GPU 上可并发的 CTA 数不增加。此时减少中间数据不再是第一目标，增加并行度才是。

长路径把 context 切成 64-token partition：

$$
P=\left\lceil\frac{T}{64}\right\rceil.
$$

每个 `[request, kv_head, partition]` 启动一个 warp，产生每个 query head 的 FP32 partial output、partition max 和 partition sum。第二个 kernel 再按上面的稳定公式合并 partitions。

split-KV 的代价包括：

- 写入并再次读取 FP32 partial output；
- 多一次 reduction kernel；
- scratch 大小随最大 context 增长。

它的收益是 CTA 数从 8 增长为 $8P$。对 1K、4K、8K context，这比让 8 个 CTA 串行扫描全部 KV 更容易占满 SM。

OneFlow softmax 也按 `num_cols` 在 warp、shared-memory block 和重复读取实现之间 dispatch；共同点不是代码长得相同，而是承认“低中间流量”和“高并行度”的最优点随 shape 变化。[OneFlow Softmax CUDA 优化](https://www.oneflow.org/a/share/jishuboke/54.html)

## 4. 一次失败：同时 launch 两个路径

最初让 short kernel 和 long kernel 每层都 launch，再由 device 上的 `context_lens` 立即 return。这样 graph 可以跨过 256 token，无需重捕获。

结果是短 context 得到约 5% 提升，但 1K 以上回退约 1.8%。原因不是 long kernel 变慢，而是 28 层每层多了一个无效 kernel。即使在 CUDA Graph 内，GPU 仍要调度这些节点。

解决方法是捕获两张 graph：

![双 CUDA Graph dispatch](./figures/dual-graph-dispatch.svg)

主机本来就知道 `prompt_length` 和循环中的 `step`，因此可计算

$$
T_{current}=T_{prompt}+step+1.
$$

这个判断不读取 device tensor，不产生同步。每一步只 replay short 或 long graph。跨过 256 时换 graph，静态 input、cache 和 token history 仍是同一组 GPU tensor。

```python
for step in range(new_tokens - 1):
    context = prompt_length + step + 1
    mode = "short" if context <= 256 else "long"
    self.graphs[mode].replay()
```

这个优化的实质是把 shape dispatch 放回 host policy 层，而不是继续给 kernel 加分支。OneFlow runtime 对 CUDA stream 异步 launch 与 CPU 开销重叠的讨论，也说明调度本身是性能模型的一部分。[OneFlow Runtime 设计](https://www.oneflow.org/a/share/jishuboke/55.html)

## 5. 数值验证与性能结果

算子测试不只比较最终 attention。测试先检查：

1. fused Q/K RMSNorm 是否匹配 FP32 oracle；
2. half-vector RoPE 是否匹配 PyTorch 表达；
3. logical page 到 packed K/V cache 的写入是否正确；
4. native attention 是否匹配显式 GQA softmax。

BF16 容差采用 `rtol=3e-2, atol=3e-2` 检查 attention。online softmax 与 PyTorch reduction 顺序不同，不要求逐 bit 相同。

RTX 3060 Laptop、batch 1、输出 128 token 的 native decode 中位吞吐：

| Prompt | 优化前 native | QK 融合 + grouped short + 双图 |
|---:|---:|---:|
| 128 | 112.61 token/s | 122.36 token/s |
| 1024 | 100.22 token/s | 100.90 token/s |
| 4096 | 72.01 token/s | 72.36 token/s |

128 token 提升约 8.7%；1K/4K 基本不回退，符合 dispatch 设计。8K 连续测试会受笔记本 GPU 温度和频率变化影响，观察值约 56-57 token/s，因此不宣称稳定提升。

native 仍明显慢于 vLLM 的 production attention，尤其长 context。项目保留 `production` 后端作为工业基线，不把“完全自研”当作掩盖性能差距的理由。PagedAttention 原论文也明确指出页表、分支和变长处理会带来额外 kernel latency，block size 与并行度必须共同调优。[PagedAttention paper](https://arxiv.org/abs/2309.06180)

## 6. 边界与回退

- fused Q/K kernel 只支持 FP16/BF16、head dimension 128；其他模型必须回退。
- grouped short path 最多支持 4 个 query head/KV head；当前 Qwen 为 2。
- 256 是本机 SM86、batch-one 的 dispatch 点，不应当抄到不同 GPU 和 batch。
- native long path 使用 FP32 scratch，极长 context 会增加 graph pool 占用。
- production 后端要求安装 vLLM；无 vLLM 时仍能用 native 完整运行。

下一篇处理 decode 的另一个主瓶颈：为什么 M=1 时 Tensor Core 不是答案，为什么一个慢 WMMA kernel 应该被删除，以及如何用只量化 LM head 的 W8A16 在质量门槛内减少显存流量。

## 参考资料

1. [OneFlow：如何实现一个高效的 Softmax CUDA kernel](https://www.oneflow.org/a/share/jishuboke/54.html)
2. [OneFlow Runtime 的异步 CUDA Stream 设计](https://www.oneflow.org/a/share/jishuboke/55.html)
3. [PagedAttention paper](https://arxiv.org/abs/2309.06180)
4. [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
5. [dlog：CUB 归约的分层设计](https://dlog.com.cn/posts/cuda09/cub/)
