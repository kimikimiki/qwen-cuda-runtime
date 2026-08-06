---
title: "Qwen3 Decode 的内存墙：LM-head W8A16、失败的 WMMA 与完整 Benchmark"
published: 2026-06-16
description: "解释 batch-one GEMV 的带宽上界，推导 128-value group W8A16 kernel，记录被删除的慢 WMMA 实验，并用质量门控和 128 到 8192 prompt 对比 vLLM。"
tags: ["CUDA", "Quantization", "W8A16", "Benchmark"]
image: ""
---

“用了 Tensor Core”不是性能结论，“INT8 几乎无损”也不是质量结论。Qwen3-0.6B 的最后一轮优化先后经历了两个相反结果：自写 BF16 WMMA 比 cuBLAS 慢，删除；W8A16 microbenchmark 很快，但全层量化没有通过质量门槛，也删除。最后留下的只有 LM-head W8A16。

这篇完整记录选择过程，包括不利数据。

## 1. M=1 时，问题是权重流量

decode 每步线性层的输入只有一行。对 $W\in\mathbb{R}^{N\times K}$：

$$
y_j=\sum_{k=0}^{K-1}x_kw_{jk}.
$$

每个 BF16 权重 2 byte，每项点积产生 2 FLOP，因此忽略 cache reuse 后

$$
I\approx 1\ \text{FLOP/byte}.
$$

Tensor Core 的高峰值吞吐只有在 tile 中有足够的 $M,N,K$ 复用时才有意义。$M=1$ 要么浪费大部分 MMA tile，要么回到 GEMV 数据流；两种情况都不能减少权重必须从显存读一次这个下界。

Qwen3-0.6B 的 tied LM head 为

$$
W_{lm}\in\mathbb{R}^{151936\times 1024}.
$$

仅 BF16 权重约 296.75 MiB。短 context 下，每个 token 都要读这块权重，而 attention 读取的 KV 还很小，所以 LM head 是最值得先压缩的固定流量。

## 2. 为什么 WMMA 实验必须删除

RTX 3060 属于 Ampere SM86。官方 tuning guide 给出的 Tensor Core 路径支持 FP16/BF16 输入，BF16 使用 FP32 accumulator。[NVIDIA Ampere Tuning Guide](https://docs.nvidia.com/cuda/archive/11.0/pdf/Ampere_Tuning_Guide.pdf)

项目实现并测试了两版固定 shape WMMA：

1. `16x128` CTA，8 个 warp 分别计算 `16x16` output fragment；
2. gate/up 两个 accumulator 共享 input fragment，并在 accumulator 后直接做 SwiGLU。

第一版用 shared memory 复用 A tile，但每个 K tile 的 CTA barrier 太贵。改成各 warp 直接加载 A 后，小 $M$ 有改善，但多数 shape 仍慢于 cuBLAS。第二版虽然省掉 6144 维中间 tensor，实测仍为：

| Shape | cuBLAS + CUDA SwiGLU | fused WMMA + SwiGLU | Speedup |
|---|---:|---:|---:|
| `16x1024 @ 6144x1024^T` | 0.07885 ms | 0.11264 ms | 0.70x |

原因包括：

- 16 行太小，自定义 CTA 的 fragment 调度和双 accumulator 成本占比高；
- cuBLAS 已经针对固定 BF16 GEMM 选择成熟 kernel；
- 省下的 activation 读写不足以抵消慢 GEMM；
- decode 的 $M=1$ 根本不满足 WMMA kernel 的 16 行 contract。

因此正式仓库没有 `tensor_core_mlp.cu`。BF16 matrix prefill 继续调用 cuBLAS，decode 量化路径改从“减少 byte”而不是“增加 FLOP/s”入手。dlog 对 CUDA 的讨论也强调：绝大多数成熟 GEMM 不该为了手写而手写，只有突破现有抽象和数据流时才值得下沉。[dlog：CUDA 学习之路[0]](https://dlog.com.cn/posts/cuda00/cuda%E5%AD%A6%E4%B9%A0%E4%B9%8B%E8%B7%AF/)

## 3. 从 per-row W8 到 128-value group W8

先对每个输出行使用一个 scale：

$$
s_j=\frac{\max_k|w_{jk}|}{127},\qquad
q_{jk}=\operatorname{clip}\left(\operatorname{round}(w_{jk}/s_j),-127,127\right).
$$

这把权重流量减半，但一行中的 outlier 会让其他值浪费量化级。模型级 32-token 验证在第 8 步发生自由生成分叉。

最终将输入维按 128 个值分组。对 group $g$：

$$
s_{jg}=\frac{\max_{k\in g}|w_{jk}|}{127},
$$

$$
q_{jk}=\operatorname{clip}\left(
\operatorname{round}(w_{jk}/s_{jg}),-127,127
\right),\quad k\in g.
$$

反量化点积不物化 BF16 weight：

$$
y_j=\sum_{g=0}^{K/128-1}s_{jg}
\left(\sum_{k\in g}x_kq_{jk}\right).
$$

![W8A16 分组和 warp 映射](./figures/w8a16-layout.svg)

### 3.1 一个 warp 对应一个词表行

每个 128-value group 有 32 个 `int8x4`。lane $l$ 读取第 $l$ 个 32-bit weight word，以及对应的四个 BF16 activation。四项先在 lane 内 FP32 FMA，再做 warp shuffle reduction；lane 0 乘 group scale 并累加 8 个 group。

```cpp
for (int group = 0; group < groups; ++group) {
  const int vector = group * 32 + lane;
  const int32_t weight_word = packed_weight[vector];
  const uint64_t input_word = packed_input[vector];
  const int8_t* w = reinterpret_cast<const int8_t*>(&weight_word);
  const __nv_bfloat16* x =
      reinterpret_cast<const __nv_bfloat16*>(&input_word);

  float partial = 0.0F;
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    partial = fmaf(static_cast<float>(w[item]),
                   __bfloat162float(x[item]), partial);
  }
  partial = warp_sum(partial);
  if (lane == 0) {
    total = fmaf(partial, group_scales[row * groups + group], total);
  }
}
```

一个 block 有 8 个 warp，因此处理 8 个 vocabulary row。权重访问在每个 warp 内连续，activation 很小，会从 cache 重复命中。

这不是 INT8 Tensor Core 路径。activation 仍是 BF16，kernel 将 INT8 权重转成 FP32 后在 CUDA core 上累加。SM86 没有 FP8 Tensor Core，因此项目也不声称支持 FP8。

### 3.2 显存池与总显存的真实代价

为了给 prefill、embedding lookup 和精确模式保留 BF16，INT8 LM head 是副本，不会降低模型常驻总显存；它降低的是每个 decode token 实际读取的权重流量。

- INT8 weight 约 148.38 MiB；
- group scale 为 `151936 x 8 x FP32`，约 4.64 MiB；
- BF16 tied embedding 仍保留约 296.75 MiB。

量化在模型加载后一次完成，decode 不分配量化临时 tensor。输出、cache scratch 和 CUDA Graph storage 继续由 PyTorch caching allocator/graph pool 复用。

## 4. 为什么只量化 LM head

同一个 W8A16 kernel 对 QKV、O、gate/up 和 down 的 microbenchmark 都更快：

| Projection | BF16 cuBLAS | W8A16 | Speedup | Mean abs error |
|---|---:|---:|---:|---:|
| QKV `1024 -> 4096` | 0.05632 ms | 0.03443 ms | 1.64x | 0.00540 |
| O `2048 -> 1024` | 0.06246 ms | 0.03789 ms | 1.65x | 0.00539 |
| gate/up `1024 -> 6144` | 0.07322 ms | 0.03174 ms | 2.31x | 0.00501 |
| down `3072 -> 1024` | 0.06912 ms | 0.04045 ms | 1.71x | 0.00512 |
| LM head `1024 -> 151936` | 0.99072 ms | 0.50688 ms | 1.95x | 0.00530 |

如果只看这张表，结论似乎应该是“全量化”。模型级验证否定了它：

| 模式 | 5 prompts x 32 steps teacher-forced top-1 |
|---|---:|
| LM-head W8A16 | 99.375% |
| all-layer W8A16 | 96.25% |

全层误差进入每个 decoder layer 并累积，未通过 99% 门槛，正式 mode 和 `PackedLinear` 中的 INT8 状态全部删除。LM head 不改变 hidden state 和 KV cache；在 teacher-forced 对照中，它只影响当步 vocabulary ranking，因此通过门槛。

需要强调：teacher-forced 99.375% 不等于自由生成逐 token 99.375%。自由生成一次近似并列 token 分叉后，后续上下文改变，会放大为整段差异。项目把量化设为显式 `weight_quantization="lm_head_int8"`，默认仍是 BF16。

## 5. Benchmark 方法

所有结果来自同一台 RTX 3060 Laptop GPU（SM86，6 GiB）：

- PyTorch `2.11.0+cu130`，CUDA runtime 13.0，nvcc 13.2；
- Qwen3-0.6B BF16，batch 1，greedy，ignore EOS；
- prompt 长度 128、1024、4096、8192，输出 128 token；
- 每个 shape 先 warmup，再同步运行 5 次；
- 脚本在启动时查询 compute process，存在其他 CUDA compute process 就失败；
- Xwayland 是显示进程，不计作 CUDA compute 独占；笔记本温度仍可能影响长时间连续样本。

比较的是完整请求，从 prefill 开始到 128 个输出 token 结束。production 使用本项目的模型、Q/K 融合、cache、graph 与 LM-head kernel，但 decode attention 调用 vLLM Apache-2.0 的 `paged_attention_v1`。vLLM 行是完整 vLLM 0.23.0 BF16 请求。

![Qwen3-0.6B 端到端吞吐](./figures/end-to-end-benchmark.svg)

| Prompt | BF16 production | LM-head W8A16 | vLLM BF16 | W8A16/vLLM |
|---:|---:|---:|---:|---:|
| 128 | 191.85 token/s | 211.75 token/s | 160.77 token/s | 1.317x |
| 1024 | 159.93 token/s | 173.22 token/s | 143.58 token/s | 1.206x |
| 4096 | 96.32 token/s | 100.64 token/s | 101.50 token/s | 0.992x |
| 8192 | 59.08 token/s | 60.64 token/s | 66.10 token/s | 0.917x |

短 prompt 的固定 LM-head 流量占比高，W8 收益为 10.4%；8K 时 attention 和 prefill 占比上升，完整请求收益只剩 2.6%。4K 与 vLLM 基本持平，8K 仍落后 8.3%。这里不能写“全面超过 vLLM”，下一步明确是优化长 prompt prefill，而不是继续压缩已不占主导的 LM head。

## 6. 可复现实验

编译：

```bash
MAX_JOBS=1 python setup.py build_ext --inplace
```

算子与模型测试：

```bash
python -m pytest -q
python -m tests.validate_quantization \
  --model /path/to/Qwen3-0.6B \
  --weight-quantization lm_head_int8 \
  --decode-steps 32
```

同口径 benchmark：

```bash
python -m benchmark.benchmark_custom \
  --model /path/to/Qwen3-0.6B \
  --backend production \
  --weight-quantization lm_head_int8 \
  --input-lengths 128 1024 4096 8192 \
  --output-length 128 --repeats 5

python -m benchmark.benchmark_vllm \
  --model /path/to/Qwen3-0.6B \
  --input-lengths 128 1024 4096 8192 \
  --output-length 128 --repeats 5
```

## 7. 结论与下一步

这轮优化留下四条可复用结论：

1. decode GEMV 的第一上界是 byte，不是 Tensor Core FLOP/s；
2. microbenchmark 通过不代表模型质量通过；
3. 自定义 kernel 慢于成熟库时，删除代码比保留“技术展示”更专业；
4. 完整曲线比单一 128-token shape 更诚实，8K 差距必须进入下一轮目标。

若继续优化，优先级应是 4K/8K prefill：检查 SDPA backend、按 prompt shape 选择 FlashAttention/CUTLASS 路径，并用 Nsight Compute 区分 GEMM、attention 与频率下降。KV INT8 只有在 K/V 读取成为主导且质量校准通过后才值得加入；不能因为 W8 LM head 成功，就推断 cache 量化也会无损。

## 参考资料

1. [NVIDIA Ampere GPU Architecture Tuning Guide](https://docs.nvidia.com/cuda/archive/11.0/pdf/Ampere_Tuning_Guide.pdf)
2. [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
3. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
4. [PyTorch Custom C++ and CUDA Operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)
5. [dlog：CUDA 学习之路[0]，什么时候需要手写 CUDA](https://dlog.com.cn/posts/cuda00/cuda%E5%AD%A6%E4%B9%A0%E4%B9%8B%E8%B7%AF/)
6. [OneFlow：如何实现一个高效的 Softmax CUDA kernel](https://www.oneflow.org/a/share/jishuboke/54.html)
