# Qwen3 CUDA Runtime 专栏

这组文档按“模型结构与运行时边界、attention 数据流、带宽优化与验证”的顺序解释项目。正文中的
性能数据来自 RTX 3060 Laptop GPU 的同机实验，不包含模型权重、提示数据或其他私有数据。

1. [从模型到运行时：为 Qwen3-0.6B 搭一套可优化的 CUDA 骨架](qwen3-cuda-runtime-architecture/index.md)
2. [Qwen3 Attention 深挖：QK 融合、Grouped PagedAttention 与双 CUDA Graph](qwen3-cuda-runtime-attention/index.md)
3. [Qwen3 Decode 的内存墙：LM-head W8A16、失败的 WMMA 与完整 Benchmark](qwen3-cuda-runtime-w8a16-benchmark/index.md)

每篇文章都采用同一验证原则：先给出数学和访存上界，再解释 kernel 机制、适用 shape 与代价，最后
报告端到端结果。没有通过性能或质量门槛的实现不会保留在正式代码中，但其失败原因会记录在文章里。
