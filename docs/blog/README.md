# Qwen3 CUDA Runtime 专栏

这篇长教程按“基础 tensor、Qwen 数学、完整数据流、性能上界、CUDA 实现、质量与性能验证”的顺序
解释项目。正文中的性能数据来自 RTX 3060 Laptop GPU 的同机实验，不包含模型权重、提示数据或
其他私有数据。

1. [从 Qwen3 数学到 CUDA Kernel：0.6B 推理运行时的完整实现与优化](qwen3-cuda-runtime-from-model-to-kernel/index.md)

文章与 83 页 Overleaf 学习文档采用同一条推导主线和同一份 baseline。每个优化先给出数学和访存
上界，再解释 kernel 机制、适用 shape 与代价，最后报告端到端结果。没有通过性能或质量门槛的实现
不会保留在正式代码中，但其失败原因会记录在文章里。
