# 风格与优化要点

- 叙事沿用 dlog 的“先接口与模块边界、再逐层下钻”节奏，不从 kernel 代码直接开场。
- 每项优化先写理论瓶颈，再写数据通路、适用 shape、资源代价和回退路径。
- 借鉴 OneFlow softmax 的分段策略：短上下文用 grouped-GQA CTA，长上下文用 split-KV；不存在覆盖所有长度的单一最优 kernel。
- 对成熟库保持诚实：BF16 GEMM 交给 cuBLAS；自研 WMMA 只有约 70% 性能，删除而非包装成成果。
- benchmark 只使用项目脚本在无其他 CUDA compute process 时得到的数据，完整保留 8K 落后 vLLM 的结果。
- 量化同时报告 microbenchmark、teacher-forced top-1 和自由生成可能分叉的边界，不使用“无损”措辞。
- 图只解释 Qwen block、Q/K 融合、GQA 在线 softmax、双 CUDA Graph 和 W8 分组映射。
