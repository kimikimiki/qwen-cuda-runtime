# Overleaf 完整学习文档

`main.tex` 是 `qwen-cuda-runtime` 的完整中文教材，面向只有少量 C++/CUDA 基础、尚未系统学习
Transformer 和大模型推理的读者。内容从 tensor 与矩阵乘开始，逐步解释 Qwen3-0.6B 每一层的数学、
shape 和数据流，再推导项目中的 CUDA 优化、验证方法和 benchmark 口径。

## VS Code 本地编译

在 VS Code 中打开 `main.tex`，使用 LaTeX Workshop 的 **Build LaTeX project**。同目录
`.latexmkrc` 会强制选择 XeLaTeX。也可以运行：

```bash
cd docs/overleaf
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

生成的 `main.pdf` 与中间文件由 Git 忽略。

## Overleaf 云端编译

1. 保持 `docs/overleaf/` 下的目录结构并上传全部源文件。
2. 在 `Menu -> Compiler` 中选择 `XeLaTeX`。
3. 将主文档设为 `main.tex`。
4. 首次构建需要 Biber；引用显示问号时再次编译即可。

文档不依赖 shell escape、minted 或外部字体文件。代码使用 `listings`，图使用 TikZ/PGFPlots，适配
Overleaf 默认 TeX Live 环境。

本地已用 XeLaTeX、Biber 和 `latexmk` 完整编译，产物为 A4、83 页。编译日志中没有未解析引用、
缺失 citation 或 LaTeX error；PDF 已抽查封面、目录、Qwen 架构图、Paged KV、W8A16 代码和
benchmark 图表。
