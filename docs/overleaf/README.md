# Overleaf 编译说明

1. 将 `docs/overleaf/` 目录中的全部文件保持原目录结构上传到 Overleaf。
2. 在 Overleaf `Menu -> Compiler` 选择 `XeLaTeX`。
3. 主文档选择 `main.tex`。
4. 首次构建会运行 Biber 生成参考资料；若引用暂时显示问号，再编译一次。

本地环境当前没有安装 XeLaTeX，因此仓库未提交生成的 PDF。文档不依赖 shell escape、minted 或外部
图片，代码高亮使用 `listings`，图使用 TikZ，适合 Overleaf 默认 TeX Live 环境。

