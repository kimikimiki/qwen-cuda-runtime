# Overleaf 编译说明

## VS Code 本地编译

WSL 已安装 `latexmk`、XeLaTeX、Biber 和中文字体包。在 VS Code 中打开 `main.tex` 后，使用
LaTeX Workshop 的 **Build LaTeX project** 即可；同目录的 `.latexmkrc` 会强制选择 XeLaTeX。
也可以在终端运行：

```bash
cd docs/overleaf
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

生成文件为 `main.pdf`，已验证为 A4、23 页。PDF 和编译中间文件由 Git 忽略。

## Overleaf 云端编译

1. 将 `docs/overleaf/` 目录中的全部文件保持原目录结构上传到 Overleaf。
2. 在 Overleaf `Menu -> Compiler` 选择 `XeLaTeX`。
3. 主文档选择 `main.tex`。
4. 首次构建会运行 Biber 生成参考资料；若引用暂时显示问号，再编译一次。

文档不依赖 shell escape、minted 或外部图片，代码高亮使用 `listings`，图使用 TikZ，适合
Overleaf 默认 TeX Live 环境。
