# LaTeX Workshop invokes latexmk; force the engine required by ctexbook.
$pdf_mode = 5;
$xelatex = 'xelatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$biber = 'biber %O %B';
