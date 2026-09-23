# STAT3006 Cheatsheet Project

This repository contains resources and notes for the STAT3006 course, including lecture notes, worksheets, assignments, and LaTeX cheat sheets.

## Project Structure

- `Assignment/` - assignment answers and source text files.
- `Code/` - Python scripts and data processing utilities.
- `Lecture/` - lecture notes and related files.
- `Recourse/` - LaTeX cheat sheet sources and supporting resources.
- `Worksheet/` - worksheet solutions, PDFs, and source files.

## LaTeX Compilation

Some files in `Recourse/` use the `fontspec` package and therefore require `XeLaTeX` or `LuaLaTeX`.

### Recommended workflow in VS Code

- Install the LaTeX Workshop extension.
- Open the `.tex` file.
- Use `LaTeX Workshop: Build with recipe` and select `xelatex` or `lualatex`.

### Per-file engine selection

To force a specific engine for a given file, add this line at the top of the `.tex` file:

```tex
% !TEX program = xelatex
```

This will tell VS Code to build the file with `XeLaTeX` instead of the default engine.

### Terminal compilation

From the file folder, you can compile using:

```powershell
xelatex "STAT3006_cheatsheet_v12_EN (1).tex"
```

or

```powershell
latexmk -xelatex "STAT3006_cheatsheet_v12_EN (1).tex"
```

### When not to use `pdfLaTeX`

Do not use `pdfLaTeX` if the document contains:

- `\usepackage{fontspec}`
- `\newfontfamily` definitions
- `xeCJK` or other XeLaTeX/LuaLaTeX-only font settings

If the file does not use these packages, `pdfLaTeX` may still work.

## Notes

- Keep `pdflatex` as the default engine for older or traditional TeX files.
- Use `xelatex` or `lualatex` only for files that require modern font handling.
- The current project includes both Chinese and English content, so `XeLaTeX` is usually the best choice for the cheat sheet sources.
