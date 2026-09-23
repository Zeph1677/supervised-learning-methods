# STAT3006 Assignment 1

This repository contains the code and report files for UQ STAT3006 (Statistical Learning) Assignment 1.

## Project Scope

- Question 1: High-dimensional distance theory derivation (written in the report)
- Question 2: k-NN test error vs 5-fold CV experiment
- Question 4: Decision tree cost-complexity pruning path analysis

## Directory Structure

```text
STAT3006-A1-knn-cross-validation-and-decision-trees/
├─ assign01.txt                      # Assignment description (text)
├─ assign01.pdf                      # Assignment description (PDF)
├─ Code/
│  ├─ question2.py                   # Q2: compute Test/CV errors and save data
│  ├─ plot_question2.py              # Q2: plot error curves
│  └─ question4.py                   # Q4: tree pruning experiment and plots
├─ SubmitFile/
│  ├─ 49109706_Assignment1.tex       # Report LaTeX source
│  ├─ 49109706_Assignment1.pdf       # Final report PDF
│  ├─ figures/                       # Figures and data used in report
│  └─ code_simplify/                 # Simplified scripts
└─ README.md
```

## Requirements

Python 3.9+ is recommended.

Main dependencies:

- numpy
- matplotlib
- scikit-learn

Install with:

```bash
pip install numpy matplotlib scikit-learn
```

## How to Run (Reproducibility)

Run the following commands from the repository root.

1. Run Question 2 numerical experiment (generate error data)

```bash
python Code/question2.py
```

2. Plot Question 2 figure

```bash
python Code/plot_question2.py
```

3. Run Question 4 decision tree pruning experiment and plotting

```bash
python Code/question4.py
```

## Main Output Files

The code generates or uses the following files:

- Question 2
	- `question2_data.npz` (k values, test error, CV error)
	- `question2_plot.png` (Test/CV error curves)
- Question 4
	- `question4_data.npz` (alpha, train/test errors, leaf counts)
	- `question4_error_vs_alpha.png`
	- `question4_leaves_vs_alpha.png`

The figures currently used in the report are under `SubmitFile/figures/`.

## Report Compilation

Main report file:

- `SubmitFile/49109706_Assignment1.tex`

In the `SubmitFile/` directory, you can run:

```bash
pdflatex 49109706_Assignment1.tex
```

If latexmk is available locally, you can also run:

```bash
latexmk -pdf 49109706_Assignment1.tex
```

## Notes

- The repository includes intermediate compilation files (such as `.aux`, `.log`, `.fls`) for submission workflow records.
- `.gitignore` already excludes common intermediate files and some generated outputs.
