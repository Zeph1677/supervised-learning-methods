# Robust Regression and Housing Prediction

This project contains a robustness study for support-vector regression,
kernel-ridge regression, and KLAD, together with a California housing
prediction analysis.

## Project Contents

- `assign03 (questions).txt` and `assign03 (questions).pdf`: assignment
  specification.
- `Code/Q1_self.ipynb`: robustness experiment notebook.
- `Code/Q3_california_housing.ipynb`: California housing regression notebook.
- `Code/plot/`: figures used in the report.
- `Code/results/`: metrics, selected parameters, diagnostics, and sweep
  results.
- `SubmitFile/49109706_Assignment3.tex`: report source.

## Reproducibility

Open either notebook in Jupyter or VS Code and run all cells from top to
bottom. Install the required Python packages if they are not available:

```powershell
pip install numpy pandas matplotlib scikit-learn
```

The original notebook workflow and expected outputs are documented in
[the code README](Code/README.md).

## Report

Compile the report from `SubmitFile/`:

```powershell
pdflatex 49109706_Assignment3.tex
```
