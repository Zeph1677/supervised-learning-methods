# Logistic Regression and Fraud Detection

This project combines two supervised-learning studies: a logistic-regression
double-descent experiment and a comparative fraud-detection analysis.

## Project Contents

- `assign02.txt` and `assign02.pdf`: assignment specification.
- `Code/Q3_code/Q3_LR_self.ipynb`: logistic-regression double-descent
  notebook.
- `Code/Q4_code/Q4.py`: fraud-detection model-comparison script.
- `Code/Q4_code/q4_outputs/`: saved metrics, confusion matrices, precision-
  recall output, and ROC output.
- `SubmitFile/49109706_Assignment2.tex`: report source.

## Reproducibility

Open `Code/Q3_code/Q3_LR_self.ipynb` in Jupyter or VS Code and run its cells
in order for the double-descent experiment.

For the fraud-detection analysis, run the following from `Code/Q4_code/`:

```powershell
python Q4.py
```

The implementation requirements are listed in
[`Code/Q4_code/requirements.txt`](Code/Q4_code/requirements.txt). Refer to
[the original code README](Code/README.md) for the retained submission-level
instructions.

## Report

Compile the report from `SubmitFile/`:

```powershell
pdflatex 49109706_Assignment2.tex
```
