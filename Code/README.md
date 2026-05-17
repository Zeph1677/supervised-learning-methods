# STAT3006 Assignment 03

This repository contains the report source and reproducible code for Assignment 03.
The implementation focus is the empirical regression component (Question 1 notebook), with figures exported for direct inclusion in the report.

## Workspace Layout

- [Q1_self.ipynb](Q1_self.ipynb): main notebook for the SVR/KRR/KLAD robustness experiment in Question 1.
- [Q3_california_housing.ipynb](Q3_california_housing.ipynb): notebook for the California housing dataset analysis in Question 3.
- [plot/](plot): output folder for generated figures.
- [../SubmitFile/49109706_Assignment3.tex](../SubmitFile/49109706_Assignment3.tex): report source file.

## Reproducibility Setup

Use the project virtual environment before running the notebook.

PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& .\.venv\Scripts\Activate.ps1
```

If packages are missing, install at least:

```powershell
pip install numpy pandas matplotlib scikit-learn
```

## Run the Experiment (Question 1)

1. Open [Q1_self.ipynb](Q1_self.ipynb) in VS Code.
2. Run all cells from top to bottom.
3. Confirm figures are created in [plot/](plot):
   - `q1_model_fits.png`
   - `q1_epsilon_sensitivity.png`
4. Confirm the notebook prints clean/corrupted metrics and displays the `epsilon_summary` table.

Notebook structure follows the assignment-friendly flow:
Motivation -> Method -> Experiments -> Results -> Conclusions.

## Run the Experiment (Question 3)

1. Open [Q3_california_housing.ipynb](Q3_california_housing.ipynb) in VS Code.
2. Run all cells from top to bottom.
3. Confirm figures are created in [plot/](plot):
   - `q3_results.csv`
   - Related comparison visualizations
4. Review model performance metrics (MSE, MAE) for KRR, KLAD, and SVR models.

## Build the Report PDF

From the [SubmitFile](../SubmitFile) folder, compile:

```powershell
pdflatex 49109706_Assignment3.tex
```

Running twice ensures figure/reference cross-links are resolved.
