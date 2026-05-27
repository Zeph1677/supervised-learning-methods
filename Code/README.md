# STAT3006 Assignment 03

This repository contains the report source and reproducible code for Assignment 03.
The implementation uses a notebook-first reproducible workflow for Questions 1 and 3.

## Workspace Layout

- [Q1_self.ipynb](Q1_self.ipynb): main notebook for the SVR/KRR/KLAD robustness experiment in Question 1.
- [Q3_california_housing.ipynb](Q3_california_housing.ipynb): notebook for the California housing dataset analysis in Question 3.
- [plot/](plot): figure outputs used by the report.
- [results/](results): tabular metrics, best parameters, and epsilon sweep outputs.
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
   - `q1_epsilon_selected_fits.png`
4. Confirm diagnostics are created in [results/](results):
   - `q1_metrics_diagnostics.csv`
5. Confirm the notebook prints clean/corrupted metrics and displays `q1_summary_df`, `epsilon_summary`, and `selected_curve_summary` tables.

Notebook structure follows the assignment-friendly flow:
Motivation -> Method -> Experiments -> Results -> Conclusions.

## Run the Notebook (Question 3)

1. Open [Q3_california_housing.ipynb](Q3_california_housing.ipynb) in VS Code.
2. Run all cells from top to bottom.
3. Confirm outputs are created in both [plot/](plot) and [results/](results):
   - `plot/q3_results.csv`
   - `plot/q3_predictions_actual.png`
   - `plot/q3_residuals_histogram.png`
   - `plot/q3_performance_comparison.png`
   - `plot/q3_training_time.png`
   - `plot/q3_svr_epsilon_sweep.png`
   - `plot/q3_feature_target_correlation.png`
   - `results/q3_results.csv`
   - `results/metrics.csv`
   - `results/best_params.json`
   - `results/best_params_notebook.json`
   - `results/svr_epsilon_sweep.csv`
   - `results/q3_feature_target_correlation.csv`
4. Review model performance metrics (MSE, MAE), support vectors, and selected hyperparameters.

## Build the Report PDF

From the [SubmitFile](../SubmitFile) folder, compile:

```powershell
pdflatex 49109706_Assignment3.tex
```

Running twice ensures figure/reference cross-links are resolved.
