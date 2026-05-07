# STAT3006 Assignment 03

This workspace contains the report draft and the reproducible code for the empirical regression part.

## Files

- `SubmitFile/49109706_Assignment3.tex` - LaTeX report draft with theory answers and code appendix
- `Code/assignment3_regression.py` - Python script for the California Housing regression experiment

## How to run

1. Activate the project virtual environment if needed.
2. Run the regression script:

```powershell
.venv\Scripts\python.exe Code\assignment3_regression.py
```

3. The script writes outputs into `Code/results/`, including:
- `metrics.csv`
- `best_params.json`
- `predicted_vs_true.png`
- `residual_histograms.png`
- `svr_epsilon_sweep.csv`
- `svr_epsilon_sweep.png`

## Notes

- The report draft is written in English and keeps major section headings unnumbered.
- The theoretical answers are written directly in the LaTeX file.
- The empirical section is structured to match the assignment requirements and is driven by the Python script.
