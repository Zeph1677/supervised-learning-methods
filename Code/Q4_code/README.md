# Q4_full.py

This folder contains `Q4_full.py`, an expanded runner for Assignment 2 Question 4 that
keeps your original `Q4.py` untouched.

Usage
```
python Q4_full.py
```

Outputs will be written to `Code/Q4_code/q4_outputs/`:
- `q4_metrics.csv` — train and test metrics per model
- `<model>_confusion_train.csv` / `_test.csv` — confusion matrices
- `q4_roc.png`, `q4_pr.png` — saved plots
- `scaler.pkl` — fitted StandardScaler

Notes
- Script first attempts to fetch the `creditcard` dataset from OpenML; if that fails it falls back to `Q4_data.csv` or `Q4_data.arff` in the same folder.
- Random seed is fixed (42) for reproducibility. For full reproducibility, please record package versions from `requirements.txt`.