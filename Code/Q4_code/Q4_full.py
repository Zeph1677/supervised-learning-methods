"""Comprehensive Q4 runner (keeps original files untouched).

Features:
- Loads OpenML `creditcard` dataset if available, otherwise falls back to local ARFF/CSV
- Preprocessing: StandardScaler, train/test split with stratify
- Handles class imbalance via sample weights and class_weight where supported
- Trains LR, kNN, RF, GBC (no in-place changes to original script)
- Computes train+test metrics: accuracy, precision, recall, f1, roc_auc, pr_auc, log_loss
- Saves ROC & PR curves, confusion matrices, metrics CSV, scaler pickle

Run: python Q4_full.py
"""
from pathlib import Path
import time
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.io import arff

from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, log_loss, confusion_matrix, average_precision_score,
                             precision_recall_curve, roc_curve)
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / 'q4_outputs'
OUT_DIR.mkdir(exist_ok=True)

# reproducibility
SEED = 42
np.random.seed(SEED)


def decode_class_series(s):
    # ARFF sometimes stores class as bytes
    if s.dtype == object:
        return s.apply(lambda v: int(v.decode('utf-8')) if isinstance(v, bytes) else int(v))
    return s.astype(int)


def compute_metrics(model, X, y, prefix='test'):
    y_pred = model.predict(X)
    y_proba = None
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X)[:, 1]
    elif hasattr(model, 'decision_function'):
        # fallback
        scores = model.decision_function(X)
        y_proba = (scores - scores.min()) / (scores.max() - scores.min())

    metrics = {}
    metrics[f'{prefix}_accuracy'] = accuracy_score(y, y_pred)
    metrics[f'{prefix}_precision'] = precision_score(y, y_pred, zero_division=0)
    metrics[f'{prefix}_recall'] = recall_score(y, y_pred, zero_division=0)
    metrics[f'{prefix}_f1'] = f1_score(y, y_pred, zero_division=0)
    if y_proba is not None:
        metrics[f'{prefix}_roc_auc'] = roc_auc_score(y, y_proba)
        metrics[f'{prefix}_log_loss'] = log_loss(y, y_proba)
        metrics[f'{prefix}_pr_auc'] = average_precision_score(y, y_proba)
    else:
        metrics[f'{prefix}_roc_auc'] = np.nan
        metrics[f'{prefix}_log_loss'] = np.nan
        metrics[f'{prefix}_pr_auc'] = np.nan

    cm = confusion_matrix(y, y_pred)
    return metrics, cm, y_proba


def plot_roc_pr(all_curves, out_prefix):
    # all_curves: dict name -> dict with 'fpr','tpr','roc_auc' and 'prec','rec','pr_auc'
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, d in all_curves.items():
        if 'fpr' in d:
            ax.plot(d['fpr'], d['tpr'], label=f"{name} (AUC={d['roc_auc']:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f'{out_prefix}_roc.png', dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, d in all_curves.items():
        if 'prec' in d:
            ax.plot(d['rec'], d['prec'], label=f"{name} (AP={d['pr_auc']:.4f})", linewidth=2)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curves')
    ax.legend(loc='lower left')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f'{out_prefix}_pr.png', dpi=300)
    plt.close(fig)


def main():
    # try to load OpenML; fallback to local
    try:
        print('Loading dataset from OpenML...')
        df = fetch_openml(name='creditcard', version=1, as_frame=True, parser='auto').frame
        print('Loaded dataset from OpenML.')
    except Exception:
        # fallback to local arff/csv
        print('OpenML fetch failed; attempting local files...')
        csv_path = BASE_DIR / 'Q4_data.csv'
        arff_path = BASE_DIR / 'Q4_data.arff'
        if csv_path.exists():
            df = pd.read_csv(csv_path)
        elif arff_path.exists():
            from io import StringIO
            with open(arff_path, 'rb') as f:
                raw = f.read()
            dataset, _ = arff.loadarff(StringIO(raw.decode('utf-8')))
            df = pd.DataFrame(dataset)
        else:
            raise FileNotFoundError('No dataset available (OpenML failed and no local file).')

    # Ensure 'Class' or 'class' column exists (openml uses 'Class')
    if 'Class' in df.columns:
        target_col = 'Class'
    elif 'class' in df.columns:
        target_col = 'class'
    else:
        target_col = df.columns[-1]

    # decode bytes to int if needed
    if df[target_col].dtype == object:
        df[target_col] = df[target_col].apply(lambda v: int(v.decode('utf-8')) if isinstance(v, bytes) else int(v))
    else:
        df[target_col] = df[target_col].astype(int)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    print('Class distribution:', y.value_counts().to_dict())

    # preprocess
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=SEED, stratify=y)

    # sample weights
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight('balanced', y_train)

    models = {
        'LR': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED, solver='saga'),
        'kNN': KNeighborsClassifier(n_neighbors=5),
        'RF': RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=SEED),
        'GBC': GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=SEED)
    }

    results = []
    curves = {}

    for name, model in models.items():
        print(f'Training {name} ...')
        t0 = time.perf_counter()
        # fit with sample weights where supported
        try:
            if name in ('LR', 'RF', 'GBC'):
                model.fit(X_train, y_train, sample_weight=sample_weights)
            else:
                model.fit(X_train, y_train)
        except TypeError:
            # fallback if estimator doesn't accept sample_weight
            model.fit(X_train, y_train)
        t1 = time.perf_counter()
        train_time = t1 - t0

        train_metrics, train_cm, train_proba = compute_metrics(model, X_train, y_train, prefix='train')
        test_metrics, test_cm, test_proba = compute_metrics(model, X_test, y_test, prefix='test')

        row = {'model': name, 'train_time_s': train_time}
        row.update(train_metrics)
        row.update(test_metrics)
        results.append(row)

        # ROC & PR curves for plotting
        d = {}
        if test_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, test_proba)
            prec, rec, _ = precision_recall_curve(y_test, test_proba)
            d.update({'fpr': fpr, 'tpr': tpr, 'roc_auc': roc_auc_score(y_test, test_proba),
                      'prec': prec, 'rec': rec, 'pr_auc': average_precision_score(y_test, test_proba)})
        curves[name] = d

        # save confusion matrices
        cm_df_train = pd.DataFrame(train_cm)
        cm_df_test = pd.DataFrame(test_cm)
        cm_df_train.to_csv(OUT_DIR / f'{name}_confusion_train.csv')
        cm_df_test.to_csv(OUT_DIR / f'{name}_confusion_test.csv')

    results_df = pd.DataFrame(results).set_index('model')
    results_df.to_csv(OUT_DIR / 'q4_metrics.csv')
    print('Saved metrics to', OUT_DIR / 'q4_metrics.csv')

    plot_roc_pr(curves, out_prefix='q4')

    # save scaler
    with open(OUT_DIR / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    print('Outputs saved to', OUT_DIR)


if __name__ == '__main__':
    main()
