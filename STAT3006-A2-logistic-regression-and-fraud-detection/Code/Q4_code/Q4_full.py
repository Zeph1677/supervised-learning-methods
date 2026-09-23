"""Comprehensive Q4 runner with optional GPU acceleration.

Features:
- Loads OpenML `creditcard` dataset if available, otherwise falls back to local ARFF/CSV
- Fits the scaler on the training split only
- Uses GPU backends when available:
  - cuML for StandardScaler, LogisticRegression, KNN, and RandomForest
  - XGBoost for gradient boosting with GPU support
- Falls back to scikit-learn automatically if GPU libraries are unavailable or fail at runtime
- Computes train/test metrics: accuracy, precision, recall, f1, roc_auc, pr_auc, log_loss
- Saves ROC & PR curves, confusion matrices, metrics CSV, and scaler pickle

Run:
  python Q4_full.py --device auto
  python Q4_full.py --device gpu
  python Q4_full.py --device cpu
"""
from __future__ import annotations

import argparse
import importlib
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import arff

from sklearn.datasets import fetch_openml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

try:
    cp = importlib.import_module('cupy')
except Exception:
    cp = None

try:
    cu_ensemble = importlib.import_module('cuml.ensemble')
    cu_linear = importlib.import_module('cuml.linear_model')
    cu_neighbors = importlib.import_module('cuml.neighbors')
    cu_preprocessing = importlib.import_module('cuml.preprocessing')
    CuRandomForestClassifier = cu_ensemble.RandomForestClassifier
    CuLogisticRegression = cu_linear.LogisticRegression
    CuKNeighborsClassifier = cu_neighbors.KNeighborsClassifier
    CuStandardScaler = cu_preprocessing.StandardScaler
except Exception:
    CuRandomForestClassifier = None
    CuLogisticRegression = None
    CuKNeighborsClassifier = None
    CuStandardScaler = None

try:
    xgb = importlib.import_module('xgboost')
except Exception:
    xgb = None


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / 'q4_outputs'
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEED = 42
np.random.seed(SEED)


def parse_args():
    parser = argparse.ArgumentParser(description='Q4 runner with optional GPU acceleration')
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', 'gpu'),
        default='auto',
        help='Choose auto, force CPU, or force GPU backends.',
    )
    return parser.parse_args()


def to_numpy(array):
    if cp is not None and isinstance(array, cp.ndarray):
        return cp.asnumpy(array)
    return np.asarray(array)


def to_device(array):
    if cp is not None:
        return cp.asarray(array)
    return np.asarray(array)


def decode_class_series(series):
    if series.dtype == object:
        return series.apply(lambda value: int(value.decode('utf-8')) if isinstance(value, bytes) else int(value))
    return series.astype(int)


def load_dataset():
    try:
        print('Loading dataset from OpenML...')
        dataset = fetch_openml(name='creditcard', version=1, as_frame=True, parser='auto').frame
        print('Loaded dataset from OpenML.')
        return dataset
    except Exception:
        print('OpenML fetch failed; attempting local files...')
        csv_path = BASE_DIR / 'Q4_data.csv'
        arff_path = BASE_DIR / 'Q4_data.arff'
        if csv_path.exists():
            return pd.read_csv(csv_path)
        if arff_path.exists():
            from io import StringIO

            with open(arff_path, 'rb') as file_handle:
                raw = file_handle.read()
            dataset, _ = arff.loadarff(StringIO(raw.decode('utf-8')))
            return pd.DataFrame(dataset)
        raise FileNotFoundError('No dataset available (OpenML failed and no local file).')


def make_cpu_model(name):
    if name == 'LR':
        return LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED, solver='saga', n_jobs=-1)
    if name == 'kNN':
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    if name == 'RF':
        return RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=SEED, n_jobs=-1)
    if name == 'GBC':
        return GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=SEED)
    raise ValueError(f'Unknown model name: {name}')


def make_gpu_model(name, scale_pos_weight):
    if name == 'LR' and CuLogisticRegression is not None:
        return CuLogisticRegression(max_iter=2000)
    if name == 'kNN' and CuKNeighborsClassifier is not None:
        return CuKNeighborsClassifier(n_neighbors=5)
    if name == 'RF' and CuRandomForestClassifier is not None:
        return CuRandomForestClassifier(n_estimators=200, random_state=SEED)
    if name == 'GBC' and xgb is not None:
        major_minor = tuple(int(part) for part in xgb.__version__.split('.')[:2])
        params = {
            'n_estimators': 200,
            'learning_rate': 0.1,
            'max_depth': 6,
            'random_state': SEED,
            'n_jobs': -1,
            'scale_pos_weight': scale_pos_weight,
            'eval_metric': 'logloss',
        }
        if major_minor >= (2, 0):
            params.update({'tree_method': 'hist', 'device': 'cuda'})
        else:
            params.update({'tree_method': 'gpu_hist', 'predictor': 'gpu_predictor'})
        return xgb.XGBClassifier(**params)
    raise ValueError(f'GPU backend unavailable for model: {name}')


def compute_metrics(model, X, y, prefix='test'):
    y_true = to_numpy(y)
    y_pred = to_numpy(model.predict(X))
    y_proba = None

    if hasattr(model, 'predict_proba'):
        raw_proba = model.predict_proba(X)
        raw_proba = to_numpy(raw_proba)
        y_proba = raw_proba[:, 1] if raw_proba.ndim == 2 else raw_proba
    elif hasattr(model, 'decision_function'):
        scores = to_numpy(model.decision_function(X)).astype(float)
        score_min = float(np.min(scores))
        score_max = float(np.max(scores))
        denom = score_max - score_min
        y_proba = np.zeros_like(scores, dtype=float) if denom == 0 else (scores - score_min) / denom

    metrics = {
        f'{prefix}_accuracy': accuracy_score(y_true, y_pred),
        f'{prefix}_precision': precision_score(y_true, y_pred, zero_division=0),
        f'{prefix}_recall': recall_score(y_true, y_pred, zero_division=0),
        f'{prefix}_f1': f1_score(y_true, y_pred, zero_division=0),
    }

    if y_proba is not None:
        metrics[f'{prefix}_roc_auc'] = roc_auc_score(y_true, y_proba)
        metrics[f'{prefix}_log_loss'] = log_loss(y_true, y_proba)
        metrics[f'{prefix}_pr_auc'] = average_precision_score(y_true, y_proba)
    else:
        metrics[f'{prefix}_roc_auc'] = np.nan
        metrics[f'{prefix}_log_loss'] = np.nan
        metrics[f'{prefix}_pr_auc'] = np.nan

    cm = confusion_matrix(y_true, y_pred)
    return metrics, cm, y_proba


def plot_roc_pr(all_curves, out_prefix):
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, curve in all_curves.items():
        if 'fpr' in curve:
            ax.plot(curve['fpr'], curve['tpr'], label=f"{name} (AUC={curve['roc_auc']:.4f})", linewidth=2)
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
    for name, curve in all_curves.items():
        if 'prec' in curve:
            ax.plot(curve['rec'], curve['prec'], label=f"{name} (AP={curve['pr_auc']:.4f})", linewidth=2)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curves')
    ax.legend(loc='lower left')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f'{out_prefix}_pr.png', dpi=300)
    plt.close(fig)


def main():
    args = parse_args()

    gpu_requested = args.device != 'cpu'
    gpu_backends_available = {
        'cupy': cp is not None,
        'cuml_scaler': cp is not None and CuStandardScaler is not None,
        'cuml_lr': cp is not None and CuLogisticRegression is not None,
        'cuml_knn': cp is not None and CuKNeighborsClassifier is not None,
        'cuml_rf': cp is not None and CuRandomForestClassifier is not None,
        'xgboost': xgb is not None,
    }

    if args.device == 'gpu' and not any(gpu_backends_available.values()):
        print('GPU requested, but no GPU libraries were detected. Falling back to CPU.')
        gpu_requested = False

    use_gpu = gpu_requested and any(gpu_backends_available.values())
    print('GPU backend status:', gpu_backends_available)
    print('GPU mode enabled:' if use_gpu else 'CPU mode enabled:')

    df = load_dataset()

    if 'Class' in df.columns:
        target_col = 'Class'
    elif 'class' in df.columns:
        target_col = 'class'
    else:
        target_col = df.columns[-1]

    y = decode_class_series(df[target_col]).astype(int)
    X = df.drop(columns=[target_col]).apply(pd.to_numeric, errors='coerce')

    if X.isnull().any().any():
        raise ValueError('Feature matrix contains non-numeric values after conversion.')

    print('Class distribution:', y.value_counts().to_dict())

    X_train_df, X_test_df, y_train_series, y_test_series = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )

    X_train_np = X_train_df.to_numpy(dtype=np.float32, copy=False)
    X_test_np = X_test_df.to_numpy(dtype=np.float32, copy=False)
    y_train_np = y_train_series.to_numpy(dtype=np.int32, copy=False)
    y_test_np = y_test_series.to_numpy(dtype=np.int32, copy=False)
    sample_weights_np = compute_sample_weight('balanced', y_train_np).astype(np.float32)
    positive_count = max(int((y_train_np == 1).sum()), 1)
    negative_count = int((y_train_np == 0).sum())
    scale_pos_weight = negative_count / positive_count

    if use_gpu and CuStandardScaler is not None and cp is not None:
        print('Using cuML StandardScaler (GPU)...')
        scaler = CuStandardScaler()
        X_train_scaled = scaler.fit_transform(to_device(X_train_np))
        X_test_scaled = scaler.transform(to_device(X_test_np))
        X_train_gpu = X_train_scaled
        X_test_gpu = X_test_scaled
    else:
        print('Using sklearn StandardScaler (CPU)...')
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_np)
        X_test_scaled = scaler.transform(X_test_np)
        X_train_gpu = None
        X_test_gpu = None

    X_train_cpu = to_numpy(X_train_scaled)
    X_test_cpu = to_numpy(X_test_scaled)
    y_train_gpu = to_device(y_train_np) if use_gpu and cp is not None else None
    sample_weights_gpu = to_device(sample_weights_np) if use_gpu and cp is not None else None

    model_specs = []
    for name in ('LR', 'kNN', 'RF', 'GBC'):
        backend = 'cpu'
        model = make_cpu_model(name)

        if use_gpu:
            try:
                model = make_gpu_model(name, scale_pos_weight)
                backend = 'gpu_cuml' if name in ('LR', 'kNN', 'RF') else 'gpu_xgb'
            except Exception:
                model = make_cpu_model(name)
                backend = 'cpu'

        model_specs.append((name, model, backend))

    results = []
    curves = {}

    for name, model, backend in model_specs:
        print(f'Training {name} ...')
        t0 = time.perf_counter()

        if backend == 'gpu_cuml':
            X_fit = X_train_gpu
            y_fit = y_train_gpu
            X_eval_train = X_train_gpu
            X_eval_test = X_test_gpu
            sample_weight_fit = sample_weights_gpu
        elif backend == 'gpu_xgb':
            X_fit = X_train_cpu
            y_fit = y_train_np
            X_eval_train = X_train_cpu
            X_eval_test = X_test_cpu
            sample_weight_fit = sample_weights_np
        else:
            X_fit = X_train_cpu
            y_fit = y_train_np
            X_eval_train = X_train_cpu
            X_eval_test = X_test_cpu
            sample_weight_fit = sample_weights_np

        try:
            fit_kwargs = {}
            if name in ('LR', 'RF', 'GBC'):
                fit_kwargs['sample_weight'] = sample_weight_fit

            try:
                model.fit(X_fit, y_fit, **fit_kwargs)
            except TypeError:
                model.fit(X_fit, y_fit)
        except Exception as exc:
            if backend != 'cpu':
                print(f'GPU training failed for {name}: {exc}. Falling back to CPU.')
                model = make_cpu_model(name)
                backend = 'cpu'
                X_fit = X_train_cpu
                y_fit = y_train_np
                X_eval_train = X_train_cpu
                X_eval_test = X_test_cpu
                sample_weight_fit = sample_weights_np
                try:
                    fit_kwargs = {}
                    if name in ('LR', 'RF', 'GBC'):
                        fit_kwargs['sample_weight'] = sample_weight_fit
                    model.fit(X_fit, y_fit, **fit_kwargs)
                except TypeError:
                    model.fit(X_fit, y_fit)
            else:
                raise

        train_time = time.perf_counter() - t0

        train_metrics, train_cm, _ = compute_metrics(model, X_eval_train, y_train_np, prefix='train')
        test_metrics, test_cm, test_proba = compute_metrics(model, X_eval_test, y_test_np, prefix='test')

        results.append(
            {
                'model': name,
                'backend': backend,
                'train_time_s': train_time,
                **train_metrics,
                **test_metrics,
            }
        )

        curve = {}
        if test_proba is not None:
            fpr, tpr, _ = roc_curve(y_test_np, test_proba)
            prec, rec, _ = precision_recall_curve(y_test_np, test_proba)
            curve.update(
                {
                    'fpr': fpr,
                    'tpr': tpr,
                    'roc_auc': roc_auc_score(y_test_np, test_proba),
                    'prec': prec,
                    'rec': rec,
                    'pr_auc': average_precision_score(y_test_np, test_proba),
                }
            )
        curves[name] = curve

        pd.DataFrame(train_cm).to_csv(OUT_DIR / f'{name}_confusion_train.csv')
        pd.DataFrame(test_cm).to_csv(OUT_DIR / f'{name}_confusion_test.csv')

    results_df = pd.DataFrame(results).set_index('model')
    results_df.to_csv(OUT_DIR / 'q4_metrics.csv')
    print('Saved metrics to', OUT_DIR / 'q4_metrics.csv')

    plot_roc_pr(curves, out_prefix='q4')

    with open(OUT_DIR / 'scaler.pkl', 'wb') as file_handle:
        pickle.dump(scaler, file_handle)

    print('Outputs saved to', OUT_DIR)


if __name__ == '__main__':
    main()
