# Auto-generated from notebook: Q3_california_housing.ipynb
# Includes markdown cells as comments and code cells in original order.

# %% [markdown] Cell 1
# # Question 3: Kernel Methods for Regression on California Housing Dataset
#
# This notebook implements and compares kernel-based regression methods (KRR, KLAD, SVR) on the California Housing dataset.
# We examine how loss functions, kernels, and hyperparameters affect predictive performance and robustness.

# %% [markdown] Cell 2
# ## Imports and Setup

# %% Cell 3
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error

np.random.seed(42)
plot_dir = Path("plot")
results_dir = Path("results")
plot_dir.mkdir(exist_ok=True)
results_dir.mkdir(exist_ok=True)

# %% [markdown] Cell 4
# ## 1. Data Loading and Preprocessing

# %% Cell 5
# Load the full dataset
print("Loading California Housing dataset...")
data = fetch_openml(name='california_housing', version=1, as_frame=True, parser='auto')
df = data.frame
target_name = data.target_names[0]

print(f"Full dataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nData types:")
print(df.dtypes)
print(f"\nMissing values:")
print(df.isnull().sum())

# %% Cell 6
# Sample 2000 data points for computational efficiency
sample_size = 2000
df_sampled = df.sample(n=sample_size, random_state=42)

X = df_sampled.drop(columns=[target_name])
y = df_sampled[target_name].astype(float)

print(f"Sampled dataset shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nTarget statistics:")
print(y.describe())

# %% Cell 7
# Feature-target correlation analysis (numeric features only)
corr_series = X.assign(_target=y).corr(numeric_only=True)['_target'].drop('_target').sort_values(key=np.abs, ascending=False)
corr_df = corr_series.rename('corr_with_target').reset_index().rename(columns={'index': 'feature'})

corr_df.to_csv(results_dir / 'q3_feature_target_correlation.csv', index=False)

print('Feature-target correlations (sorted by absolute magnitude):')
print(corr_df.to_string(index=False))

plt.figure(figsize=(9, 4.5))
plt.bar(corr_df['feature'], corr_df['corr_with_target'], color='steelblue', edgecolor='black')
plt.axhline(0.0, color='black', linewidth=1)
plt.xticks(rotation=45, ha='right')
plt.ylabel('Pearson correlation with target')
plt.title('Numeric feature correlations with median house value')
plt.tight_layout()
plt.savefig(plot_dir / 'q3_feature_target_correlation.png', dpi=150, bbox_inches='tight')
plt.close()

print('Saved: results/q3_feature_target_correlation.csv')
print('Saved: plot/q3_feature_target_correlation.png')

# %% Cell 8
# Identify numerical and categorical features
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

print(f"Numerical features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

# Check for missing values in each feature
print(f"\nMissing values in features:")
for col in X.columns:
    n_missing = X[col].isnull().sum()
    if n_missing > 0:
        print(f"  {col}: {n_missing} missing")

# %% Cell 9
# Build preprocessing pipeline
numeric_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', numeric_pipe, numeric_features),
    ('cat', categorical_pipe, categorical_features)
])

print("Preprocessor ready. Fit will be done on training split only to avoid leakage.")

# %% Cell 10
# Train-test split (80/20) on raw features
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set size: {X_train_raw.shape[0]}")
print(f"Test set size: {X_test_raw.shape[0]}")
print(f"Raw feature dimension: {X_train_raw.shape[1]}")
print(f"\nTraining target stats:")
print(f"  Mean: {y_train.mean():.4f}")
print(f"  Std:  {y_train.std():.4f}")
print(f"\nTest target stats:")
print(f"  Mean: {y_test.mean():.4f}")
print(f"  Std:  {y_test.std():.4f}")

# %% [markdown] Cell 11
# ## 2. Model Training and Grid Search

# %% Cell 12
# Define hyperparameter grids
# Lambda (regularization) is converted to C for SVR/KLAD: C = 1/(2*n*lambda)
n_train = X_train_raw.shape[0]
lambda_grid = [1e-5, 1e-4, 1e-3, 1e-2]
C_grid = [1.0 / (2.0 * n_train * lam) for lam in lambda_grid]

rbf_gamma_grid = [0.01, 0.05, 0.1, 0.2, 0.5]
poly_degree_grid = [2, 3, 4]

# Scale epsilon to the target magnitude to make SVR comparisons meaningful
y_std = float(y_train.std())
svr_epsilon_grid = [round(scale * y_std, 2) for scale in [0.05, 0.1, 0.2, 0.35]]

print(f"Lambda grid: {lambda_grid}")
print(f"C grid (for SVR/KLAD): {C_grid}")
print(f"RBF gamma grid: {rbf_gamma_grid}")
print(f"Polynomial degree grid: {poly_degree_grid}")
print(f"SVR epsilon grid (scaled by y std={y_std:.2f}): {svr_epsilon_grid}")

# %% Cell 13
# Train models with leakage-safe grid search (preprocessing is inside each CV fold)
results = []

methods = ['KRR', 'KLAD', 'SVR']
kernels = ['linear', 'rbf', 'poly']

print("Training models...")
for method in methods:
    for kernel in kernels:
        print(f"\n{'='*50}")
        print(f"Method: {method}, Kernel: {kernel}")
        print(f"{'='*50}")

        # Define parameter grid for this combination
        if kernel == 'linear':
            if method == 'KRR':
                estimator = KernelRidge(kernel='linear')
                param_grid = {'model__alpha': lambda_grid}
            else:
                if method == 'KLAD':
                    estimator = SVR(kernel='linear', epsilon=0.0)
                    param_grid = {'model__C': C_grid}
                else:
                    estimator = SVR(kernel='linear')
                    param_grid = {'model__C': C_grid, 'model__epsilon': svr_epsilon_grid}

        elif kernel == 'rbf':
            if method == 'KRR':
                estimator = KernelRidge(kernel='rbf')
                param_grid = {'model__alpha': lambda_grid, 'model__gamma': rbf_gamma_grid}
            else:
                if method == 'KLAD':
                    estimator = SVR(kernel='rbf', epsilon=0.0)
                    param_grid = {'model__C': C_grid, 'model__gamma': rbf_gamma_grid}
                else:
                    estimator = SVR(kernel='rbf')
                    param_grid = {'model__C': C_grid, 'model__gamma': rbf_gamma_grid, 'model__epsilon': svr_epsilon_grid}

        else:  # polynomial
            if method == 'KRR':
                estimator = KernelRidge(kernel='poly')
                param_grid = {'model__alpha': lambda_grid, 'model__degree': poly_degree_grid, 'model__gamma': rbf_gamma_grid}
            else:
                if method == 'KLAD':
                    estimator = SVR(kernel='poly', epsilon=0.0)
                    param_grid = {'model__C': C_grid, 'model__degree': poly_degree_grid, 'model__gamma': rbf_gamma_grid}
                else:
                    estimator = SVR(kernel='poly')
                    param_grid = {'model__C': C_grid, 'model__degree': poly_degree_grid, 'model__gamma': rbf_gamma_grid, 'model__epsilon': svr_epsilon_grid}

        model_pipeline = Pipeline([
            ('prep', preprocessor),
            ('model', estimator),
        ])

        gs = GridSearchCV(model_pipeline, param_grid, cv=5, n_jobs=-1, verbose=1, scoring='neg_mean_squared_error')

        start_time = time.time()
        gs.fit(X_train_raw, y_train)
        train_time = time.time() - start_time

        best_model = gs.best_estimator_
        best_regressor = best_model.named_steps['model']

        y_train_pred = best_model.predict(X_train_raw)
        y_test_pred = best_model.predict(X_test_raw)

        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)

        if hasattr(best_regressor, 'n_support_'):
            n_sv = int(np.sum(best_regressor.n_support_))
        else:
            n_sv = None

        residuals = y_test - y_test_pred
        residual_std = np.std(residuals)

        best_params_clean = {k.replace('model__', ''): v for k, v in gs.best_params_.items()}

        result = {
            'Method': method,
            'Kernel': kernel,
            'Train MSE': train_mse,
            'Test MSE': test_mse,
            'Train MAE': train_mae,
            'Test MAE': test_mae,
            'Train Time (s)': train_time,
            'N Support Vectors': n_sv,
            'Residual Std': residual_std,
            'Best Params': best_params_clean,
            'Model': best_model,
            'y_test_pred': y_test_pred,
            'residuals': residuals
        }
        results.append(result)

        print(f"Best params: {best_params_clean}")
        print(f"Train MSE: {train_mse:.6f}, Test MSE: {test_mse:.6f}")
        print(f"Train MAE: {train_mae:.6f}, Test MAE: {test_mae:.6f}")
        print(f"Train time: {train_time:.2f}s")

# %% Cell 14
# Create display dataframe
results_df = pd.DataFrame([
    {
        'Method': r['Method'],
        'Kernel': r['Kernel'],
        'Train MSE': f"{r['Train MSE']:.6f}",
        'Test MSE': f"{r['Test MSE']:.6f}",
        'Train MAE': f"{r['Train MAE']:.6f}",
        'Test MAE': f"{r['Test MAE']:.6f}",
        'Train Time (s)': f"{r['Train Time (s)']:.2f}",
        'N Support Vectors': r['N Support Vectors'] if r['N Support Vectors'] is not None else 'N/A',
        'Residual Std': f"{r['Residual Std']:.6f}"
    }
    for r in results
])

print("\nResults Summary:")
print(results_df.to_string(index=False))

# Save report-facing table in both folders
results_df.to_csv(plot_dir / 'q3_results.csv', index=False)
results_df.to_csv(results_dir / 'q3_results.csv', index=False)

# Save machine-readable metrics with full precision
metrics_df = pd.DataFrame([
    {
        'method': r['Method'],
        'kernel': r['Kernel'],
        'best_params': json.dumps(r['Best Params']),
        'train_time_sec': r['Train Time (s)'],
        'train_mse': r['Train MSE'],
        'test_mse': r['Test MSE'],
        'train_mae': r['Train MAE'],
        'test_mae': r['Test MAE'],
        'n_support_vectors': r['N Support Vectors'],
        'residual_std': r['Residual Std']
    }
    for r in results
])
metrics_df.to_csv(results_dir / 'metrics.csv', index=False)

best_params_payload = {f"{r['Method']}_{r['Kernel']}": r['Best Params'] for r in results}
with open(results_dir / 'best_params_notebook.json', 'w', encoding='utf-8') as f:
    json.dump(best_params_payload, f, indent=2)
with open(results_dir / 'best_params.json', 'w', encoding='utf-8') as f:
    json.dump(best_params_payload, f, indent=2)

print("\nSaved:")
print("  - plot/q3_results.csv")
print("  - results/q3_results.csv")
print("  - results/metrics.csv")
print("  - results/best_params_notebook.json")
print("  - results/best_params.json")

# %% [markdown] Cell 15
# ## 3. Visualizations

# %% Cell 16
# Visualization 1: Predicted vs Actual (Best models for each method)
import matplotlib.pyplot as plt

if 'results' not in globals() or len(results) == 0:
    raise RuntimeError("Run the model training cells before generating visualizations.")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

methods_list = ['KRR', 'KLAD', 'SVR']
for idx, method in enumerate(methods_list):
    # Find best model for this method (by test MSE)
    method_results = [r for r in results if r['Method'] == method]
    best_result = min(method_results, key=lambda x: x['Test MSE'])
    
    y_pred = best_result['y_test_pred']
    
    axes[idx].scatter(y_test, y_pred, alpha=0.5, s=20)
    
    # Add diagonal line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    axes[idx].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
    
    axes[idx].set_xlabel('Actual Value', fontsize=11)
    axes[idx].set_ylabel('Predicted Value', fontsize=11)
    axes[idx].set_title(f'{method} ({best_result["Kernel"]} kernel)\nTest MSE: {best_result["Test MSE"]:.6f}', fontsize=11)
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(plot_dir / 'q3_predictions_actual.png', dpi=150, bbox_inches='tight')
print("Saved: plot/q3_predictions_actual.png")
plt.close()

# %% Cell 17
# Visualization 2: Residual histograms
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for idx, method in enumerate(methods_list):
    # Find best model for this method (by test MSE)
    method_results = [r for r in results if r['Method'] == method]
    best_result = min(method_results, key=lambda x: x['Test MSE'])
    
    residuals = best_result['residuals']
    
    axes[idx].hist(residuals, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
    axes[idx].axvline(x=0, color='r', linestyle='--', lw=2, label='Zero residual')
    axes[idx].set_xlabel('Residuals', fontsize=11)
    axes[idx].set_ylabel('Frequency', fontsize=11)
    axes[idx].set_title(f'{method} ({best_result["Kernel"]} kernel)\nStd: {np.std(residuals):.6f}', fontsize=11)
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(plot_dir / 'q3_residuals_histogram.png', dpi=150, bbox_inches='tight')
print("Saved: plot/q3_residuals_histogram.png")
plt.close()

# %% Cell 18
# Visualization 3: MSE/MAE comparison across all 9 combinations
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

test_mses = [float(r['Test MSE']) for r in results]
test_maes = [float(r['Test MAE']) for r in results]
labels = [f"{r['Method']}\n{r['Kernel'].upper()}" for r in results]

x_pos = np.arange(len(results))
colors = ['#1f77b4' if results[i]['Method'] == 'KRR' else '#ff7f0e' if results[i]['Method'] == 'KLAD' else '#2ca02c' for i in range(len(results))]

# MSE comparison
axes[0].bar(x_pos, test_mses, color=colors, alpha=0.7, edgecolor='black')
axes[0].set_ylabel('Test MSE', fontsize=12, fontweight='bold')
axes[0].set_title('Test MSE Comparison (Lower is Better)', fontsize=12, fontweight='bold')
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(labels, rotation=45, ha='right')
axes[0].grid(True, alpha=0.3, axis='y')
min_idx = np.argmin(test_mses)
axes[0].bar(min_idx, test_mses[min_idx], color=colors[min_idx], alpha=1.0, edgecolor='red', linewidth=2)

# MAE comparison
axes[1].bar(x_pos, test_maes, color=colors, alpha=0.7, edgecolor='black')
axes[1].set_ylabel('Test MAE', fontsize=12, fontweight='bold')
axes[1].set_title('Test MAE Comparison (Lower is Better)', fontsize=12, fontweight='bold')
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(labels, rotation=45, ha='right')
axes[1].grid(True, alpha=0.3, axis='y')
min_idx_mae = np.argmin(test_maes)
axes[1].bar(min_idx_mae, test_maes[min_idx_mae], color=colors[min_idx_mae], alpha=1.0, edgecolor='red', linewidth=2)

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#1f77b4', alpha=0.7, label='KRR'),
                   Patch(facecolor='#ff7f0e', alpha=0.7, label='KLAD'),
                   Patch(facecolor='#2ca02c', alpha=0.7, label='SVR')]
fig.legend(handles=legend_elements, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=11)

plt.tight_layout()
plt.subplots_adjust(top=0.88)
plt.savefig(plot_dir / 'q3_performance_comparison.png', dpi=150, bbox_inches='tight')
print("Saved: plot/q3_performance_comparison.png")
plt.close()

# %% Cell 19
# Visualization 4: Training time comparison
fig, ax = plt.subplots(figsize=(10, 6))

train_times = [r['Train Time (s)'] for r in results]
labels = [f"{r['Method']} ({r['Kernel'].upper()})" for r in results]
colors = ['#1f77b4' if results[i]['Method'] == 'KRR' else '#ff7f0e' if results[i]['Method'] == 'KLAD' else '#2ca02c' for i in range(len(results))]

x_pos = np.arange(len(results))
bars = ax.bar(x_pos, train_times, color=colors, alpha=0.7, edgecolor='black')

# Add value labels on bars
for i, (bar, time) in enumerate(zip(bars, train_times)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{time:.2f}s',
            ha='center', va='bottom', fontsize=9)

ax.set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
ax.set_title('Training Time Comparison (Grid Search + 5-fold CV)', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(labels, rotation=45, ha='right')
ax.grid(True, alpha=0.3, axis='y')

# Add legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#1f77b4', alpha=0.7, label='KRR'),
                   Patch(facecolor='#ff7f0e', alpha=0.7, label='KLAD'),
                   Patch(facecolor='#2ca02c', alpha=0.7, label='SVR')]
ax.legend(handles=legend_elements, fontsize=11)

plt.tight_layout()
plt.savefig(plot_dir / 'q3_training_time.png', dpi=150, bbox_inches='tight')
print("Saved: plot/q3_training_time.png")
plt.close()

# %% Cell 20
# Additional analysis: SVR epsilon sweep on the fixed split
best_svr_result = min([r for r in results if r['Method'] == 'SVR'], key=lambda x: x['Test MSE'])
best_svr_pipeline = best_svr_result['Model']
best_svr_model = best_svr_pipeline.named_steps['model']

epsilon_scales = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5]
epsilon_values = [round(scale * y_std, 2) for scale in epsilon_scales]

sweep_rows = []
for eps in epsilon_values:
    svr_model = SVR(
        kernel=best_svr_model.kernel,
        C=best_svr_model.C,
        gamma=best_svr_model.gamma,
        degree=best_svr_model.degree,
        epsilon=eps
    )
    svr_pipeline = Pipeline([
        ('prep', preprocessor),
        ('model', svr_model),
    ])
    svr_pipeline.fit(X_train_raw, y_train)
    y_train_pred = svr_pipeline.predict(X_train_raw)
    y_test_pred = svr_pipeline.predict(X_test_raw)
    n_sv = int(np.sum(svr_pipeline.named_steps['model'].n_support_))

    sweep_rows.append({
        'epsilon': eps,
        'test_mse': mean_squared_error(y_test, y_test_pred),
        'train_mse': mean_squared_error(y_train, y_train_pred),
        'n_support_vectors': n_sv
    })

sweep_df = pd.DataFrame(sweep_rows)
sweep_df.to_csv(results_dir / 'svr_epsilon_sweep.csv', index=False)

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(sweep_df['epsilon'], sweep_df['test_mse'], marker='o', color='tab:blue', label='Test MSE')
ax1.set_xlabel('epsilon')
ax1.set_ylabel('Test MSE', color='tab:blue')
ax1.tick_params(axis='y', labelcolor='tab:blue')
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(sweep_df['epsilon'], sweep_df['n_support_vectors'], marker='s', color='tab:orange', label='Support vectors')
ax2.set_ylabel('N Support Vectors', color='tab:orange')
ax2.tick_params(axis='y', labelcolor='tab:orange')

fig.tight_layout()
plt.savefig(plot_dir / 'q3_svr_epsilon_sweep.png', dpi=150, bbox_inches='tight')
plt.savefig(results_dir / 'svr_epsilon_sweep.png', dpi=150, bbox_inches='tight')
plt.close()

print('Saved: results/svr_epsilon_sweep.csv')
print('Saved: plot/q3_svr_epsilon_sweep.png')
print('Saved: results/svr_epsilon_sweep.png')
print(sweep_df.to_string(index=False))

# %% [markdown] Cell 21
# ## 4. Summary Statistics and Analysis

# %% Cell 22
# Detailed analysis
print("\n" + "="*80)
print("DETAILED RESULTS ANALYSIS")
print("="*80)

# Best overall models
best_by_mse = min(results, key=lambda x: x['Test MSE'])
best_by_mae = min(results, key=lambda x: x['Test MAE'])
fastest = min(results, key=lambda x: x['Train Time (s)'])

print(f"\n1. BEST MODELS:")
print(f"   By Test MSE:  {best_by_mse['Method']} + {best_by_mse['Kernel'].upper()} kernel")
print(f"      Test MSE = {best_by_mse['Test MSE']:.6f}")
print(f"\n   By Test MAE:  {best_by_mae['Method']} + {best_by_mae['Kernel'].upper()} kernel")
print(f"      Test MAE = {best_by_mae['Test MAE']:.6f}")
print(f"\n   Fastest:      {fastest['Method']} + {fastest['Kernel'].upper()} kernel")
print(f"      Time = {fastest['Train Time (s)']:.2f}s")

# Method comparison
print(f"\n2. METHOD COMPARISON (Averaged across kernels):")
for method in methods_list:
    method_results = [r for r in results if r['Method'] == method]
    avg_test_mse = np.mean([r['Test MSE'] for r in method_results])
    avg_test_mae = np.mean([r['Test MAE'] for r in method_results])
    avg_train_time = np.mean([r['Train Time (s)'] for r in method_results])
    
    print(f"\n   {method}:")
    print(f"      Avg Test MSE: {avg_test_mse:.6f}")
    print(f"      Avg Test MAE: {avg_test_mae:.6f}")
    print(f"      Avg Train Time: {avg_train_time:.2f}s")

# Kernel comparison
print(f"\n3. KERNEL COMPARISON (Averaged across methods):")
for kernel in kernels:
    kernel_results = [r for r in results if r['Kernel'] == kernel]
    avg_test_mse = np.mean([r['Test MSE'] for r in kernel_results])
    avg_test_mae = np.mean([r['Test MAE'] for r in kernel_results])
    avg_train_time = np.mean([r['Train Time (s)'] for r in kernel_results])
    
    print(f"\n   {kernel.upper()}:")
    print(f"      Avg Test MSE: {avg_test_mse:.6f}")
    print(f"      Avg Test MAE: {avg_test_mae:.6f}")
    print(f"      Avg Train Time: {avg_train_time:.2f}s")

# Robustness to outliers (analysis via MAE/MSE ratio)
print(f"\n4. ROBUSTNESS ANALYSIS (MAE/MSE ratio indicates sensitivity to outliers):")
print(f"   Higher MAE/MSE ratio suggests greater robustness to outliers.")
for method in methods_list:
    method_results = [r for r in results if r['Method'] == method]
    ratios = [r['Test MAE'] / r['Test MSE'] for r in method_results]
    avg_ratio = np.mean(ratios)
    print(f"\n   {method}: Average MAE/MSE ratio = {avg_ratio:.4f}")
    for r in method_results:
        ratio = r['Test MAE'] / r['Test MSE']
        print(f"      {r['Kernel'].upper():6s} kernel: {ratio:.4f}")

# %% Cell 23
# Additional statistics for discussion
print("\n" + "="*80)
print("ADDITIONAL STATISTICS")
print("="*80)

# Residual distribution
print("\n5. RESIDUAL DISTRIBUTION (Test Set):")
for method in methods_list:
    method_results = [r for r in results if r['Method'] == method]
    best_result = min(method_results, key=lambda x: x['Test MSE'])
    residuals = best_result['residuals']
    
    print(f"\n   {method} ({best_result['Kernel'].upper()} kernel):")
    print(f"      Mean residual: {np.mean(residuals):.6f}")
    print(f"      Std residual:  {np.std(residuals):.6f}")
    print(f"      Min residual:  {np.min(residuals):.6f}")
    print(f"      Max residual:  {np.max(residuals):.6f}")
    print(f"      Median:        {np.median(residuals):.6f}")

print(f"\n6. HYPERPARAMETER SENSITIVITY:")
print(f"\n   Best hyperparameters chosen by grid search (5-fold CV):")
for i, result in enumerate(results, 1):
    print(f"\n   {i}. {result['Method']} ({result['Kernel'].upper()} kernel):")
    for key, value in result['Best Params'].items():
        if isinstance(value, float):
            print(f"      {key}: {value:.6f}")
        else:
            print(f"      {key}: {value}")

