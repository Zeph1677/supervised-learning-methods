# Auto-generated from notebook: Q1_self.ipynb
# Includes markdown cells as comments and code cells in original order.

# %% [markdown] Cell 1
# # SVR vs KRR vs LAD ??? Robustness Experiment

# %% Cell 2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error

plot_dir = Path("plot")
plot_dir.mkdir(exist_ok=True)

np.random.seed(0)

# %% [markdown] Cell 3
# ## Generate dataset
# 
# We use a one-dimensional sinusoidal signal with Gaussian noise so that the effect of outliers is easy to see.

# %% Cell 4

n = 100
X = np.linspace(-3, 3, n).reshape(-1,1)
y_true = np.sin(X).ravel()

y = y_true + 0.2 * np.random.randn(n)

# %% [markdown] Cell 5
# ## Add outliers
# 
# A small set of points is corrupted by large positive or negative shifts to test robustness.

# %% Cell 6

y_out = y.copy()
idx = np.random.choice(n, size=10, replace=False)
y_out[idx] += np.random.choice([2, -2], size=10)

# %% [markdown] Cell 7
# ## Test set
# 
# The fitted curves are evaluated on a fine grid to compare smoothness and sensitivity to corruption.

# %% Cell 8

X_test = np.linspace(-3, 3, 200).reshape(-1,1)
y_test = np.sin(X_test).ravel()

# %% [markdown] Cell 9
# ## Fit models (clean data)

# %% Cell 10
lambda_reg = 5e-4
gamma = 0.1
C_value = 1.0 / (2.0 * n * lambda_reg)

def fit_models(X_train, y_train, epsilon_svr=0.1):
    models = {
        "KRR": KernelRidge(kernel="rbf", alpha=lambda_reg, gamma=gamma),
        "KLAD": SVR(kernel="rbf", C=C_value, epsilon=0.0, gamma=gamma),
        "SVR": SVR(kernel="rbf", C=C_value, epsilon=epsilon_svr, gamma=gamma),
    }

    fitted = {}
    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        metrics[name] = {
            "train_mse": mean_squared_error(y_train, train_pred),
            "test_mse": mean_squared_error(y_test, test_pred),
            "n_support_vectors": int(np.sum(model.n_support_)) if hasattr(model, "n_support_") else None,
        }
    return fitted, metrics

# %% [markdown] Cell 11
# ## Fit models (corrupted data)

# %% Cell 12
models_corrupted, corrupted_metrics = fit_models(X, y_out)
corrupted_metrics

# %% [markdown] Cell 13
# ## Plot results
# 
# The fitted figures are displayed in the notebook and also saved to the `plot/` folder as PNG files.

# %% Cell 14
def plot_fits(ax, X_train, y_train, model, title):
    ax.scatter(X_train.ravel(), y_train, s=18, alpha=0.55, label="training data")
    ax.plot(X_test.ravel(), y_test, color="black", linewidth=2, label="true function")
    ax.plot(X_test.ravel(), model.predict(X_test), linewidth=2, label="fitted curve")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=8)

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)

for col, name in enumerate(["KRR", "KLAD", "SVR"]):
    plot_fits(axes[0, col], X, y, models_clean[name], f"Clean data - {name}")
    plot_fits(axes[1, col], X, y_out, models_corrupted[name], f"Corrupted data - {name}")

plt.tight_layout()
fig.savefig(plot_dir / "q1_model_fits.png", dpi=300, bbox_inches="tight")
plt.show()

print("Clean data metrics:")
for name, vals in clean_metrics.items():
    print(name, vals)

print("\nCorrupted data metrics:")
for name, vals in corrupted_metrics.items():
    print(name, vals)

# %% [markdown] Cell 15
# ## Effect of epsilon in SVR on MSE and the number of support vectors
# 
# This section studies how the epsilon-insensitive tube changes the test error and the number of support vectors on corrupted data. The resulting figure is also saved to the `plot/` folder.

# %% Cell 16
epsilon_values = np.linspace(0.0, 0.6, 13)
epsilon_mse = []
epsilon_support_vectors = []

for eps in epsilon_values:
    model = SVR(kernel="rbf", C=C_value, epsilon=float(eps), gamma=gamma)
    model.fit(X, y_out)
    epsilon_mse.append(mean_squared_error(y_test, model.predict(X_test)))
    epsilon_support_vectors.append(int(np.sum(model.n_support_)))

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(epsilon_values, epsilon_mse, marker="o", color="tab:blue")
ax1.set_xlabel("epsilon")
ax1.set_ylabel("Test MSE", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")

ax2 = ax1.twinx()
ax2.plot(epsilon_values, epsilon_support_vectors, marker="s", color="tab:orange")
ax2.set_ylabel("Number of support vectors", color="tab:orange")
ax2.tick_params(axis="y", labelcolor="tab:orange")

plt.title("SVR on corrupted data: epsilon sensitivity")
plt.tight_layout()
fig.savefig(plot_dir / "q1_epsilon_sensitivity.png", dpi=300, bbox_inches="tight")
plt.show()

epsilon_summary = pd.DataFrame({
    "epsilon": epsilon_values,
    "test_mse": epsilon_mse,
    "n_support_vectors": epsilon_support_vectors,
})
epsilon_summary

# %% [markdown] Cell 17
# ## Conclusions
# 
# Summary of findings:
# - On clean data, KRR, KLAD and SVR all recover the sinusoidal signal closely.
# - On corrupted data, KRR is noticeably affected by outliers while KLAD and SVR are more robust.
# - **SVR epsilon sweep**: test MSE is minimised at ??=0 (KLAD limit, all 100 training points active as support vectors) and increases monotonically as ?? grows. The acceleration is sharp after ?????0.3. On this corrupted dataset, the bounded absolute-value loss at ??=0 is already the most robust choice; enlarging the tube does not further suppress outliers but instead causes underfitting by discarding clean signal.
# - The number of support vectors decreases monotonically with ??, from ~100 (dense) to ~15 (sparse). The two curves cross near ?????0.3, beyond which sparsity gains come at significant accuracy cost.
# - Key insight: SVR's ??-insensitive tube is most beneficial when the dominant noise pattern has small amplitude (so the tube can selectively ignore it). Here, the outliers have large magnitude (??2) ??? the absolute-value loss at ?????0 already handles them via bounded influence, and widening the tube only hurts.
# 
# For reproducibility, see the saved figures in `plot/` and the `epsilon_summary` DataFrame which lists test MSE and support vector counts for each epsilon.

