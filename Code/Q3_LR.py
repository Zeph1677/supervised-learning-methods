# =========================================
# Logistic Double Descent — Student Template
# (Fill the TODO sections)
# =========================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss  # We'll reuse this for evaluation

np.random.seed(0)

# ======================
# Parameters
# ======================
n_train = 100
n_test  = 2000
p_values = np.arange(10, 400, 5)
n_trials = 10

# GD hyperparameters
max_iter_gd = 5000 # Maximum number of GD iterations
C = 1e6 # weak L2 regularization

# ======================
# Helper functions
# ======================
def sigmoid(t):
    """Numerically stable sigmoid."""
    t_clip = np.clip(t, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-t_clip))

def generate_labels(X, beta):
    """
    Generate labels from a logistic model:
      p_i = sigmoid(x_i^T beta)
      y_i ~ Bernoulli(p_i)
    Returns (y, probs)
    """
    probs = sigmoid(X @ beta)
    y = np.random.binomial(1, probs)
    return y, probs

# ======================
# TODO: Implement training using Gradient Descent
# ======================
def train_logistic_gd(X, y, C=1e6, max_iter=2000):
    """
    TODO: Implement full-batch gradient descent (no intercept).

    Objective (average logistic loss with L2):
        L(w) = - (1/n) * sum_i [ y_i * log p_i + (1 - y_i) * log(1 - p_i) ] + (1/(2C)) * ||w||^2
      where p_i = sigmoid(x_i^T w) and y_i is {0,1}.

    Gradient:
        ∇L(w) = (1/n) * X^T (p - y) + (1/C) * w

    Step size: 
        eta = 1 / ( ||X||_2^2 / (4n) + 1/C ) where ||X||_2 is the spectral norm of X. 
        You can do compute spectral norm of X using np.linalg.norm(X, 2)

    Stopping: 
        after max_iter iterations.

    Returns:
        w: learned parameter vector of shape (p,)
    """
    # ---------- START OF STUDENT CODE ----------
    #
    #
    # Replace the 'pass' with your implementation and return w.
    n, p = X.shape
    w = np.zeros(p)

    # eta = 1 / ( ||X||_2^2 / (4n) + 1/C )
    spectral_norm = np.linalg.norm(X, 2)
    eta = 1.0 / (spectral_norm**2 / (4.0 * n) + 1.0 / C)

    for _ in range(max_iter):
        p_hat = sigmoid(X @ w)
        grad = (X.T @ (p_hat - y)) / n + (1.0 / C) * w
        w -= eta * grad

    return w
    # ---------- END OF STUDENT CODE ----------

# ======================
# Fixed test design
# ======================
X_test_full = np.random.randn(n_test, max(p_values))


# ======================
# Main experiment
# ======================
avg_test_logloss = []
avg_train_logloss = []
avg_test_01 = []
avg_train_01 = []

for p in p_values:

    test_logloss_trials = []
    train_logloss_trials = []
    test_01_trials = []
    train_01_trials = []

    for _ in range(n_trials):

        # Training data
        X_train = np.random.randn(n_train, p)

        # True parameter
        beta_star = np.random.randn(p) / np.sqrt(p)

        # Train and Test Labels
        y_train, _ = generate_labels(X_train, beta_star)
        y_test, _  = generate_labels(X_test_full[:, :p], beta_star)

        # ======================
        # TODO: Train with Gradient Descent (no intercept)
        # ======================
        # Implement the call to your GD trainer and obtain w_hat of shape (p,)
        #
        # For now, this placeholder will raise if not replaced:
        w_hat = train_logistic_gd(X_train, y_train, C=C, max_iter=max_iter_gd)

        # ======================
        # TODO: Compute metrics (Test) for this trial
        # ======================
        #
        #
        #
        test_probs = sigmoid(X_test_full[:, :p] @ w_hat)
        test_preds = (test_probs >= 0.5).astype(int)
        test_logloss_trials.append(log_loss(y_test, np.clip(test_probs, 1e-12, 1.0 - 1e-12)))
        test_01_trials.append(np.mean(test_preds != y_test))

        # ======================
        # TODO: Compute metrics (Train)  for this trial
        # ======================
        #
        #
        #
        #
        train_probs = sigmoid(X_train @ w_hat)
        train_preds = (train_probs >= 0.5).astype(int)
        train_logloss_trials.append(log_loss(y_train, np.clip(train_probs, 1e-12, 1.0 - 1e-12)))
        train_01_trials.append(np.mean(train_preds != y_train))

    # ======================
    # TODO: Compute the averaged metrics over trials for this p
    # ======================
    # 
    #
    #
    avg_test_logloss.append(np.mean(test_logloss_trials))
    avg_train_logloss.append(np.mean(train_logloss_trials))
    avg_test_01.append(np.mean(test_01_trials))
    avg_train_01.append(np.mean(train_01_trials))

        
# ======================
# TODO: Plotting averaged metrics
# ======================
# Create two figures:
# 1) Log-loss vs p:
#    - Left y-axis: Test Log-loss (log scale)
#    - Right y-axis: Train Log-loss (log scale)
#    - Vertical dashed line at p = n_train
#    - Title: "Double Descent (Log-loss): Test vs Train (GD)"
#
# 2) 0-1 loss vs p:
#    - Left y-axis: Test 0-1 Loss
#    - Right y-axis: Train 0-1 Loss
#    - Vertical dashed line at p = n_train
#    - Title: "Double Descent (0-1 Loss): Test vs Train (GD)"
#

# Figure 1: Log-loss vs p (dual y-axis, both log scale)
fig1, ax1 = plt.subplots(figsize=(8, 5))
line1 = ax1.plot(p_values, avg_test_logloss, color='tab:blue', linewidth=2, label='Test Log-loss')
ax1.set_xlabel('Dimension p')
ax1.set_ylabel('Test Log-loss', color='tab:blue')
ax1.set_yscale('log')
ax1.tick_params(axis='y', labelcolor='tab:blue')
ax1.axvline(n_train, color='k', linestyle='--', linewidth=1)

ax1b = ax1.twinx()
line2 = ax1b.plot(p_values, avg_train_logloss, color='tab:red', linewidth=2, label='Train Log-loss')
ax1b.set_ylabel('Train Log-loss', color='tab:red')
ax1b.set_yscale('log')
ax1b.tick_params(axis='y', labelcolor='tab:red')

all_lines = line1 + line2
all_labels = [ln.get_label() for ln in all_lines]
ax1.legend(all_lines, all_labels, loc='upper right')
ax1.set_title('Double Descent (Log-loss): Test vs Train (GD)')
ax1.grid(True, alpha=0.3)
fig1.tight_layout()
fig1.savefig('Code/Q3_LR_log_loss.png', dpi=300)

# Figure 2: 0-1 loss vs p (dual y-axis)
fig2, ax2 = plt.subplots(figsize=(8, 5))
line3 = ax2.plot(p_values, avg_test_01, color='tab:blue', linewidth=2, label='Test 0-1 Loss')
ax2.set_xlabel('Dimension p')
ax2.set_ylabel('Test 0-1 Loss', color='tab:blue')
ax2.tick_params(axis='y', labelcolor='tab:blue')
ax2.axvline(n_train, color='k', linestyle='--', linewidth=1)

ax2b = ax2.twinx()
line4 = ax2b.plot(p_values, avg_train_01, color='tab:red', linewidth=2, label='Train 0-1 Loss')
ax2b.set_ylabel('Train 0-1 Loss', color='tab:red')
ax2b.tick_params(axis='y', labelcolor='tab:red')

all_lines = line3 + line4
all_labels = [ln.get_label() for ln in all_lines]
ax2.legend(all_lines, all_labels, loc='upper right')
ax2.set_title('Double Descent (0-1 Loss): Test vs Train (GD)')
ax2.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig('Code/Q3_LR_01_loss.png', dpi=300)

plt.show()
