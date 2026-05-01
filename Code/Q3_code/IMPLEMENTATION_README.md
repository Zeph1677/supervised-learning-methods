# Q3 Logistic Regression Double Descent - Implementation Guide

## Overview

This implementation investigates the **double descent phenomenon** in logistic regression using gradient descent optimization. The notebook demonstrates how test error exhibits a non-monotonic behavior with respect to model dimension, showing initial overfitting followed by improved generalization in the overparameterised regime.

**Assignment Question:** Q3(b) - Implementation: Double Descent in Logistic Regression

---

## File

- **`Q3_LR_self.ipynb`** - Main Jupyter notebook with complete implementation

---

## Problem Setup

### Logistic Regression Model

$$
p(y = 1 | x; \theta) = \sigma(x^T\theta), \quad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

### Regularised Loss Function

$$
L(\theta) = \frac{1}{n}\sum_{i=1}^n \log(1 + e^{-y_i x_i^T\theta}) + \frac{1}{2C}\|\theta\|_2^2
$$

Where:

- $y_i \in \{0, 1\}$ (binary labels)
- $C = 10^6$ (weak regularisation)
- First term: logistic loss (differentiable 0-1 loss)
- Second term: L2 regularisation penalty

---

## Implementation Details

### Gradient Descent Algorithm

**Update Rule:**

$$
\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)
$$

**Gradient:**

$$
\nabla L(\theta) = \frac{1}{n}X^T(\sigma(X\theta) - y) + \frac{1}{C}\theta
$$

Where $\sigma(X\theta)$ is applied element-wise.

**Initialization:**

- $\theta_0 = 0$ (all-zero vector)

**Step Size:**

$$
\eta = \frac{1}{\frac{\|X\|_2^2}{4n} + \frac{1}{C}}
$$

Where $\|X\|_2$ is the spectral norm of design matrix.

**Stopping Criterion:**

- Fixed at 5,000 iterations

### Hyperparameters

```python
n_train = 100          # Training samples
n_test = 2000          # Test samples
p_values = [10, 15, 20, ..., 395]  # Feature dimensions to test
n_trials = 10          # Number of repeated experiments per p

# GD parameters
max_iter_gd = 5000     # Maximum iterations
C = 1e6                # Regularisation strength (weak)
```

---

## What to Implement

The notebook contains TODO sections. You need to implement:

### 1. **Gradient Descent Training** (`train_logistic_gd` function)

- Initialize parameter vector $\theta$ to zeros
- Compute step size $\eta$ using the given formula
- For each iteration:
  - Compute predictions: $\hat{p} = \sigma(X\theta)$
  - Compute gradient: $\nabla L = \frac{1}{n}X^T(\hat{p} - y) + \frac{1}{C}\theta$
  - Update: $\theta := \theta - \eta \nabla L$
- Return learned parameters $\theta$

### 2. **Metric Computation** (for each trial)

**Test Set:**

- Log-loss: `log_loss(y_test, np.clip(test_probs, 1e-12, 1-1e-12))`
- 0-1 Error: `mean(test_preds != y_test)` where `test_preds = (test_probs >= 0.5)`

**Training Set:**

- Log-loss: `log_loss(y_train, np.clip(train_probs, 1e-12, 1-1e-12))`
- 0-1 Error: `mean(train_preds != y_train)`

### 3. **Averaging Results**

For each dimension $p$, average metrics across all $n_{trials}$ trials

### 4. **Plotting**

Generate two figures:

- **Figure 1 (Log-loss):** Dual y-axis, both log scale

  - Left (blue): Test log-loss
  - Right (red): Train log-loss
  - Vertical dashed line at $p = n_{train}$
- **Figure 2 (0-1 Loss):** Dual y-axis, both linear scale

  - Left (blue): Test 0-1 loss
  - Right (red): Train 0-1 loss
  - Vertical dashed line at $p = n_{train}$

---

## Expected Results

### Key Phenomena to Observe

1. **Interpolation Threshold**

   - Training error reaches zero around $p \approx 100$
   - This is where model begins to fit training data perfectly
2. **Peak Test Error**

   - Maximum test error occurs shortly after interpolation
   - Typically at $p \approx 100-200$
   - Marks the worst generalization point
3. **Second Descent**

   - For $p > 200$, test error **decreases** despite perfect training fit
   - This is the benign overfitting phenomenon
   - Contradicts classical bias-variance tradeoff
4. **Metric Comparison**

   - **Log-loss:** Shows more pronounced double descent (log scale amplifies)
   - **0-1 Loss:** Shows similar pattern but less dramatic
   - Log-loss is more sensitive to confidence of predictions

### Sample Observations

```
Interpolation occurs at: p ≈ 100
Peak test error at: p ≈ 150  
Second descent visible: p > 200
```

---

## How to Run

### Prerequisites

```bash
pip install numpy matplotlib scikit-learn scipy
```

### Execution

```bash
jupyter notebook Q3_LR_self.ipynb
```

### Step-by-Step

1. Run cell 1: Import libraries and set parameters
2. Run cell 2: Implement `train_logistic_gd()` function
3. Run cell 3: Main experiment loop (trains models for each $p$)
4. Run cell 4-5: Plotting and visualization
5. Review results and interpret findings

---

## Key Implementation Notes

### Numerical Stability

**Sigmoid function** can overflow for large inputs:

```python
def sigmoid(t):
    t_clip = np.clip(t, -30.0, 30.0)  # Prevent overflow
    return 1.0 / (1.0 + np.exp(-t_clip))
```

**Log-loss** requires clipping probabilities:

```python
test_probs_clipped = np.clip(test_probs, 1e-12, 1.0 - 1e-12)
log_loss(y_test, test_probs_clipped)
```

### Fixed Test Set

All trials share the same test set to reduce variance:

```python
X_test_full = np.random.randn(n_test, max(p_values))
# For each p, use X_test_full[:, :p]
```

This isolates the effect of dimension $p$ and improves reproducibility.

### Step Size Selection

The step size $\eta$ depends on $\|X\|_2$ (spectral norm):

```python
spectral_norm = np.linalg.norm(X, 2)  # Largest singular value
eta = 1.0 / (spectral_norm**2 / (4.0 * n) + 1.0 / C)
```

This ensures stable convergence across different dimensions.

---

## Analysis Questions

After running the implementation, address these questions:

1. **Interpolation Threshold**

   - At what dimension $p$ does training error reach ~0?
   - Does this match expectation? Why?
2. **Peak Test Error**

   - Identify the dimension where test error is maximized
   - How far is this from the interpolation threshold?
3. **Second Descent**

   - Is there clear evidence of test error decreasing beyond the peak?
   - At what dimension does this become pronounced?
4. **Metric Comparison**

   - How does log-loss behavior differ from 0-1 loss?
   - Why is one metric clearer than the other?
5. **Generalization Mystery**

   - Explain why perfect training fit can still achieve good test performance
   - How does this relate to implicit regularisation?

---

## Theoretical Connections

### Double Descent Phenomenon

- **Classical view:** Test error monotonically increases after interpolation (U-shaped curve)
- **Modern view:** Test error can decrease again in overparameterised regime
- **Implication:** Perfect fit ≠ poor generalization in certain settings

### Implicit Bias of Gradient Descent

- GD with $\theta_0 = 0$ has inductive bias toward small-norm solutions
- Converges to maximum-margin solution in separable case
- Small-norm solutions have better generalization properties
- Provides implicit regularisation without explicit penalty term

### Why Logistic Regression Shows This

- Binary classification with cross-entropy loss
- GD preferentially selects max-margin solution
- In overparameterised regime, margin increases with dimension
- Robustness to noise improves despite increased capacity

---

## Files Generated

When you run the complete notebook, it produces:

- `Q3_LR_log_loss.png` - Log-loss vs dimension plot
- `Q3_LR_01_loss.png` - 0-1 loss vs dimension plot

Both visualisations show the double descent phenomenon.

---

## Troubleshooting

### Issue: NaN Values in Loss

**Cause:** Numerical instability in sigmoid or log computations
**Solution:**

- Clip sigmoid inputs to [-30, 30]
- Clip probabilities to [1e-12, 1-1e-12] before log_loss

### Issue: Gradient Explosion

**Cause:** Step size too large or numerical issues
**Solution:**

- Check spectral norm calculation: `np.linalg.norm(X, 2)`
- Ensure step size formula is correct
- Reduce step size if needed (should be < 1)

### Issue: Training Doesn't Converge to Zero Error

**Cause:** Step size too small or max_iter too small
**Solution:**

- Increase max_iter to 5000+
- Check step size calculation
- Verify dimensions match: X is (n, p), theta is (p,)

### Issue: Plots Look Flat

**Cause:** Too few trials or unusual random seed
**Solution:**

- Increase n_trials (currently 10)
- Change random seed: `np.random.seed(new_value)`
- Check data generation is working correctly

---

## Assignment Requirements Checklist

- ✅ Implement gradient descent
- ✅ Initialize at $\theta_0 = 0$
- ✅ Use 5000 iterations
- ✅ Set $C = 10^6$
- ✅ Calculate step size: $\eta = \frac{4nC}{C\|X\|_2^2 + 4n}$
- ✅ Evaluate training/test log-loss and 0-1 error
- ✅ Plot against dimension $p$
- ✅ Identify interpolation threshold
- ✅ Locate peak test error
- ✅ Determine if second descent occurs
- ✅ Compare log-loss vs 0-1 loss behavior

---

## References

- Assignment specification: `../assign02.txt` (Q3)
- Theory background: `Q3_theory.md`
- Related concepts: Maximum margin, implicit bias, benign overfitting

---

## Tips for Success

1. **Test incrementally:** Verify each function works before full experiment
2. **Use small dataset first:** Test with `p_values = np.array([10, 20, 30])` initially
3. **Monitor convergence:** Print loss at different iterations to ensure GD is working
4. **Compare plots:** Visually inspect if they match expected double descent pattern
5. **Read carefully:** Pay attention to the exact formulas given in assignment

---

**Last Updated:** April 30, 2026
**Student ID:** 49109706
**Due:** May 1, 2026 @ 5:00pm
