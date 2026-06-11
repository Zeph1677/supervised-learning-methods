# STAT3006 Final Exam Revision — Worksheets 01–06 Complete Solutions

> **Exam Information (from final lecture)**
>
> - Total marks: **55**
> - **30 out of 55** marks are verbatim from Assignments and Worksheets
> - Scope: **Chapters 1–6 only** — WS07 & WS08 are **NOT examined**
> - **2-sided cheat sheet** (handwritten or typed) is allowed
> - No programming questions; no hurdle requirement

---

## Table of Contents

- [Worksheet 01 — Vector Norms · Law of Large Numbers · Vectorisation](#worksheet-01)
- [Worksheet 02 — Bias-Variance Decomposition · Decision Tree Entropy](#worksheet-02)
- [Worksheet 03 — Bayesian Linear Regression](#worksheet-03)
- [Worksheet 04 — NLL Loss · Bayes Optimal Predictor · Simplex Optimisation](#worksheet-04)
- [Worksheet 05 — Random Forests · Feature Subsampling](#worksheet-05)
- [Worksheet 06 — Real AdaBoost · Exponential Loss](#worksheet-06)
- [Cheat Sheet — Key Formulae Summary](#cheat-sheet)

---

## Worksheet 01

### Q1. Vector Norms

#### (a) Prove $\|x\|_2 \leq \|x\|_1$ for all $x \in \mathbb{R}^d$

**Proof:**

$$
\|x\|_1^2 = \left(\sum_{i=1}^{d} |x_i|\right)^2 = \sum_{i=1}^{d} |x_i|^2 + 2\sum_{i < j} |x_i||x_j|
$$

Since all cross terms $2|x_i||x_j| \geq 0$:

$$
\|x\|_1^2 \geq \sum_{i=1}^{d} |x_i|^2 = \|x\|_2^2
$$

Taking square roots (both sides non-negative): $\boxed{\|x\|_2 \leq \|x\|_1}$. $\square$

---

#### (b) Prove $\lim_{p \to \infty} \|x\|_p = \|x\|_\infty$

**Proof (Squeeze Theorem):** Let $M = \|x\|_\infty = \max_i |x_i|$.

**Lower bound:** Since $M^p \leq \sum_{i=1}^d |x_i|^p$, taking $(\cdot)^{1/p}$:

$$
M \leq \|x\|_p
$$

**Upper bound:** Since $|x_i| \leq M$ for all $i$:

$$
\|x\|_p = \left(\sum_{i=1}^d |x_i|^p\right)^{1/p} \leq \left(d \cdot M^p\right)^{1/p} = d^{1/p} \cdot M
$$

As $p \to \infty$, $d^{1/p} = e^{(\ln d)/p} \to 1$. By the Squeeze Theorem:

$$
\boxed{\lim_{p \to \infty} \|x\|_p = M = \|x\|_\infty} \quad \square
$$

---

### Q2. Law of Large Numbers

Setup: $x_1, x_2, \ldots$ IID with $\mathbb{E}[x_i] = \mu$, $\text{Var}(x_i) = \sigma^2 < \infty$, $\bar{x}_n = \frac{1}{n}\sum_{i=1}^n x_i$.

#### (a) Show $\mathbb{E}[\bar{x}_n] = \mu$ and $\text{Var}(\bar{x}_n) = \sigma^2/n$

**Expectation:**

$$
\mathbb{E}[\bar{x}_n] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[x_i] = \frac{1}{n} \cdot n\mu = \mu
$$

**Variance (using independence):**

$$
\text{Var}(\bar{x}_n) = \frac{1}{n^2}\sum_{i=1}^n \text{Var}(x_i) = \frac{1}{n^2} \cdot n\sigma^2 = \frac{\sigma^2}{n} \quad \square
$$

#### (b) Weak Law of Large Numbers via Chebyshev's Inequality

Chebyshev's inequality: $P(|y - \mathbb{E}[y]| > \varepsilon) \leq \dfrac{\text{Var}(y)}{\varepsilon^2}$

Substituting $y = \bar{x}_n$:

$$
0 \leq P(|\bar{x}_n - \mu| > \varepsilon) \leq \frac{\sigma^2}{n\varepsilon^2} \xrightarrow{n\to\infty} 0
$$

By the Squeeze Theorem: $\boxed{P(|\bar{x}_n - \mu| > \varepsilon) \to 0}$, i.e., $\bar{x}_n \xrightarrow{P} \mu$. $\square$

#### (c) Convergence in Probability vs Almost Sure Convergence

|                      | Convergence in Probability                                     | Almost Sure Convergence                       |
| -------------------- | -------------------------------------------------------------- | --------------------------------------------- |
| **Definition** | $\forall\varepsilon>0,\ P(|\bar{x}_n-\mu|>\varepsilon)\to 0$ | $P(\lim_{n\to\infty}\bar{x}_n=\mu)=1$       |
| **Focus**      | Probability of deviation at each fixed$n$                    | Behaviour of the entire sample path           |
| **Strength**   | Weaker                                                         | Stronger (implies convergence in probability) |

**Intuition:** Convergence in probability allows the sequence to occasionally stray from $\mu$ as long as such events become increasingly rare. Almost sure convergence requires the sequence to **permanently remain** near $\mu$ from some point onward.

---

### Q3. Vectorised Computation

#### (a) Vectorised Squared Distances

Using $\|x_i - q\|_2^2 = x_i^\top x_i - 2x_i^\top q + q^\top q$, for all $i$ simultaneously:

$$
\boxed{\mathbf{d}^2 = \text{diag}(XX^\top) - 2Xq + \|q\|_2^2 \cdot \mathbf{1}_n}
$$

where $\text{diag}(XX^\top)_i = \|x_i\|_2^2$.

**NumPy implementation:**

```python
row_norms_sq = np.sum(X**2, axis=1)   # shape (n,)
d_sq = row_norms_sq - 2*(X @ q) + q @ q
```

#### (b) Advantages of Vectorisation

| Aspect            | Naive loop                                 | Vectorised                             |
| ----------------- | ------------------------------------------ | -------------------------------------- |
| Python overhead   | Bytecode interpretation at every iteration | Single call to C/Fortran backend       |
| SIMD instructions | Cannot exploit                             | NumPy/BLAS automatically uses AVX/SSE  |
| Cache locality    | Row-by-row access, poor cache hit rate     | Contiguous memory, maximises cache use |
| Typical speedup   | —                                         | **~30–100×**                   |

---

## Worksheet 02

### Q1. Bias–Variance Decomposition

#### (a) Prove $\mathbb{E}[(h - h^*)^2] = \text{Var}(h) + (\mathbb{E}[h] - h^*)^2$

**Proof:** Let $b = \mathbb{E}[h] - h^*$. Add and subtract $\mathbb{E}[h]$ inside $(h - h^*)$:

$$
(h - h^*)^2 = \bigl((h - \mathbb{E}[h]) + b\bigr)^2
= (h - \mathbb{E}[h])^2 + 2(h - \mathbb{E}[h])b + b^2
$$

Taking expectations, the cross term vanishes since $\mathbb{E}[h - \mathbb{E}[h]] = 0$:

$$
\boxed{\mathbb{E}[(h - h^*)^2] = \underbrace{\text{Var}(h)}_{\text{Variance}} + \underbrace{(\mathbb{E}[h] - h^*)^2}_{\text{Bias}^2}} \quad \square
$$

#### (b) Conditional Bias–Variance Decomposition (Regression Trees)

Let $h = f^{(n)}(x_0)$, $R = R^{(n)}(x_0)$ (the random leaf containing $x_0$).

**Step 1** (Law of Total Expectation):

$$
\mathbb{E}[(h - h^*)^2] = \mathbb{E}\!\left[\mathbb{E}[(h - h^*)^2 \mid R]\right]
$$

**Step 2** (Apply (a) to the inner expectation, $h^*$ is constant given $R$):

$$
\mathbb{E}[(h - h^*)^2 \mid R] = \text{Var}(h \mid R) + \bigl(\mathbb{E}[h \mid R] - h^*\bigr)^2
$$

**Step 3** (Take outer expectation):

$$
\boxed{\mathbb{E}[(h - h^*)^2] = \mathbb{E}[\text{Var}(h\mid R)] + \mathbb{E}\!\left[(\mathbb{E}[h\mid R] - h^*)^2\right]} \quad \square
$$

| Term                                          | Interpretation                                                                                         |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| $\mathbb{E}[\text{Var}(h\mid R)]$           | Fluctuation of the estimator due to training data randomness, given the leaf (**Variance term**) |
| $\mathbb{E}[(\mathbb{E}[h\mid R] - h^*)^2]$ | Systematic error of the within-leaf mean relative to the true value (**Bias term**)              |

---

### Q2. Decision Trees: Entropy and Information Gain

#### (a) Entropy and Conditional Entropy

**Node entropy:**

$$
H(D) = -\sum_{c=1}^{C} p_c \log_2 p_c \qquad (\text{convention: } 0\log_2 0 = 0)
$$

- $H = 0$: perfectly pure node
- Higher $H$: more mixed (maximum = 1 bit for binary classification)

**Conditional entropy (weighted post-split entropy):**

$$
H(y \mid s) = \sum_{\text{child}} \frac{|R_\text{child}|}{|R_\text{parent}|} H(\text{child})
$$

#### (b) Information Gain and its Equivalence

$$
IG = H(\text{parent}) - H(y \mid s)
$$

Since $H(\text{parent})$ is a fixed constant for a given node:

$$
\max_s IG \iff \min_s H(y \mid s)
$$

Maximising information gain is equivalent to minimising the weighted post-split entropy.

#### (c) Numerical Example (**highly likely to appear verbatim**)

| Node    | Positive | Negative | Total |
| ------- | -------- | -------- | ----- |
| Parent  | 6        | 4        | 10    |
| $D_L$ | 4        | 1        | 5     |
| $D_R$ | 2        | 3        | 5     |

**Parent entropy:**

$$
p_+=0.6,\ p_-=0.4 \implies H(\text{parent}) = -(0.6\log_2 0.6 + 0.4\log_2 0.4) \approx \mathbf{0.9710\ bits}
$$

**Left child:**

$$
p_+=0.8,\ p_-=0.2 \implies H(D_L) = -(0.8\log_2 0.8 + 0.2\log_2 0.2) \approx \mathbf{0.7219\ bits}
$$

**Right child:**

$$
p_+=0.4,\ p_-=0.6 \implies H(D_R) = -(0.4\log_2 0.4 + 0.6\log_2 0.6) \approx \mathbf{0.9710\ bits}
$$

**Conditional entropy:**

$$
H(y\mid s) = \frac{5}{10}(0.7219) + \frac{5}{10}(0.9710) = 0.3610 + 0.4855 = \mathbf{0.8464\ bits}
$$

**Information Gain:**

$$
\boxed{IG = 0.9710 - 0.8464 = 0.1246\ \text{bits}}
$$

> $D_L$ (80% positive) is purer than the parent and contributes most of the gain; $D_R$ is as impure as the parent, contributing little.

---

### Appendix (WS02): Law of Total Expectation & Law of Total Variance

$$
\mathbb{E}[X] = \mathbb{E}[\mathbb{E}[X \mid Y]]
$$

$$
\text{Var}(X) = \mathbb{E}[\text{Var}(X \mid Y)] + \text{Var}(\mathbb{E}[X \mid Y])
$$

---

## Worksheet 03

### Q1. Bayesian Linear Regression (Unknown Variance)

Model: $y = X\theta + \varepsilon$, $\varepsilon \sim \mathcal{N}(0,\sigma^2 I_n)$

#### (a) Likelihood

$$
p(y \mid X,\theta,\sigma^2) = (2\pi\sigma^2)^{-n/2} \exp\!\left(-\frac{1}{2\sigma^2}(y-X\theta)^\top(y-X\theta)\right)
$$

#### (b) Conjugate Prior

$$
\theta \mid \sigma^2 \sim \mathcal{N}(\mu_0, \sigma^2\Sigma_0), \qquad \sigma^2 \sim \text{Inv-Gamma}(\alpha_0, \beta_0)
$$

#### (c) Posterior (Proportional Form)

$$
p(\theta,\sigma^2 \mid X,y) \propto (\sigma^2)^{-\left(\frac{n+p}{2}+\alpha_0+1\right)} \exp\!\left[-\frac{1}{2\sigma^2}\left(\|y-X\theta\|^2 + (\theta-\mu_0)^\top\Sigma_0^{-1}(\theta-\mu_0)\right) - \frac{\beta_0}{\sigma^2}\right]
$$

#### (d) Posterior Distribution and Updated Parameters (**put on cheat sheet**)

The posterior retains the Normal-Inverse-Gamma form:

$$
\theta \mid \sigma^2,X,y \sim \mathcal{N}(\mu_N, \sigma^2\Sigma_N), \qquad \sigma^2 \mid X,y \sim \text{Inv-Gamma}(\alpha_N, \beta_N)
$$

$$
\boxed{\Sigma_N = (X^\top X + \Sigma_0^{-1})^{-1}}
$$

$$
\boxed{\mu_N = \Sigma_N(X^\top y + \Sigma_0^{-1}\mu_0)}
$$

$$
\boxed{\alpha_N = \alpha_0 + \frac{n}{2}}
$$

$$
\boxed{\beta_N = \beta_0 + \frac{1}{2}\left(y^\top y + \mu_0^\top\Sigma_0^{-1}\mu_0 - \mu_N^\top\Sigma_N^{-1}\mu_N\right)}
$$

**Derivation key step:** Complete the square in $\theta$ inside the exponent. Rearranging the quadratic form in $\theta$:

$$
(y-X\theta)^\top(y-X\theta) + (\theta-\mu_0)^\top\Sigma_0^{-1}(\theta-\mu_0) = (\theta-\mu_N)^\top\Sigma_N^{-1}(\theta-\mu_N) + C
$$

where $C = y^\top y + \mu_0^\top\Sigma_0^{-1}\mu_0 - \mu_N^\top\Sigma_N^{-1}\mu_N$ is the residual that updates $\beta$.

---

### Q1 (Bonus). Logistic Regression Gradient

Given $h_i(\theta) = \sigma(\theta^\top x_i)$, $\sigma(z) = \frac{1}{1+e^{-z}}$, with binary cross-entropy loss:

$$
L(\theta) = -\sum_{i=1}^n \left[y_i\log h_i + (1-y_i)\log(1-h_i)\right]
$$

**Key property of the sigmoid:**

$$
\frac{d\sigma}{dz} = \sigma(z)(1-\sigma(z))
$$

**Gradient derivation:** For a single term, $\frac{\partial}{\partial\theta}\ell_i = \frac{\partial}{\partial h_i}\ell_i \cdot \frac{\partial h_i}{\partial\theta}$.

$$
\frac{\partial \ell_i}{\partial h_i} = -\frac{y_i}{h_i} + \frac{1-y_i}{1-h_i} = \frac{h_i - y_i}{h_i(1-h_i)}
$$

$$
\frac{\partial h_i}{\partial\theta} = h_i(1-h_i)\,x_i
$$

Multiplying and summing over $i$:

$$
\boxed{\nabla L(\theta) = X^\top(h - y)}
$$

where $h = (\sigma(\theta^\top x_1), \ldots, \sigma(\theta^\top x_n))^\top$.

---

### Q2. Poisson Regression (Programming)

Model: $y_i \sim \text{Pois}(\lambda_i)$, $\log\lambda_i = \theta_0 + \theta_1\,\text{temp}_i + \theta_2\,\text{humidity}_i + \theta_3\,\text{windspeed}_i$

**Interpretation of `temp` coefficient:** $\hat\theta_{\text{temp}} = 0.070189$. Holding other variables fixed, a one-unit increase in temperature multiplies the expected number of rentals by $e^{0.0702} \approx 1.073$ (approximately +7.3%).

**Prediction at $\text{temp}=25, \text{humidity}=50, \text{windspeed}=10$:**

$$
\hat\lambda = \exp(3.2085 + 0.0702\times25 - 0.0153\times50 - 0.0404\times10) \approx 44.52
$$

---

## Worksheet 04

### Q1. Likelihood-Based Loss Functions

#### (a) Negative Log-Likelihood (NLL) Loss

$$
\ell(y, x; \theta) = -\log p(y \mid x; \theta)
$$

#### (b) Empirical Risk under i.i.d. Data

$$
L(\theta) = \frac{1}{n}\sum_{i=1}^n \ell(y_i, x_i; \theta) = -\frac{1}{n}\sum_{i=1}^n \log p(y_i \mid x_i; \theta)
$$

#### (c) Equivalence: Likelihood Model $\leftrightarrow$ Loss Function

Maximising $\prod_i p(y_i|x_i;\theta)$ is equivalent to minimising $-\sum_i \log p(y_i|x_i;\theta)$, which is the NLL. Specifying a likelihood distribution automatically determines the training objective, and vice versa. MLE $\equiv$ empirical risk minimisation with NLL loss.

#### (d) NLL for the Heteroskedastic Gaussian Model (**high-frequency derivation question**)

Model: $p(y|x;\theta) = \mathcal{N}(f(x;\theta),\, e^{h(x;\theta)})$, where $f$ predicts the mean and $h$ predicts the log-variance.

**Derivation:** The Gaussian log-density is:

$$
-\log p(y|x;\theta) = \frac{1}{2}\log(2\pi e^{h}) + \frac{(y-f)^2}{2e^h} = \frac{1}{2}h + \frac{1}{2}(y-f)^2 e^{-h} + \text{const}
$$

$$
\boxed{\ell(y,x;\theta) = \frac{1}{2}h(x;\theta) + \frac{1}{2}(y - f(x;\theta))^2 e^{-h(x;\theta)}}
$$

#### (e) Interpretation of the Two Loss Terms (**must be able to explain**)

| Term                          | Interpretation                                                                                                                                                                       |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| $\frac{1}{2}(y-f)^2 e^{-h}$ | **Weighted residual:** when $e^h$ (variance) is large, the penalty $e^{-h}$ is small, allowing larger residuals; when $e^h$ is small, residuals are penalised heavily    |
| $\frac{1}{2}h$              | **Regularisation term:** prevents the model from setting $h\to+\infty$ to make $e^{-h}\to 0$ and trivially eliminate the residual penalty (degenerate solution prevention) |

**Core insight:** The loss automatically balances fitting accuracy against prediction uncertainty. The model is penalised for being overconfident as well as for being poorly calibrated.

---

### Q2. Bayes Optimal Predictor (Lagrange Multipliers on the Simplex)

**Problem:** $y \in \{1,\ldots,K\}$, loss is cross-entropy $\ell(y,t) = -\sum_k \mathbf{1}\{y=k\}\log t_k$. Find:

$$
f^*(x) = \arg\min_{t \in \Delta_{K-1}} \mathbb{E}_{p^*(y|x)}[\ell(y,t)]
$$

**Conditional risk:**

$$
\mathcal{R}_x(t) = -\sum_{k=1}^K p_k \log t_k, \quad p_k = p^*(y=k|x)
$$

**Lagrangian** (equality constraint $\sum_k t_k = 1$; note $t_k > 0$ at any interior optimum since $\log t_k \to -\infty$ as $t_k \to 0^+$):

$$
\mathcal{L}(t,\lambda) = -\sum_k p_k\log t_k + \lambda\!\left(\sum_k t_k - 1\right)
$$

**First-order condition:**

$$
\frac{\partial \mathcal{L}}{\partial t_k} = -\frac{p_k}{t_k} + \lambda = 0 \implies t_k = \frac{p_k}{\lambda}
$$

**Substituting into constraint** $\sum_k t_k = 1$:

$$
\frac{1}{\lambda}\sum_k p_k = 1 \implies \lambda = \sum_k p_k = 1
$$

$$
\boxed{t_k^* = p_k = p^*(y=k \mid x)}
$$

**Conclusion:** Under cross-entropy loss, the Bayes optimal predictor is precisely the **true conditional posterior probability** itself.

---

### Appendix (WS04): Key Points for Simplex Optimisation

- When the loss contains $\log t_k$, the optimal solution lies in the interior ($t_k > 0$ for all $k$), since $t_k \to 0^+$ drives the loss to $+\infty$.
- Therefore, only the equality constraint $\sum_k t_k = 1$ needs to be imposed; the inequality constraints $t_k \geq 0$ are automatically satisfied.

---

## Worksheet 05

### Q1. Random Forests: Split Bias and Feature Subsampling

#### (a) Why Bagging Underutilises Weakly Predictive but Correlated Features

Suppose $x_j$ is a weak predictor but highly correlated with a strong feature $x_k$:

1. Each node split greedily selects the maximum impurity reduction; $x_k$ almost always wins.
2. Once $x_k$ has already been used to split at higher levels, the incremental information from $x_j$ is diminished (redundancy), making it even less likely to be selected.
3. Bagging only resamples data rows, leaving the full feature candidate set unchanged, so the same strong feature $x_k$ dominates across most trees.

**Result:** $x_j$ appears far less frequently in bagging trees, and its importance is systematically underestimated.

#### (b) How Feature Subsampling ($q < p$) Alleviates Bias

1. At many nodes, the strong feature $x_k$ is absent from the candidate subset, giving weaker correlated features a chance to be selected.
2. Tree structures become more decorrelated, reducing the "single strong feature dominates" effect.
3. Variable importance estimates become more accurate; ensemble variance decreases.

#### (c) Bias–Variance Trade-off at the Extreme $q = 1$

| Effect                            | Reason                                                                                            |
| --------------------------------- | ------------------------------------------------------------------------------------------------- |
| **Bias increases**          | Many nodes cannot access informative features; individual trees are very weak                     |
| **Variance decreases**      | Trees are extremely different from each other; low inter-tree correlation stabilises the ensemble |
| **Not necessarily optimal** | In sparse strong-signal settings, the increase in bias dominates and overall performance degrades |

#### (d) Optimal Choice of $q$ in Sparse vs Dense Signal Regimes

| Regime                                                                 | Feature structure                         | Recommended$q$                                             |
| ---------------------------------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------ |
| **Sparse strong signal** $f(x)=\sin(x_0)+0.5x_1$               | Only a few features carry strong signal   | Medium-to-large (ensure the key features are often included) |
| **Dense weak signal** $f(x)=\frac{1}{10}\sum_{j=0}^9\sin(x_j)$ | Many features each contribute weak signal | Small-to-medium (maintain decorrelation)                     |

#### (e) Effect of Number of Trees $B$ on Bias and Variance

1. Increasing $B$ has **virtually no effect on bias** — the modelling capacity of individual trees does not change.
2. Increasing $B$ **reduces ensemble variance**, making predictions more stable.
3. Test error typically drops sharply then **plateaus** (diminishing returns).
4. In practice, choose the smallest $B$ at which the OOB or validation error stabilises.

> **One-line summary:** $q$ governs the bias–variance trade-off and inter-tree correlation; $B$ primarily reduces variance and improves stability.

---

## Worksheet 06

### Q1. Real AdaBoost

Additive model $h^{(B)}(x) = \sum_{b=1}^B f^{(b)}(x)$, exponential loss $L(h) = \sum_i \exp(-y_i h(x_i))$, $y_i \in \{-1,+1\}$.

#### (a) Weighted Loss Form after Adding One Boosting Round

$$
L(h^{(b)}) = \sum_i \exp\bigl(-y_i(h^{(b-1)}(x_i)+f(x_i))\bigr) = \sum_i \underbrace{\exp(-y_i h^{(b-1)}(x_i))}_{w_i^{(b)}} \exp(-y_i f(x_i))
$$

$$
\boxed{\min_f \sum_i w_i^{(b)} \exp(-y_i f(x_i)), \qquad w_i^{(b)} = \exp(-y_i h^{(b-1)}(x_i))}
$$

Samples misclassified by the current ensemble $h^{(b-1)}$ receive larger weights, forcing the next weak learner to focus on them.

#### (b) Optimal Leaf Value $\gamma_j$ for Tree Weak Learners (**derivation question**)

Let the $b$-th round tree output $\gamma_j$ on leaf region $R_j$. The contribution from leaf $j$ is:

$$
\phi_j(\gamma_j) = \underbrace{\sum_{i\in R_j,\,y_i=+1} w_i^{(b)}}_{A_j} e^{-\gamma_j} + \underbrace{\sum_{i\in R_j,\,y_i=-1} w_i^{(b)}}_{B_j} e^{\gamma_j}
$$

Setting $\phi_j'(\gamma_j) = 0$:

$$
-A_j e^{-\gamma_j} + B_j e^{\gamma_j} = 0 \implies e^{2\gamma_j} = \frac{A_j}{B_j}
$$

$$
\boxed{\gamma_j = \frac{1}{2}\log\frac{\sum_{i\in R_j,\,y_i=+1} w_i^{(b)}}{\sum_{i\in R_j,\,y_i=-1} w_i^{(b)}}}
$$

**Interpretation:** $\gamma_j > 0$ when positive-class weights dominate in $R_j$ (predict +1 with confidence); $\gamma_j < 0$ when negative-class weights dominate. The magnitude reflects the degree of class imbalance within the leaf.

#### (c) Role of the Step Size $\alpha^{(b)}$ in Real AdaBoost

In the standard formulation $h^{(b)} = h^{(b-1)} + \alpha^{(b)} f^{(b)}$, Real AdaBoost's leaf values $\gamma_j$ are obtained by direct optimisation of the exponential loss, so the step size is **absorbed into the output magnitude** of the weak learner. An explicit shrinkage parameter $\nu \in (0,1]$ can be introduced as $h^{(b)} = h^{(b-1)} + \nu f^{(b)}$ to act as regularisation (in this worksheet, $\nu = 1$).

#### (d) Real AdaBoost vs Discrete AdaBoost

| Comparison          | Discrete AdaBoost           | Real AdaBoost                                  |
| ------------------- | --------------------------- | ---------------------------------------------- |
| Weak learner output | $\pm 1$ (direction only)  | Real-valued confidence (direction + magnitude) |
| Leaf updates        | Uniform magnitude per round | Different magnitude per leaf, per round        |
| Expressiveness      | Weaker                      | Stronger                                       |

#### (e) Regularisation Role of the Number of Rounds $B$

| Number of rounds$B$ | Effect                                                     |
| --------------------- | ---------------------------------------------------------- |
| Too small             | Underfitting; both training and test error are high        |
| Moderate              | Margins improve; test performance is typically at its best |
| Too large             | May overfit to noise; test error increases or plateaus     |

**Conclusion:** $B$ acts as an "early-stopping style" implicit regularisation hyperparameter and should be selected via cross-validation.

---

## Cheat Sheet

> Compact formulae most suitable for your 2-sided cheat sheet, organised by topic.

### 1. Norm Inequalities

$$
\|x\|_\infty \leq \|x\|_2 \leq \|x\|_1 \leq \sqrt{d}\,\|x\|_2 \leq d\,\|x\|_\infty
$$

### 2. Bias–Variance Decomposition

$$
\mathbb{E}[(h-h^*)^2] = \text{Var}(h) + \text{Bias}(h)^2
$$

Conditional form (regression trees):

$$
= \mathbb{E}[\text{Var}(h\mid R)] + \mathbb{E}[(\mathbb{E}[h\mid R]-h^*)^2]
$$

### 3. Vectorised Distance Computation

$$
\mathbf{d}^2 = \text{diag}(XX^\top) - 2Xq + \|q\|_2^2\cdot\mathbf{1}_n
$$

### 4. Entropy & Information Gain

$$
H(D) = -\sum_c p_c\log_2 p_c, \qquad IG = H(\text{parent}) - \sum_\text{child}\frac{|R_\text{child}|}{|R_\text{parent}|}H(\text{child})
$$

### 5. Bayesian Linear Regression Posterior Updates

$$
\Sigma_N = (X^\top X + \Sigma_0^{-1})^{-1}, \qquad \mu_N = \Sigma_N(X^\top y + \Sigma_0^{-1}\mu_0)
$$

$$
\alpha_N = \alpha_0 + \frac{n}{2}, \qquad \beta_N = \beta_0 + \frac{1}{2}(y^\top y + \mu_0^\top\Sigma_0^{-1}\mu_0 - \mu_N^\top\Sigma_N^{-1}\mu_N)
$$

### 6. Logistic Regression Gradient

$$
\frac{d\sigma}{dz} = \sigma(z)(1-\sigma(z)), \qquad \nabla L(\theta) = X^\top(h-y)
$$

### 7. Heteroskedastic Gaussian NLL

$$
\ell = \frac{1}{2}h(x;\theta) + \frac{1}{2}(y-f(x;\theta))^2 e^{-h(x;\theta)}
$$

### 8. Bayes Optimal Predictor (Cross-Entropy)

$$
t_k^* = p^*(y=k\mid x)
$$

### 9. AdaBoost Weights & Optimal Leaf Value

$$
w_i^{(b)} = \exp(-y_i h^{(b-1)}(x_i))
$$

$$
\gamma_j = \frac{1}{2}\log\frac{\sum_{i\in R_j,\,y_i=+1}w_i}{\sum_{i\in R_j,\,y_i=-1}w_i}
$$

### 10. Poisson Regression

$$
y_i\sim\text{Pois}(\lambda_i),\quad \log\lambda_i = x_i^\top\theta
$$

Coefficient interpretation: holding other variables fixed, a unit increase in $x_j$ multiplies the expected count $\lambda$ by $e^{\theta_j}$.

---

## Quick Revision Priority

| Priority | Content                                                                  | Source                        |
| -------- | ------------------------------------------------------------------------ | ----------------------------- |
| ★★★   | Bias-variance decomposition proof (WS02 Q1a, Q1b)                        | Core derivation               |
| ★★★   | AdaBoost optimal leaf value derivation (WS06 Q1b)                        | Core derivation               |
| ★★★   | Heteroskedastic Gaussian NLL derivation & interpretation (WS04 Q1d, Q1e) | Core derivation               |
| ★★★   | Bayes optimal predictor via Lagrange multipliers (WS04 Q2)               | Core derivation               |
| ★★★   | Information gain numerical calculation (WS02 Q2c)                        | Numerical; likely verbatim    |
| ★★☆   | Bayesian LR posterior update parameters (WS03 Q1d)                       | Formula; write on cheat sheet |
| ★★☆   | Vectorised distance formula (WS01 Q3a)                                   | Formula                       |
| ★★☆   | Logistic regression gradient derivation (WS03 Q1 bonus)                  | Matrix calculus               |
| ★☆☆   | Random Forest$q$ and $B$ bias-variance analysis (WS05)               | Conceptual understanding      |
| ★☆☆   | Vector norm inequality proofs (WS01 Q1)                                  | Basic proof                   |

> WS07 & WS08 are **completely outside the exam scope** — no revision needed.
