# STAT3006 Worksheets Quick Reference

## Worksheet 01

**Q1(a)** Prove $\|x\|_2 \leq \|x\|_1$:
$$\|x\|_1^2 = \left(\sum_i|x_i|\right)^2 = \sum_i|x_i|^2 + 2\sum_{i<j}|x_i||x_j| \geq \sum_i|x_i|^2 = \|x\|_2^2 \implies \|x\|_2 \leq \|x\|_1$$

**Q1(b)** Prove $\lim_{p\to\infty}\|x\|_p = \|x\|_\infty$: Set $M = \max_i|x_i|$. Then $M \leq \|x\|_p \leq d^{1/p}M$. As $p\to\infty$, $d^{1/p}\to 1$, so $\|x\|_p \to M = \|x\|_\infty$.

**Q2(a)** For i.i.d. samples with $\mathbb{E}[x_i]=\mu$, $\Var(x_i)=\sigma^2$: 
- $\mathbb{E}[\bar{x}_n] = \mu$  
- $\Var(\bar{x}_n) = \sigma^2/n$

**Q2(b)** Weak LLN by Chebyshev: $P(|\bar{x}_n-\mu|>\varepsilon) \leq \frac{\sigma^2}{n\varepsilon^2} \to 0$ as $n\to\infty$.

**Q2(c)** Convergence in probability vs. almost sure: $\xrightarrow{P}$ controls error at each fixed $n$; $\xrightarrow{\text{a.s.}}$ is pathwise (stronger).

**Q3(a)** Vectorized squared distances: $\mathbf{d}^2 = \text{diag}(XX^\top) - 2Xq + \|q\|_2^2 \mathbf{1}_n$

**Q3(b)** Vectorization advantages: Reduces Python interpreter overhead, enables SIMD/BLAS optimizations, improves cache locality. Typically 30–100× faster.

---

## Worksheet 02

**Q1(a)** Bias-variance decomposition: 
$$\mathbb{E}[(h-h^*)^2] = \Var(h) + (\mathbb{E}[h]-h^*)^2$$
Proof: $(h-h^*)^2 = ((h-\mathbb{E}[h]) + (\mathbb{E}[h]-h^*))^2$; middle cross-term vanishes.

**Q1(b)** For trees conditioned on leaf $R$: 
$$\mathbb{E}[(h-h^*)^2] = \mathbb{E}[\Var(h\mid R)] + \mathbb{E}[(\mathbb{E}[h\mid R]-h^*)^2]$$

**Q2(a)** Entropy: $H(D) = -\sum_c p_c\log_2 p_c$ (class proportions $p_c$)

**Q2(a)** Conditional entropy: $H(y\mid s) = \sum_k \frac{|R_k|}{|R|} H(R_k)$ (weighted avg after split)

**Q2(b)** Information gain: $IG = H(\text{parent}) - H(y\mid s)$. Maximizing IG is equivalent to minimizing $H(y\mid s)$ (parent entropy is fixed).

**Q2(c)** Numerical example (6+, 4− parent; split into 4+1− and 2+3−):
- $H_{\text{parent}} = 0.9710$ bits  
- $H_L = 0.7219$, $H_R = 0.9710$  
- $H(y\mid s) = 0.5 \times 0.7219 + 0.5 \times 0.9710 = 0.8464$  
- $IG = 0.9710 - 0.8464 = 0.1246$ bits

---

## Worksheet 03

**Q1(a)** Linear regression likelihood: $p(y\mid X,\theta,\sigma^2) = (2\pi\sigma^2)^{-n/2}\exp\left(-\frac{\|y-X\theta\|^2}{2\sigma^2}\right)$

**Q1(b)** Conjugate prior: $\theta\mid\sigma^2 \sim \mathcal{N}(\mu_0, \sigma^2\Sigma_0)$; $\sigma^2 \sim \text{Inv-Gamma}(\alpha_0,\beta_0)$

**Q1(d)** Posterior (Normal-Inverse-Gamma):
- $\Sigma_N = (X^\top X + \Sigma_0^{-1})^{-1}$
- $\mu_N = \Sigma_N(X^\top y + \Sigma_0^{-1}\mu_0)$
- $\alpha_N = \alpha_0 + n/2$
- $\beta_N = \beta_0 + \frac{1}{2}(y^\top y + \mu_0^\top\Sigma_0^{-1}\mu_0 - \mu_N^\top\Sigma_N^{-1}\mu_N)$

**Q1(bonus)** Logistic gradient: $\nabla_\theta \ell = (h(\theta) - y) \odot x$ per sample, or $\nabla L(\theta) = X^\top(h-y)$ in matrix form.

**Q2(c)** Poisson regression with log link: Increase feature $x_j$ by 1 unit $\Rightarrow$ multiply expected rate by $e^{\theta_j}$.

---

## Worksheet 04

**Q1(a)** Negative log-likelihood loss: $\ell(y,x;\theta) = -\log p(y\mid x;\theta)$

**Q1(b)** Empirical risk: $L(\theta) = \frac{1}{n}\sum_i \ell(y_i,x_i;\theta) = -\frac{1}{n}\sum_i \log p(y_i\mid x_i;\theta)$. MLE minimizes NLL.

**Q1(d)** Heteroskedastic Gaussian $p(y\mid x) = \mathcal{N}(f(x), e^{h(x)})$:
$$\ell(y,x) = \frac{1}{2}h(x) + \frac{1}{2}(y-f(x))^2 e^{-h(x)}$$
First term prevents inflating variance; second term is uncertainty-weighted residual.

**Q2** Bayes optimal under cross-entropy: 
$$\min_t \mathbb{E}[-\sum_k p_k\log t_k] \Rightarrow t_k^* = p_k = p^*(y=k\mid x)$$
Solution: output the true conditional class probabilities.

---

## Worksheet 05

**Q1(a–b)** Bagging underuses weak correlated features: Strong variables dominate greedy splits; subsampling features forces weaker alternatives to compete.

**Q1(c)** Feature subsampling (random forest) fixes this: Smaller $q$ reduces tree correlation, improves weak signal recovery, lowers ensemble variance.

**Q1(d)** Extreme small $q$ (e.g., $q=1$): Bias ↑, Variance ↓. Sparse strong signal prefers medium/large $q$; dense weak signal tolerates small $q$.

**Q1(e)** Effects of $q$: 
- Sparse signal: larger $q$ needed to hit informative features; extreme $q=1$ hurts
- Dense signal: smaller $q$ often works, maintains decorrelation without losing signal

**Q1(f)** Effects of $B$: Increases $B$ reduces variance, negligible effect on bias. Plateau effect: test error stabilizes after sufficient $B$. Choose $B$ where validation curve flattens.

---

## Worksheet 06

**Q1(a)** Weighted exponential loss additive update: 
$$L(h^{(b)}) = \sum_i w_i^{(b)} e^{-y_i f(x_i)}, \quad w_i^{(b)} = e^{-y_i h^{(b-1)}(x_i)}$$

**Q1(b)** Optimal leaf value (Real AdaBoost):
$$\gamma_j = \frac{1}{2}\log\frac{\sum_{i\in R_j, y_i=+1}w_i^{(b)}}{\sum_{i\in R_j, y_i=-1}w_i^{(b)}} = \frac{1}{2}\log\frac{A_j}{B_j}$$
where $A_j, B_j$ are weighted sums of positive/negative samples in leaf $j$.

**Q1(c)** Real AdaBoost output: Real-valued confidence (not just ±1); more expressive than Discrete AdaBoost.

**Q1(e)** Rounds $B$ as implicit regularization: Small $B$ → underfitting; medium $B$ → optimal; large $B$ → overfitting or plateau. Early stopping effect.

---

## Summary of Key Formulas

| Topic | Formula |
|-------|---------|
| Sample mean variance | $\Var(\bar{x}_n) = \sigma^2/n$ |
| Information gain | $IG = H(\text{parent}) - H(y\mid s)$ |
| Posterior precision | $\Sigma_N^{-1} = X^\top X + \Sigma_0^{-1}$ |
| Heteroskedastic loss | $\ell = \frac{1}{2}h + \frac{1}{2}(y-f)^2e^{-h}$ |
| Bayes optimal (cat.) | $t_k^* = p^*(y=k\mid x)$ |
| RF optimal leaf | $\gamma_j^* = \frac{1}{2}\log(A_j/B_j)$ |
