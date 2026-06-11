# STAT3006/7305 - Worksheet 03 解答笔记

---

## 1. Bayesian Linear Regression with Unknown Variance

设模型为

$$
y = X\theta + \varepsilon,\quad \varepsilon \sim N(0,\sigma^2 I_n),
$$

其中 $X \in \mathbb{R}^{n\times p}$，$\theta \in \mathbb{R}^p$，$\sigma^2 > 0$。

### (a) Likelihood

由高斯线性模型可知

$$
y\mid X,\theta,\sigma^2 \sim N(X\theta,\sigma^2 I_n).
$$

因此似然函数为

$$
p(y\mid X,\theta,\sigma^2)
= (2\pi\sigma^2)^{-n/2}
\exp\!\left(-\frac{1}{2\sigma^2}(y-X\theta)^\top(y-X\theta)\right).
$$

### (b) Prior

给定共轭先验

$$
\theta\mid\sigma^2 \sim N(\mu_0,\sigma^2\Sigma_0),
\qquad
\sigma^2\sim \text{Inv-Gamma}(\alpha_0,\beta_0),
$$

联合先验可写为

$$
p(\theta,\sigma^2)=p(\theta\mid\sigma^2)p(\sigma^2),
$$

其中

$$
p(\theta\mid\sigma^2)
= (2\pi\sigma^2)^{-p/2}|\Sigma_0|^{-1/2}
\exp\!\left(-\frac{1}{2\sigma^2}(\theta-\mu_0)^\top\Sigma_0^{-1}(\theta-\mu_0)\right),
$$

$$
p(\sigma^2)
= \frac{\beta_0^{\alpha_0}}{\Gamma(\alpha_0)}(\sigma^2)^{-(\alpha_0+1)}
\exp\!\left(-\frac{\beta_0}{\sigma^2}\right),\quad \sigma^2>0.
$$

### (c) Posterior (up to proportionality)

由 Bayes 法则

$$
p(\theta,\sigma^2\mid X,y) \propto p(y\mid X,\theta,\sigma^2)\,p(\theta\mid\sigma^2)\,p(\sigma^2).
$$

忽略与 $(\theta,\sigma^2)$ 无关的常数，有

$$
p(\theta,\sigma^2\mid X,y)
\propto
(\sigma^2)^{-\left(\frac{n}{2}+\frac{p}{2}+\alpha_0+1\right)}
\exp\!\left[
-\frac{1}{2\sigma^2}(y-X\theta)^\top(y-X\theta)
-\frac{1}{2\sigma^2}(\theta-\mu_0)^\top\Sigma_0^{-1}(\theta-\mu_0)
-\frac{\beta_0}{\sigma^2}
\right].
$$

### (d) Posterior Distribution and updated parameters

后验可分解为

$$
p(\theta,\sigma^2\mid X,y)=p(\theta\mid\sigma^2,X,y)\,p(\sigma^2\mid X,y),
$$

并且仍是 Normal-Inverse-Gamma 形式：

$$
\theta\mid\sigma^2,X,y \sim N(\mu_N,\sigma^2\Sigma_N),
$$

$$
\sigma^2\mid X,y \sim \text{Inv-Gamma}(\alpha_N,\beta_N),
$$

更新参数为

$$
\Sigma_N=(X^\top X+\Sigma_0^{-1})^{-1},
$$

$$
\mu_N=\Sigma_N\left(X^\top y+\Sigma_0^{-1}\mu_0\right),
$$

$$
\alpha_N=\alpha_0+\frac{n}{2},
$$

$$
\beta_N=\beta_0+\frac{1}{2}\left(y^\top y+\mu_0^\top\Sigma_0^{-1}\mu_0-\mu_N^\top\Sigma_N^{-1}\mu_N\right).
$$

---

## 1(bonus). Gradient of the Logistic Regression Loss

给定

$$
h_i(\theta)=\sigma(\theta^\top x_i),\qquad
\sigma(z)=\frac{1}{1+e^{-z}},
$$

以及损失

$$
L(\theta)=-\sum_{i=1}^n\left[y_i\log h_i(\theta)+(1-y_i)\log\bigl(1-h_i(\theta)\bigr)\right].
$$

### (a) 证明 logistic 函数导数

$$
\sigma(z)=\frac{1}{1+e^{-z}}
\Rightarrow
\frac{d\sigma(z)}{dz}
=\frac{e^{-z}}{(1+e^{-z})^2}
=\frac{1}{1+e^{-z}}\left(1-\frac{1}{1+e^{-z}}\right)
=\sigma(z)\bigl(1-\sigma(z)\bigr).
$$

### (b) 计算梯度

对第 $i$ 项

$$
\ell_i(\theta)=-\left[y_i\log h_i+(1-y_i)\log(1-h_i)\right],
$$

链式法则可得

$$
\nabla \ell_i(\theta)=\bigl(h_i(\theta)-y_i\bigr)x_i.
$$

求和：

$$
\boxed{\nabla L(\theta)=\sum_{i=1}^n\bigl(h_i(\theta)-y_i\bigr)x_i}.
$$

### (c) 矩阵形式

令 $X\in\mathbb{R}^{n\times p}$，
$h=(h_1(\theta),\ldots,h_n(\theta))^\top$，
$y=(y_1,\ldots,y_n)^\top$，则

$$
\boxed{\nabla L(\theta)=X^\top(h-y)}.
$$

---

## 2. Programming Exercise: Poisson Regression

使用数据集 `bikes.csv`，变量：`temp`, `humidity`, `windspeed`, `count`。

### (a) 直方图与 Poisson 合理性

- `count` 是非负整数计数数据，适合首先考虑 Poisson GLM。
- 实际数据规模：$n=5000$。
- 样本均值约 $26.4546$，样本方差约 $398.1216$。

说明：Poisson 分布理想情况下满足均值约等于方差。该数据方差明显更大，存在过度离散（overdispersion）迹象，但 Poisson 回归仍可作为基线模型。

### (b) 拟合 Poisson 回归

模型：

$$
y_i\sim\text{Pois}(\lambda_i),\qquad
\log \lambda_i=\theta_0+\theta_1\,temp_i+\theta_2\,humidity_i+\theta_3\,windspeed_i.
$$

拟合得到（GLM, log link）：

- $\hat\theta_0=3.208547$
- $\hat\theta_{temp}=0.070189$
- $\hat\theta_{humidity}=-0.015263$
- $\hat\theta_{windspeed}=-0.040416$

### (c) 解释 `temp` 系数

在其他变量不变时，温度每增加 1 个单位：

$$
\lambda \text{ 乘以 } e^{\hat\theta_{temp}} = e^{0.070189}\approx 1.0727.
$$

即期望租车数约增加

$$
(e^{0.070189}-1)\times 100\%\approx 7.27\%.
$$

### (d) 预测 `temp=25, humidity=50, windspeed=10`

代入模型：

$$
\hat\lambda = \exp(\hat\theta_0+\hat\theta_{temp}\cdot 25+\hat\theta_{humidity}\cdot 50+\hat\theta_{windspeed}\cdot 10)
\approx 44.5206.
$$

因此预测期望租车数约为 **44.52**。

### (e) 预测值与观测值对比图

可作散点图：横轴为 observed count，纵轴为 predicted count，并画 $y=x$ 参考线。

本次拟合的简单数值参考：

- RMSE $\approx 5.0054$
- Corr(observed, predicted) $\approx 0.9680$

说明模型拟合趋势较好，但由于过度离散，进一步可考虑 Negative Binomial 回归。

---

## 参考代码（可复现）

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm

# 1) load data
bikes = pd.read_csv("bikes.csv")

# 2) histogram
plt.figure(figsize=(7, 4))
plt.hist(bikes["count"], bins=30, edgecolor="k", alpha=0.8)
plt.title("Histogram of bike rentals (count)")
plt.xlabel("count")
plt.ylabel("frequency")
plt.tight_layout()
plt.show()

# 3) Poisson regression
X = bikes[["temp", "humidity", "windspeed"]]
X = sm.add_constant(X)
y = bikes["count"]

model = sm.GLM(y, X, family=sm.families.Poisson())
res = model.fit()
print(res.params)

# 4) point prediction
x_new = pd.DataFrame({
    "const": [1.0],
    "temp": [25.0],
    "humidity": [50.0],
    "windspeed": [10.0],
})
pred = res.predict(x_new)
print("Predicted expected count:", float(pred.iloc[0]))

# 5) predicted vs observed
y_hat = res.predict(X)
plt.figure(figsize=(6, 6))
plt.scatter(y, y_hat, s=8, alpha=0.4)
mn, mx = min(y.min(), y_hat.min()), max(y.max(), y_hat.max())
plt.plot([mn, mx], [mn, mx], "r--", linewidth=1.5)
plt.xlabel("Observed count")
plt.ylabel("Predicted count")
plt.title("Predicted vs Observed (Poisson GLM)")
plt.tight_layout()
plt.show()

# optional metrics
rmse = np.sqrt(np.mean((y_hat - y) ** 2))
corr = np.corrcoef(y, y_hat)[0, 1]
print("RMSE:", rmse)
print("Correlation:", corr)
```
