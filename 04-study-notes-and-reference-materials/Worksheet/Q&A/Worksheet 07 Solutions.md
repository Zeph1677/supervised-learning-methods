# STAT3006/7305 — Worksheet 07 解答笔记

---

## Q1. Gaussian Processes for Classification

给定 latent function 先验：

$$
f(x)\sim GP(0,k(x,x')).
$$

训练点记为 $X=\{x_i\}_{i=1}^n$，对应 latent 向量

$$
f=[f(x_1),\dots,f(x_n)]^\top.
$$

标签 $y_i\in\{-1,+1\}$。

---

### (a) 为什么在分类里对 latent function 放 GP 先验，而不是直接对 $y$ 建模

1. GP 是对实值函数的先验，天然定义在连续函数空间上，便于表达平滑性与相关结构。
2. 分类标签离散，直接对 $y$ 施加高斯先验不合理。
3. 通过 link function（如 logistic/probit）把实值 latent $f(x)$ 映射为 $P(y=1\mid x)$，即可把“函数先验”与“离散观测”结合。

---

### (b) 写出 $f$ 的联合先验分布

由 GP 定义，有限维边缘为多元高斯：

$$
f\mid X \sim \mathcal N(0,K),
$$

其中

$$
K_{ij}=k(x_i,x_j),\quad i,j=1,\dots,n.
$$

---

### (c) Logistic likelihood

给定

$$
p(y_i=1\mid f_i)=\sigma(f_i),\qquad \sigma(z)=\frac{1}{1+e^{-z}}.
$$

#### (i) 条件独立下完整似然

$$
p(y\mid f)=\prod_{i=1}^n p(y_i\mid f_i)
=\prod_{i=1}^n \sigma(f_i)^{\mathbf 1\{y_i=1\}}\bigl(1-\sigma(f_i)\bigr)^{\mathbf 1\{y_i=-1\}}.
$$

#### (ii) 用 $y_i\in\{-1,+1\}$ 的简化形式

利用恒等式 $1-\sigma(f)=\sigma(-f)$，可写成

$$
\boxed{p(y\mid f)=\prod_{i=1}^n \sigma(y_i f_i)}.
$$

#### (iii) 为什么后验 $p(f\mid y)$ 不是高斯

后验为

$$
p(f\mid y)\propto p(y\mid f)p(f)
\propto \left[\prod_{i=1}^n \sigma(y_i f_i)\right]\exp\left(-\frac12 f^\top K^{-1}f\right).
$$

其中 logistic 项不是关于 $f$ 的二次指数形式（非 $\exp(-\frac12 f^\top A f + b^\top f)$），与高斯先验相乘后不再是高斯分布。

---

### (d) 后验与 MAP 问题

后验（比例形式）：

$$
p(f\mid y)\propto \prod_{i=1}^n \sigma(y_i f_i)\cdot \mathcal N(f\mid 0,K).
$$

MAP 等价于最大化 log posterior：

$$
\hat f=\arg\max_f\Bigg\{\sum_{i=1}^n\log\sigma(y_i f_i)-\frac12 f^\top K^{-1}f\Bigg\}.
$$

等价最小化负对数后验：

$$
\hat f=\arg\min_f\Bigg\{-\sum_{i=1}^n\log\sigma(y_i f_i)+\frac12 f^\top K^{-1}f\Bigg\}.
$$

---

### (e) Laplace 近似

设 $\hat f$ 为 MAP 点，使用二阶泰勒展开近似后验：

$$
p(f\mid y)\approx \mathcal N(\hat f,\Sigma).
$$

#### (i) $\hat f$ 的角色

$\hat f$ 是近似高斯的中心（均值/众数位置），表示后验最可能的 latent function 值。

#### (ii) 协方差 $\Sigma$ 如何构造

令

$$
\Psi(f)= -\log p(f\mid y)
= -\log p(y\mid f) + \frac12 f^\top K^{-1}f + c.
$$

在 $\hat f$ 附近二阶展开，协方差由 Hessian 的逆给出：

$$
\Sigma = \bigl(\nabla^2\Psi(\hat f)\bigr)^{-1}
= (K^{-1}+W)^{-1},
$$

其中

$$
W=-\nabla^2\log p(y\mid f)\big|_{f=\hat f}
=\operatorname{diag}(\pi_i(1-\pi_i)),
\quad \pi_i=\sigma(\hat f_i).
$$

---

### (f) 测试点预测

令测试点 $x_*$ 对应 latent 为 $f_*=f(x_*)$，定义

$$
k_*=[k(x_1,x_*),\dots,k(x_n,x_*)]^\top,\quad k_{**}=k(x_*,x_*).
$$

#### (i) 在 Laplace 下的 $p(f_*\mid y)$

先验条件分布：

$$
f_*\mid f \sim \mathcal N\bigl(k_*^\top K^{-1}f,\,k_{**}-k_*^\top K^{-1}k_*\bigr).
$$

再对 $q(f)=\mathcal N(\hat f,\Sigma)$ 积分，得

$$
p(f_*\mid y)\approx \mathcal N(\mu_*,\sigma_*^2),
$$

$$
\mu_* = k_*^\top K^{-1}\hat f,
$$

$$
\sigma_*^2 = k_{**}-k_*^\top K^{-1}k_* + k_*^\top K^{-1}\Sigma K^{-1}k_*.
$$

#### (ii) 如何计算 $p(y_*=1\mid y)$

$$
p(y_*=1\mid y)=\int \sigma(f_*)\,\mathcal N(f_*\mid\mu_*,\sigma_*^2)\,df_*.
$$

该积分对 logistic 链接无闭式解，实践中常用：

1. 一维数值积分（Gauss-Hermite）；或
2. 近似公式

$$
p(y_*=1\mid y)\approx \sigma\left(\frac{\mu_*}{\sqrt{1+\pi\sigma_*^2/8}}\right).
$$

---

### (g) GP 分类中的决策边界与核函数影响

1. 决策边界由预测类别概率相等确定：

$$
p(y=1\mid x)=0.5.
$$

在对称链接下等价于 latent score 为 0 的等值面（近似地 $\mu(x)=0$）。

2. 核函数决定边界几何：
   RBF 核产生更平滑弯曲边界；
   较大 length-scale 更平滑（低复杂度）；
   较小 length-scale 允许更细碎边界（高复杂度）。
3. 因此核与其超参数直接控制“函数先验平滑度”和分类边界灵活性。

---

## 小结

1. GP 分类的难点是非高斯似然导致后验不可解析。
2. Laplace 用 MAP 点二阶近似把后验恢复为可处理的高斯形式。
3. 预测概率需要再做一次一维积分或近似。
