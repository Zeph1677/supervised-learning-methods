# STAT3006/7305 — Worksheet 04 解答笔记

---

## Q1. Likelihood-Based Loss Functions

设条件模型为 $p(y\mid x;\theta)$。

### (a) 定义负对数似然 (NLL) 损失

单样本损失定义为

$$
\ell(y,x;\theta) = -\log p(y\mid x;\theta).
$$

---

### (b) i.i.d. 数据下经验风险

给定样本 $\{(x_i,y_i)\}_{i=1}^n$，平均经验风险为

$$
L(\theta)=\frac{1}{n}\sum_{i=1}^n \ell(y_i,x_i;\theta)
= -\frac{1}{n}\sum_{i=1}^n \log p(y_i\mid x_i;\theta).
$$

---

### (c) 为什么“指定似然模型”等价于“指定损失函数”

因为在最大似然估计中，我们求

$$
\hat\theta = \arg\max_\theta \prod_{i=1}^n p(y_i\mid x_i;\theta)
= \arg\min_\theta \left[-\sum_{i=1}^n \log p(y_i\mid x_i;\theta)\right].
$$

所以一旦给定了 $p(y\mid x;\theta)$，就自动给定了对应训练目标（NLL）；反过来，很多常见损失都可看作某种噪声模型的 NLL。

---

### (d) 异方差高斯模型的 NLL

模型：

$$
p(y\mid x;\theta)=\mathcal N\bigl(f(x;\theta),\exp(h(x;\theta))\bigr).
$$

记

$$
\mu(x)=f(x;\theta),\quad \sigma^2(x)=\exp(h(x;\theta)).
$$

高斯密度给出

$$
-\log p(y\mid x;\theta)
= \frac{1}{2}\log(2\pi\sigma^2(x)) + \frac{(y-\mu(x))^2}{2\sigma^2(x)}.
$$

代入 $\sigma^2(x)=e^{h(x;\theta)}$，得到（忽略与 $\theta$ 无关常数 $\frac12\log 2\pi$）：

$$
\ell(y,x;\theta)
= \frac12\,h(x;\theta)
+ \frac12\,(y-f(x;\theta))^2\exp\bigl(-h(x;\theta)\bigr)
+ \text{const}.
$$

即 up to constants:

$$
\boxed{\ell(y,x;\theta) \propto \frac12\,h(x;\theta)
+ \frac12\,(y-f(x;\theta))^2e^{-h(x;\theta)}}.
$$

---

### (e) 对该损失的解释

损失由两部分组成：

1. 加权残差项 $\frac12(y-f)^2e^{-h}$：
当 $e^{h}$ 大（预测不确定性高）时，$e^{-h}$ 小，残差惩罚减弱；
当 $e^{h}$ 小（预测不确定性低）时，残差惩罚增强。

2. 方差复杂度项 $\frac12 h$：
它防止模型通过无限增大方差来“逃避”残差惩罚。
如果没有 $h$ 这项，模型可令 $h\to +\infty$，使 $e^{-h}\to 0$，从而把残差项压到接近 0，导致退化解。

因此该目标实现了“拟合误差”和“预测不确定性”之间的平衡。

---

## Q2. Bayes Optimal Predictor (Categorical Likelihood)

类别 $y\in\{1,\dots,K\}$，预测输出 $t=(t_1,\dots,t_K)\in\Delta_{K-1}$。
损失为交叉熵：

$$
\ell(y,t)=-\sum_{k=1}^K \mathbf 1\{y=k\}\log t_k.
$$

对固定 $x$，记真实后验类别概率

$$
p_k = p^*(y=k\mid x).
$$

则条件风险为

$$
\mathcal R_x(t)=\mathbb E_{p^*(y\mid x)}[\ell(y,t)]
= -\sum_{k=1}^K p_k\log t_k,
$$

约束为 $\sum_{k=1}^K t_k=1,\ t_k\ge 0$。

在内点情形（$p_k>0$ 时最优也在 $t_k>0$）下，用拉格朗日乘子：

$$
\mathcal L(t,\lambda)= -\sum_{k=1}^K p_k\log t_k + \lambda\left(\sum_{k=1}^K t_k-1\right).
$$

一阶条件：

$$
\frac{\partial \mathcal L}{\partial t_k} = -\frac{p_k}{t_k}+\lambda=0
\Rightarrow t_k=\frac{p_k}{\lambda}.
$$

对 $k$ 求和并用约束：

$$
1=\sum_{k=1}^K t_k=\frac{1}{\lambda}\sum_{k=1}^K p_k=\frac{1}{\lambda}
\Rightarrow \lambda=1.
$$

所以

$$
\boxed{t_k^*=p_k=p^*(y=k\mid x)}.
$$

即 Bayes 最优预测器是

$$
\boxed{f^*(x)=\bigl(p^*(y=1\mid x),\dots,p^*(y=K\mid x)\bigr)}.
$$

这说明：在 cross-entropy 下，最优输出就是“真实条件概率分布”本身。
