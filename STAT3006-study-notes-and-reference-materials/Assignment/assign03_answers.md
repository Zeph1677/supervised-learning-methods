# STAT3006/7305 — Assignment 03 解答笔记

---

## Q1. 支持向量回归 (SVR)

设 SVR 的目标为

$$
\min_{\theta} \frac{1}{n} \sum_{i=1}^n \max\{0, |y_i - \theta^T \phi(x_i)| - \varepsilon\} + \lambda \|\theta\|^2.
$$

### (a) $\varepsilon \to 0$ 的极限

当 $\varepsilon \to 0$ 时，$\max\{0, |r|-\varepsilon\}$ 收敛到 $|r|$。
因此 SVR 目标变为：

$$
\min_{\theta} \frac{1}{n} \sum_{i=1}^n |y_i - \theta^T \phi(x_i)| + \lambda \|\theta\|^2.
$$

这就是带 $\ell_2$ 正则化的最小绝对偏差回归（KLAD）。

### (b) 只有边界点贡献梯度

令残差 $r_i = y_i - \theta^T \phi(x_i)$。
$\varepsilon$-不敏感损失的子梯度为：

$$
\partial \ell(r) =
\begin{cases}
\{0\}, & |r| < \varepsilon, \\
\{\operatorname{sign}(r)\}, & |r| > \varepsilon, \\
[-1,1], & |r| = \varepsilon.
\end{cases}
$$

因此只有当 $|r_i| \ge \varepsilon$ 时，该点才对梯度更新产生作用。

### (c) 影响强度比较

对三种损失函数，影响函数 $\psi(r) \in \partial \ell(r)$ 为：

- KRR (平方损失)：$\psi(r)=2r$；
- KLAD (绝对损失)：$\psi(r)=\operatorname{sign}(r)$；
- SVR：
  - $\psi(r)=0$ 若 $|r|<\varepsilon$；
  - $\psi(r)=\operatorname{sign}(r)$ 若 $|r|>\varepsilon$。

#### 解释

- KRR：$|\psi(r)|$ 随残差线性增长，离群点影响无界；
- KLAD：$|\psi(r)|$ 有界为 1，离群点影响有限；
- SVR：小残差点不参与更新，鲁棒性最强。

#### 结论

KLAD 和 SVR 比 KRR 更鲁棒，尤其是在存在离群点时。

### (d) 经验比较

对干净数据和被污染数据分别训练 KRR、KLAD 和 SVR：

- KRR 通常在干净数据上拟合最好，但对污染数据敏感；
- KLAD 对异常值稳健，训练和测试误差差距较小；
- SVR 通过 $\varepsilon$ 调节支持向量数量，
  既能控制拟合，又能忽略噪声。

---

## Q2. 多输出高斯过程 (MOGP)

### (a) 分离核与克罗内克积

令 $f(x) \in \mathbb{R}^m$，分离核为

$$
K(x,x') = k(x,x') B,
$$

其中 $k$ 是标量核，$B$ 是 $m\times m$ 的半正定矩阵。

#### (i) 克罗内克积表达式

令 $K_X \in \mathbb{R}^{n\times n}$，$[K_X]_{ij}=k(x_i,x_j)$。
则堆叠输出的协方差为：

$$
K = K_X \otimes B.
$$

#### (ii) 结构含义

该结构表示输入相似性和输出相关性可分离建模：
一个核函数度量输入之间的相似性，矩阵 $B$ 度量输出之间的依赖。

#### (iii) $B$ 的解释

- $B_{pp}$：第 $p$ 个输出的自协方差；
- $B_{pq}$：输出 $p$ 与 $q$ 的协方差。

### (b) 观测噪声下的协方差

若噪声满足 $\varepsilon \sim N(0,\sigma^2 I)$，则堆叠观测向量的协方差为：

$$
\operatorname{Cov}(\tilde y) = K_X \otimes B + \sigma^2 I_{nm}.
$$

噪声增加了对角方差，使模型更保守，平滑性降低，
不确定性增加。

### (c) 线性混合协方差 (LMC)

令

$$
f_p(x) = \sum_{r=1}^R w_{pr} u_r(x),
$$

其中 $u_r(x)$ 互相独立，$u_r \sim GP(0,k_r)$。
则

$$
\operatorname{Cov}(f_p(x), f_q(x')) = \sum_{r=1}^R w_{pr} w_{qr} k_r(x,x').
$$

#### (ii) $R=1$ 时特例

当 $R=1$ 时，

$$
\operatorname{Cov}(f_p(x), f_q(x')) = w_{p1} w_{q1} k_1(x,x'),
$$

可写成分离核形式，$B = w w^T$。

#### (iii) 多潜变量的灵活性

$R>1$ 允许不同隐变量使用不同核，
从而表示更复杂的输出相关性结构。

### (d) 缺失输出的自然处理

#### (i) 自然性质

多输出 GP 是联合高斯分布，缺失输出仅意味着在预测时对该输出进行条件推断，
不需插补。

#### (ii) 联合分布

若 $f_{\text{obs}}$ 为已观测输出，$f_{\text{miss}}$ 为缺失输出，则

$$
\begin{pmatrix}
f_{\text{obs}} \\
f_{\text{miss}}
\end{pmatrix} \sim N\left(0,
\begin{pmatrix}
\Sigma_{\text{obs,obs}} & \Sigma_{\text{obs,miss}} \\
\Sigma_{\text{miss,obs}} & \Sigma_{\text{miss,miss}}
\end{pmatrix}
\right).
$$

#### (iii) 条件分布

$$
(f_{\text{miss}} \mid f_{\text{obs}}) \sim N(\Sigma_{\text{miss,obs}} \Sigma_{\text{obs,obs}}^{-1} f_{\text{obs}},\, 
\Sigma_{\text{miss,miss}} - \Sigma_{\text{miss,obs}} \Sigma_{\text{obs,obs}}^{-1} \Sigma_{\text{obs,miss}}).
$$

### (e) 独立 GP 与多输出 GP 对比

#### (i) 独立假设

独立建模假设不同输出条件于输入后不相关。

#### (ii) 多输出 GP 更适合的场景

当多个输出变量之间存在显著相关性或共享结构时，
多输出 GP 能借助跨输出信息提高预测效果。

#### (iii) 借力效应

多输出 GP 的输出协方差使得一个输出的观测能够改善另一个输出的预测，
从而在样本稀缺或噪声大的情况下提高稳定性。

---

## Q3. 核方法回归

### 预处理步骤

针对加州房价数据，应执行：

- 缺失值检查与填补；
- 标准化连续特征；
- 对类别变量做 one-hot 编码；
- 从全量数据中随机采样 2000 个样本；
- 采用 80/20 划分训练/测试集，保持类分布。

### 模型与核选择

建议比较以下模型：

- KRR：适合平滑函数、噪声较小；
- KLAD：对异常值更稳健；
- SVR：通过 $\varepsilon$ 控制敏感性。

建议核函数：

- RBF：适用于平滑、连续关系；
- 多项式：适用于存在多项式交互的关系；
- Matern：可调平滑度，适用于中等复杂度函数。

### 超参数调节

对每个方法使用交叉验证调节：

- KRR 的正则化强度 $\lambda$ 和核宽度；
- KLAD 的核参数和正则化；
- SVR 的 $C$、$\varepsilon$ 和 $\gamma$。

### 比较指标

报告指标包括：

- 训练/测试 MSE；
- 训练/测试 MAE；
- 训练时间；
- 模型对超参数的稳定性。

### 结果与讨论

- KRR 在无离群点时通常表现最好；
- KLAD 对异常点更稳定；
- SVR 的 $\varepsilon$ 可以让中等误差忽略为噪声，
  达到更稳健的拟合。

### 讨论问题的回答方向

- 最佳模型应综合训练误差、泛化性能与计算成本；
- 平方损失对离群点敏感，绝对损失和 SVR 更鲁棒；
- 核方法通常较线性模型准确但计算成本更高。

---

## 总结

本笔记沿用 Worksheet 风格，包含清晰的问题划分、公式推导、
子题结论与直观解释，适合作为 assignment 答案的 Markdown 版本。
