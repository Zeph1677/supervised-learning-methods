# STAT3006/7305 - All Worksheet Solutions

---

## Worksheet 01 Solutions

# STAT3006/7305 — Worksheet 01 解答笔记

---

## Q1. 向量范数 (Vector Norms)

### (a) 证明 $\|x\|_2 \leq \|x\|_1$，对任意 $x \in \mathbb{R}^d$

**证明：**

注意到

$$
\|x\|_1^2 = \left(\sum_{i=1}^{d} |x_i|\right)^2 = \sum_{i=1}^{d} |x_i|^2 + 2\sum_{i < j} |x_i||x_j|
$$

由于所有交叉项 $2|x_i||x_j| \geq 0$，因此

$$
\|x\|_1^2 \geq \sum_{i=1}^{d} |x_i|^2 = \|x\|_2^2
$$

两边开根号（均为非负数）得

$$
\boxed{\|x\|_2 \leq \|x\|_1}
$$

$\square$

---

### (b) 证明 $\|x\|_\infty = \lim_{p \to \infty} \|x\|_p$

**证明：**

设 $M = \|x\|_\infty = \max_i |x_i|$。

**下界：** 由于 $M^p \leq \sum_{i=1}^d |x_i|^p$，对两边取 $1/p$ 次方得

$$
M \leq \left(\sum_{i=1}^d |x_i|^p\right)^{1/p} = \|x\|_p
$$

**上界：** 由于每个 $|x_i| \leq M$，

$$
\|x\|_p = \left(\sum_{i=1}^d |x_i|^p\right)^{1/p} \leq \left(d \cdot M^p\right)^{1/p} = d^{1/p} \cdot M
$$

综合两个方向，得到夹逼不等式

$$
M \leq \|x\|_p \leq d^{1/p} \cdot M
$$

当 $p \to \infty$ 时，$d^{1/p} \to 1$（因为 $\ln(d^{1/p}) = \frac{\ln d}{p} \to 0$）。

由夹逼定理（Squeeze Theorem）：

$$
\boxed{\lim_{p \to \infty} \|x\|_p = M = \|x\|_\infty}
$$

$\square$

---

## Q2. 大数定律 (Law of Large Numbers)

设 $x_1, x_2, \ldots$ 为 IID 随机变量，$\mathbb{E}[x_i] = \mu$，$\text{Var}(x_i) = \sigma^2 < \infty$，样本均值定义为

$$
\bar{x}_n = \frac{1}{n} \sum_{i=1}^n x_i
$$

---

### (a) 证明 $\mathbb{E}[\bar{x}_n] = \mu$ 和 $\text{Var}(\bar{x}_n) = \sigma^2 / n$

**期望：**

$$
\mathbb{E}[\bar{x}_n] = \mathbb{E}\left[\frac{1}{n}\sum_{i=1}^n x_i\right] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[x_i] = \frac{1}{n} \cdot n\mu = \boxed{\mu}
$$

**方差：** 由于 $x_i$ 相互独立，

$$
\text{Var}(\bar{x}_n) = \text{Var}\left(\frac{1}{n}\sum_{i=1}^n x_i\right) = \frac{1}{n^2}\sum_{i=1}^n \text{Var}(x_i) = \frac{1}{n^2} \cdot n\sigma^2 = \boxed{\frac{\sigma^2}{n}}
$$

$\square$

---

### (b) 利用 Chebyshev 不等式证明弱大数定律：$P(|\bar{x}_n - \mu| > \varepsilon) \to 0$

**Chebyshev 不等式**（对有限方差随机变量 $y$）：

$$
P(|y - \mathbb{E}[y]| > \varepsilon) \leq \frac{\text{Var}(y)}{\varepsilon^2}
$$

**证明：**

令 $y = \bar{x}_n$。由 (a) 知 $\mathbb{E}[\bar{x}_n] = \mu$，$\text{Var}(\bar{x}_n) = \sigma^2/n$。代入 Chebyshev 不等式：

$$
0 \leq P(|\bar{x}_n - \mu| > \varepsilon) \leq \frac{\text{Var}(\bar{x}_n)}{\varepsilon^2} = \frac{\sigma^2}{n\varepsilon^2}
$$

当 $n \to \infty$ 时，右侧 $\frac{\sigma^2}{n\varepsilon^2} \to 0$。

由夹逼定理：

$$
\boxed{P(|\bar{x}_n - \mu| > \varepsilon) \to 0 \quad \text{as } n \to \infty}
$$

即 $\bar{x}_n \xrightarrow{P} \mu$。$\square$

---

### (c) 依概率收敛与几乎必然收敛的直觉区别

|                  | 依概率收敛 (Convergence in Probability)                                  | 几乎必然收敛 (Almost Sure Convergence)                    |
| ---------------- | ------------------------------------------------------------------------ | --------------------------------------------------------- |
| **定义**   | $\forall \varepsilon > 0,\ P(\|\bar{x}_n - \mu\| > \varepsilon) \to 0$ | $P\!\left(\lim_{n\to\infty} \bar{x}_n = \mu\right) = 1$ |
| **关注点** | 每个固定$n$ 时偏差的概率                                               | 整条序列路径的行为                                        |
| **强度**   | 较弱                                                                     | 较强（蕴含依概率收敛）                                    |

**直觉解释：**

- **依概率收敛**：对于足够大的 $n$，$\bar{x}_n$ *偏离* $\mu$ 超过 $\varepsilon$ 的概率变得很小。但这允许 $\bar{x}_n$ 偶尔"跳"回到远离 $\mu$ 的位置，只要这类事件越来越罕见。
- **几乎必然收敛**：以概率 1，整个序列 $\bar{x}_1, \bar{x}_2, \ldots$ 最终会**永远**停在 $\mu$ 附近，不会反复"逃离"。

> 类比：依概率收敛像说"明天下雨的概率趋于 0"，而几乎必然收敛像说"从某天起永远不再下雨（概率为 1）"。

---

## Q3. 计算效率与向量化 (Computational Efficiency and Vectorization)

设查询向量 $q \in \mathbb{R}^d$，训练集 $\{x_i\}_{i=1}^n \subset \mathbb{R}^d$，数据矩阵 $X \in \mathbb{R}^{n \times d}$（第 $i$ 行为 $x_i^\top$）。

---

### (a) 向量化表达：用矩阵运算表示所有 $n$ 个平方距离

利用代数展开：

$$
\|x_i - q\|_2^2 = x_i^\top x_i - 2x_i^\top q + q^\top q
$$

对所有 $i = 1, \ldots, n$ 同时计算，得向量 $\mathbf{d}^2 \in \mathbb{R}^n$：

$$
\mathbf{d}^2 = \underbrace{\text{diag}(XX^\top)}_{\text{各行范数的平方}} - 2\underbrace{Xq}_{n \times 1} + \underbrace{\|q\|_2^2}_{标量} \cdot \mathbf{1}_n
$$

其中 $\text{diag}(XX^\top)$ 表示 $XX^\top$ 的对角元素构成的向量，等价于各行的逐元素平方和：

$$
\left[\text{diag}(XX^\top)\right]_i = \sum_{j=1}^d X_{ij}^2 = \|x_i\|_2^2
$$

**NumPy 实现：**

```python
row_norms_sq = np.sum(X**2, axis=1)   # shape (n,)
cross_term   = X @ q                   # shape (n,)
q_norm_sq    = q @ q                   # scalar
d_sq         = row_norms_sq - 2 * cross_term + q_norm_sq
```

---

### (b) 向量化方法相对于朴素循环的优势

| 层面                  | 朴素循环 (Naive Loop)                          | 向量化 (Vectorized)                                    |
| --------------------- | ---------------------------------------------- | ------------------------------------------------------ |
| **Python 开销** | 每次迭代均有字节码解释、类型检查等 Python 开销 | 仅调用一次高效的 C/Fortran 底层函数                    |
| **SIMD 指令**   | 无法利用 CPU 的 AVX/SSE 向量指令集             | NumPy/BLAS 自动使用 SIMD，单条指令处理多个数据         |
| **缓存局部性**  | 逐行访问内存，缓存命中率低                     | 连续内存访问，充分利用 CPU 缓存                        |
| **BLAS 优化**   | 手写循环，无法利用 BLAS 矩阵运算库             | `X @ q`、`np.sum` 等操作由高度优化的 BLAS 例程执行 |
| **并行性**      | 单线程逐元素计算                               | 可自动利用多核 CPU 并行计算                            |

**核心原因**：向量化将"控制流"从慢速的 Python 解释器转移到了快速的编译型底层库，使得每个算术操作的实际执行成本大幅下降。

---

## Q4. 编程基准测试 (Programming Benchmarking)

**实验设置：** $n = 1{,}000{,}000$，$d = 10$

```python
import numpy as np
import time

def benchmark():
    X = np.random.randn(1_000_000, 10)
    q = np.random.randn(10)

    # 方法 A：朴素循环
    t0 = time.time()
    d_loop = np.array([np.linalg.norm(row - q) for row in X])
    t_loop = time.time() - t0
    print(f"Loop Time:        {t_loop:.4f}s")

    # 方法 B：向量化
    t0 = time.time()
    row_norms_sq = np.sum(X**2, axis=1)
    q_norm_sq    = q @ q
    d_vec = np.sqrt(row_norms_sq - 2 * (X @ q) + q_norm_sq)
    t_vec = time.time() - t0
    print(f"Vectorized Time:  {t_vec:.4f}s")
    print(f"Speedup:          {t_loop / t_vec:.1f}x")

benchmark()
```

**预期结果（参考数量级）：**

| 方法     | 耗时（约）   |
| -------- | ------------ |
| 朴素循环 | ~5–10 s     |
| 向量化   | ~0.05–0.2 s |
| 加速比   | ~30–100×   |

> 实际结果因硬件而异，但向量化方法通常比朴素循环快约 **两个数量级**。

---

## 附录：大数定律总结

### A.1 弱大数定律 (WLLN)

$$
\bar{x}_n \xrightarrow{P} \mu \quad \text{即} \quad \forall \varepsilon > 0,\ P(|\bar{x}_n - \mu| > \varepsilon) \to 0
$$

**解读**：样本量越大，样本均值与真实均值任意接近的概率越高。

### A.2 强大数定律 (SLLN)

$$
\bar{x}_n \xrightarrow{\text{a.s.}} \mu \quad \text{即} \quad P\!\left(\lim_{n\to\infty} \bar{x}_n = \mu\right) = 1
$$

**解读**：以概率 1，整条均值序列在极限处收敛到真实均值。

### WLLN vs SLLN 比较

- **WLLN**（弱）：对每个 $n$，偏差 $|\bar{x}_n - \mu| > \varepsilon$ 发生的概率变得稀少。
- **SLLN**（强）：以概率 1，序列最终**永久驻留**在 $\mu$ 附近，不会反复逃离。
- **逻辑关系**：SLLN $\Rightarrow$ WLLN（强蕴含弱），反之不成立。

---

## Worksheet 02 Solutions

# STAT3006/7305 — Worksheet 02 解答笔记

---

## Q1. 偏差–方差分解 (Bias–Variance Decomposition)

### (a) 证明 $\mathbb{E}[(h - h^*)^2] = \text{Var}(h) + (\mathbb{E}[h] - h^*)^2$

**证明：**

令 $b = \mathbb{E}[h] - h^*$（偏差），对被减量加减 $\mathbb{E}[h]$：

$$
(h - h^*)^2 = \bigl((h - \mathbb{E}[h]) + (\mathbb{E}[h] - h^*)\bigr)^2
= (h - \mathbb{E}[h])^2 + 2(h - \mathbb{E}[h])b + b^2
$$

取期望：

$$
\mathbb{E}[(h - h^*)^2]
= \mathbb{E}[(h - \mathbb{E}[h])^2] + 2b\underbrace{\mathbb{E}[h - \mathbb{E}[h]]}_{=\,0} + b^2
$$

$$
\boxed{\mathbb{E}[(h - h^*)^2] = \underbrace{\text{Var}(h)}_{\text{方差}} + \underbrace{(\mathbb{E}[h] - h^*)^2}_{\text{偏差}^2}}
$$

$\square$

---

### (b) 证明回归树的条件偏差–方差分解（方程 (1)）

**目标：** 证明

$$
\mathbb{E}\!\left[\bigl(f^{(n)}(x_0) - f^*(x_0)\bigr)^2\right]
= \mathbb{E}\!\left[\text{Var}\!\left(f^{(n)}(x_0)\mid R^{(n)}(x_0)\right)\right]
+ \mathbb{E}\!\left[\bigl(\mathbb{E}[f^{(n)}(x_0)\mid R^{(n)}(x_0)] - f^*(x_0)\bigr)^2\right]
$$

**证明：**

令 $h \triangleq f^{(n)}(x_0)$，$h^* \triangleq f^*(x_0)$（常数），$R \triangleq R^{(n)}(x_0)$（随机区域）。

**第一步：** 应用**全期望定律**（Law of Total Expectation）：

$$
\mathbb{E}[(h - h^*)^2] = \mathbb{E}\!\left[\mathbb{E}[(h - h^*)^2 \mid R]\right]
$$

**第二步：** 对内层条件期望 $\mathbb{E}[(h-h^*)^2 \mid R]$ 应用 (a) 中的偏差–方差分解（以 $R$ 为条件，$h^*$ 仍为常数）：

$$
\mathbb{E}[(h - h^*)^2 \mid R] = \text{Var}(h \mid R) + \bigl(\mathbb{E}[h \mid R] - h^*\bigr)^2
$$

**第三步：** 代入第一步，取外层期望：

$$
\mathbb{E}[(h - h^*)^2]
= \mathbb{E}\!\left[\text{Var}(h \mid R)\right] + \mathbb{E}\!\left[\bigl(\mathbb{E}[h \mid R] - h^*\bigr)^2\right]
$$

这正是方程 (1)。$\square$

> **注：** 另一种推导路径是先用**全方差定律**（Law of Total Variance）展开 $\text{Var}(h)$：
>
> $$
> \text{Var}(h) = \mathbb{E}[\text{Var}(h\mid R)] + \text{Var}(\mathbb{E}[h\mid R])
> $$
>
> 再结合 (a) 以及 $\text{Var}(\mathbb{E}[h\mid R]) + (\mathbb{E}[h]-h^*)^2 = \mathbb{E}[(\mathbb{E}[h\mid R]-h^*)^2]$，同样可得结论。

---

**直觉解释**

| 项                                            | 含义                                                                                                                       |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| $\mathbb{E}[\text{Var}(h\mid R)]$           | **条件方差的期望**：在给定叶节点 $R$ 之后，估计量仍因训练数据的随机性而波动。这是**方差项**。                |
| $\mathbb{E}[(\mathbb{E}[h\mid R] - h^*)^2]$ | **条件均值的偏差平方的期望**：即使固定了叶节点，用叶内均值估计 $f^*(x_0)$ 仍可能有系统误差。这是**偏差项**。 |

---

## Q2. 决策树中的熵与信息增益 (Entropy and Information Gain)

### (a) 熵与条件熵的定义

**熵（节点纯度度量）：**

设数据集 $D$ 包含 $C$ 个类别，第 $c$ 类的比例为 $p_c = |D_c|/|D|$，则 $D$ 的熵定义为

$$
H(D) = -\sum_{c=1}^{C} p_c \log_2 p_c
\qquad (\text{约定 } 0\log_2 0 = 0)
$$

- 这里 $|D|$ 是节点总样本数，$|D_c|$ 是第 $c$ 类样本数，$p_c$ 是该类在节点中的经验概率。
- 计算流程可写成三步：
  1. 先算各类比例 $p_1,\ldots,p_C$；
  2. 逐类计算 $-p_c\log_2 p_c$；
  3. 把所有类别的结果相加得到 $H(D)$。
- $H(D) = 0$：节点完全纯净（只有一个类，其他类概率为 0）。
- $H(D)$ 越大：类别越混杂，不确定性越高；二分类时最大值为 1 bit（当两类各占 0.5）。

**条件熵（分裂后的加权不纯度）：**

将 $D$ 按某特征阈值分成左子集 $D_L$ 和右子集 $D_R$，条件熵为

$$
H(y \mid s) = \frac{|D_L|}{|D|} H(D_L) + \frac{|D_R|}{|D|} H(D_R)
$$

更一般地，若一次分裂产生多个子节点 $D_1,\ldots,D_K$，则

$$
H(y\mid s) = \sum_{k=1}^{K} \frac{|D_k|}{|D|} H(D_k)
$$

其中权重 $\frac{|D_k|}{|D|}$ 就是样本落入第 $k$ 个子节点的概率（经验频率）。

1. 因此条件熵可理解为：

- 先随机抽一个样本；
- 它会以不同概率落入不同子节点；
- 在对应子节点上还剩多少类别不确定性；
- 再对这些不确定性做概率加权平均。

所以，$H(y\mid s)$ 就是分裂后的**预期剩余不纯度**。

---

### (b) 证明信息增益公式，并解释等价性

**信息增益定义：**

$$
IG = H(\text{parent}) - H(y \mid s)
= \text{Entropy(parent)} - \sum_{\text{child}} \frac{|R_{\text{child}}|}{|R_{\text{parent}}|} \text{Entropy(child)}
$$

**推导：**

直接展开条件熵的定义（对二叉分裂）：

$$
H(y \mid s) = \frac{|D_L|}{|D|} H(D_L) + \frac{|D_R|}{|D|} H(D_R)
= \sum_{\text{child} \in \{L, R\}} \frac{|R_{\text{child}}|}{|R_{\text{parent}}|} \text{Entropy(child)}
$$

代入 $IG = H(\text{parent}) - H(y\mid s)$ 即得上式。$\square$

**为何最大化 IG 等价于最小化加权后分裂熵？**

由于 $H(\text{parent})$ 是**固定常数**（在某个节点处，分裂之前父节点的熵已确定），因此

$$
\max_s IG = \max_s \bigl[H(\text{parent}) - H(y\mid s)\bigr]
\iff \min_s H(y \mid s)
$$

二者等价。决策树算法通过最大化信息增益，本质上是在所有候选分裂中选取使子节点最纯净（加权熵最小）的那个。

---

### (c) 数值计算例子

**问题设置：**

| 节点    | 正例 (Positive) | 负例 (Negative) | 总计 |
| ------- | --------------- | --------------- | ---- |
| 父节点  | 6               | 4               | 10   |
| $D_L$ | 4               | 1               | 5    |
| $D_R$ | 2               | 3               | 5    |

---

#### (i) 父节点的熵

$$
p_+ = \frac{6}{10} = 0.6, \quad p_- = \frac{4}{10} = 0.4
$$

$$
H(\text{parent}) = -(0.6\log_2 0.6 + 0.4\log_2 0.4)
$$

$$
= -(0.6 \times (-0.7370) + 0.4 \times (-1.3219))
= -(-0.4422 - 0.5288)
$$

$$
\boxed{H(\text{parent}) \approx 0.9710 \text{ bits}}
$$

---

#### (ii) 各子节点的熵

**左子节点 $D_L$**（4 正, 1 负，共 5）：

$$
p_+ = \frac{4}{5} = 0.8, \quad p_- = \frac{1}{5} = 0.2
$$

$$
H(D_L) = -(0.8\log_2 0.8 + 0.2\log_2 0.2)
= -(0.8 \times (-0.3219) + 0.2 \times (-2.3219))
$$

$$
= -(-0.2575 - 0.4644) = \boxed{0.7219 \text{ bits}}
$$

**右子节点 $D_R$**（2 正, 3 负，共 5）：

$$
p_+ = \frac{2}{5} = 0.4, \quad p_- = \frac{3}{5} = 0.6
$$

$$
H(D_R) = -(0.4\log_2 0.4 + 0.6\log_2 0.6)
= -(0.4 \times (-1.3219) + 0.6 \times (-0.7370))
$$

$$
= -(-0.5288 - 0.4422) = \boxed{0.9710 \text{ bits}}
$$

---

#### (iii) 条件熵（分裂后加权平均熵）

$$
H(y \mid s) = \frac{|D_L|}{|D|} H(D_L) + \frac{|D_R|}{|D|} H(D_R)
= \frac{5}{10} \times 0.7219 + \frac{5}{10} \times 0.9710
$$

$$
= 0.3610 + 0.4855 = \boxed{0.8464 \text{ bits}}
$$

---

#### (iv) 信息增益

$$
IG = H(\text{parent}) - H(y \mid s) = 0.9710 - 0.8464 = \boxed{0.1246 \text{ bits}}
$$

---

#### 结果解读

| 量                   | 值                                            |
| -------------------- | --------------------------------------------- |
| $H(\text{parent})$ | 0.9710 bits（接近最大值 1 bit，类别较混杂）   |
| $H(D_L)$           | 0.7219 bits（$D_L$ 较纯净，正例占 80%）     |
| $H(D_R)$           | 0.9710 bits（$D_R$ 仍很混杂，与父节点相当） |
| $H(y\mid s)$       | 0.8464 bits                                   |
| $IG$               | **0.1246 bits（正值，分裂有效）**       |

- 信息增益为正，说明此分裂**确实降低了不确定性**。
- $D_L$（4正+1负）比父节点更纯，贡献了大部分增益。
- $D_R$（2正+3负）与父节点同样混杂（熵不变），是增益有限的原因。
- 0.1246 bits 约占父节点熵的 $12.8\%$，属于**较小的信息增益**，实际应用中可能会寻找更优的分裂特征或阈值。

---

## 附录：关键公式速查

### A. 全期望定律 & 全方差定律

$$
\mathbb{E}[X] = \mathbb{E}[\mathbb{E}[X \mid Y]]
$$

$$
\text{Var}(X) = \mathbb{E}[\text{Var}(X \mid Y)] + \text{Var}(\mathbb{E}[X \mid Y])
$$

### B. 熵与信息增益汇总

| 概念       | 公式                                                                                                    |
| ---------- | ------------------------------------------------------------------------------------------------------- |
| 节点熵     | $H(D) = -\sum_c p_c \log_2 p_c$                                                                       |
| 条件熵     | $H(y\mid s) = \sum_{\text{child}} \frac{\|R_{\text{child}}\|}{\|R_{\text{parent}}\|} H(\text{child})$ |
| 信息增益   | $IG = H(\text{parent}) - H(y\mid s)$                                                                  |
| 决策树准则 | $\arg\max_s IG \iff \arg\min_s H(y\mid s)$                                                            |

---

## Worksheet 03 Solutions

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

---

## Worksheet 04 Solutions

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

---

## Worksheet 05 Solutions

# STAT3006/7305 — Worksheet 05 解答笔记

---

## Q1. Random Forests: Splitting Bias and Feature Subsampling

设随机森林回归器为

$$
f_{RF}(x)=\frac{1}{B}\sum_{b=1}^B f^{(b)}(x),
$$

每棵树 fully grown，且每次分裂仅从 $q$ 个随机特征中挑最佳分裂。

### (a) 为什么 bagging 会低估/低使用弱但相关特征 $x_j$

若 $x_j$ 只“弱预测”但与强特征 $x_k$ 高相关，单棵树的贪心分裂通常会优先选 $x_k$：

1. 每次节点分裂只看即时 impurity reduction，强特征更容易赢。
2. 一旦上层已用 $x_k$ 切分，$x_j$ 的增量信息变小（冗余），后续更难被选。
3. bagging 只对子样本重采样，不改变“候选特征全集”，所以这种偏好会在多数树里重复出现。

结果是：$x_j$ 在 bagging 树中的 split frequency 偏低，重要性被低估。

---

### (b) 运行 WS.ipynb 的观察结论（应写在报告里）

按照 notebook 的典型现象可写：

1. 在 bagging（等价于 $q=p$）下，强相关的主导特征被频繁选为顶层 split。
2. 弱但相关特征被使用频率明显更低。
3. 模型预测可不错，但变量使用结构呈“强特征垄断”。

如果你 notebook 输出了具体频率或重要性数值，建议把数值补在以上三点后面。

---

### (c) 随机森林的 feature subsampling 如何缓解 (a)

在每个节点只随机暴露 $q<p$ 个特征：

1. 有时强特征 $x_k$ 不在候选集合中，弱相关特征 $x_j$ 获得被选机会。
2. 各树分裂结构更去相关，减少“同一强特征反复统治”。
3. 森林平均后方差下降，且变量探索更充分。

因此 subsampling 同时改善了“变量使用偏置”和“树间相关性”。

---

### (d) 极端小 $q$（如 $q=1$）下的偏差-方差权衡

当 $q=1$：每次节点几乎“盲抽”一个特征分裂。

1. 偏差通常上升：很多节点无法使用真正有信息的特征，单树更弱。
2. 方差下降：树与树差异极大、相关性低，集成平均更稳定。
3. 总体测试误差不一定最优：
   在强稀疏信号任务里，偏差上升可能主导，性能变差；
   在高噪声/高相关任务里，方差下降可能有益。

---

### (e) q.ipynb：两个 regime 下 q 的影响

#### Regime A (Sparse Strong Signal)

$$
f_A(x)=\sin(x_0)+0.5x_1
$$

仅少数特征有强信号。典型现象：

1. $q$ 太小时，很多节点看不到关键特征 $x_0,x_1$，偏差明显上升。
2. 中等偏大的 $q$ 往往最好：兼顾可见强特征与树去相关。
3. $q\to p$ 时接近 bagging，偏差低但树相关更高，方差回升。

#### Regime B (Dense Weak Signal)

$$
f_B(x)=\frac{1}{10}\sum_{j=0}^9 \sin(x_j)
$$

较多特征贡献弱信号。典型现象：

1. 小到中等 $q$ 往往仍可捕捉信号且保持去相关，表现稳定。
2. 与 Sparse 强信号相比，Dense 弱信号对极小 $q$ 的敏感性通常更低。
3. 过大 $q$ 仍会使树相关升高，集成收益递减。

结论：最优 $q$ 与“信号稀疏度”相关。稀疏强信号更需要较大 $q$ 保证命中；密集弱信号可用较小 $q$ 获得更好去相关。

---

### (f) B.ipynb：树数量 B 对 bias/variance/性能影响

典型规律：

1. 增加 $B$ 几乎不改变偏差（单树建模能力不变）。
2. 增加 $B$ 会降低集成方差，预测更稳定。
3. 测试误差通常先明显下降后趋于平台（diminishing returns）。
4. 当 $B$ 足够大后，再增大主要增加计算成本，性能提升很小。

可在报告中写成一句话：

“$B$ 主要控制方差与稳定性，而不是偏差；实践中选择使 OOB/验证误差趋稳的最小 $B$ 即可。”

---

## 小结

1. $q$ 控制“每次分裂的随机化强度”，主导偏差-方差权衡与树间相关性。
2. $B$ 控制“平均化程度”，主要降低方差、提升稳定性。
3. 稀疏强信号与密集弱信号场景下，最优 $q$ 的位置会不同。

---

## Worksheet 06 Solutions

# STAT3006/7305 — Worksheet 06 解答笔记

---

## Q1. Real AdaBoost

设标签 $y_i\in\{-1,+1\}$，加法模型

$$
h^{(B)}(x)=\sum_{b=1}^B f^{(b)}(x),
$$

指数损失

$$
L(h)=\sum_{i=1}^n \exp\bigl(-y_i h(x_i)\bigr).
$$

---

### (a) 推导“加一轮弱学习器”后的加权指数损失形式

第 $b$ 轮更新

$$
h^{(b)}(x)=h^{(b-1)}(x)+f(x).
$$

则目标为

$$
L\bigl(h^{(b)}\bigr)=\sum_{i=1}^n \exp\bigl(-y_i(h^{(b-1)}(x_i)+f(x_i))\bigr)
$$

$$
=\sum_{i=1}^n \underbrace{\exp\bigl(-y_i h^{(b-1)}(x_i)\bigr)}_{w_i^{(b)}}\exp\bigl(-y_i f(x_i)\bigr).
$$

因此等价于

$$
\boxed{\min_f\sum_{i=1}^n w_i^{(b)}\exp\bigl(-y_i f(x_i)\bigr)},
\quad
\boxed{w_i^{(b)}=\exp\bigl(-y_i h^{(b-1)}(x_i)\bigr)}.
$$

---

### (b) 树弱学习器下最优叶子值 $\gamma_j$

设第 $b$ 轮树输出

$$
f^{(b)}(x)=\gamma_j,\quad x\in R_j,\ j=1,\dots,J.
$$

固定某叶 $R_j$，其贡献目标为

$$
\phi_j(\gamma_j)=\sum_{i\in R_j} w_i^{(b)}\exp(-y_i\gamma_j)
= A_j e^{-\gamma_j}+B_j e^{\gamma_j},
$$

其中

$$
A_j=\sum_{i\in R_j,\,y_i=+1} w_i^{(b)},
\qquad
B_j=\sum_{i\in R_j,\,y_i=-1} w_i^{(b)}.
$$

对 $\gamma_j$ 求导并令零：

$$
\phi_j'(\gamma_j)= -A_j e^{-\gamma_j}+B_j e^{\gamma_j}=0
\Rightarrow e^{2\gamma_j}=\frac{A_j}{B_j}.
$$

所以

$$
\boxed{\gamma_j=\frac12\log\frac{\sum_{i\in R_j,\,y_i=1} w_i^{(b)}}{\sum_{i\in R_j,\,y_i=-1} w_i^{(b)}}}.
$$

---

### (c) 标准 boosting 里的步长 $\alpha^{(b)}$ 在 Real AdaBoost 中体现在哪里

标准写法：

$$
h^{(b)}(x)=h^{(b-1)}(x)+\alpha^{(b)}f^{(b)}(x).
$$

Real AdaBoost 中叶值 $\gamma_j$ 是通过优化直接得到的“实值置信度”，因此步长被吸收到弱学习器输出幅度中；也可通过 shrinkage 参数 $\nu$ 显式写成

$$
h^{(b)}(x)=h^{(b-1)}(x)+\nu f^{(b)}(x).
$$

本题设定 $\nu=1$。

---

### (d) 为什么 Real AdaBoost 比 Discrete AdaBoost 更灵活

1. 输出是实值置信度，不仅给方向（正/负），还给强度。
2. 叶节点可对不同区域给不同幅度更新，表达能力更强。
3. 对“接近边界”和“远离边界”的样本可施加不同力度，优化更细粒度。

Discrete AdaBoost 的弱学习器通常只给 $\pm 1$，信息更粗。

---

### (e) 轮数 $B$ 的隐式正则化作用与泛化

典型结论可写为：

1. $B$ 小：欠拟合，训练误差与测试误差都较高。
2. $B$ 中等：边际分布改善，测试性能通常最好。
3. $B$ 过大：可能开始拟合噪声，测试误差上升或进入平台。
4. 因此 $B$ 是一种“早停式隐式正则化”超参数，应通过验证集/交叉验证选择。

若 notebook 里有具体曲线，请在报告中附上“最佳 $B$ 的数值位置”与对应测试指标。

---

## 小结

1. Real AdaBoost 每轮本质是在当前样本权重下最小化加权指数损失。
2. 最优叶值是加权正负样本比值的对数半值。
3. 轮数 $B$ 控制模型复杂度与泛化表现，需用验证策略调参。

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
