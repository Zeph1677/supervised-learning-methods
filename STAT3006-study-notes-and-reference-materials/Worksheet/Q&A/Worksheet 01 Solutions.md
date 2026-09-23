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

| | 依概率收敛 (Convergence in Probability) | 几乎必然收敛 (Almost Sure Convergence) |
|---|---|---|
| **定义** | $\forall \varepsilon > 0,\ P(\|\bar{x}_n - \mu\| > \varepsilon) \to 0$ | $P\!\left(\lim_{n\to\infty} \bar{x}_n = \mu\right) = 1$ |
| **关注点** | 每个固定 $n$ 时偏差的概率 | 整条序列路径的行为 |
| **强度** | 较弱 | 较强（蕴含依概率收敛） |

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

| 层面 | 朴素循环 (Naive Loop) | 向量化 (Vectorized) |
|---|---|---|
| **Python 开销** | 每次迭代均有字节码解释、类型检查等 Python 开销 | 仅调用一次高效的 C/Fortran 底层函数 |
| **SIMD 指令** | 无法利用 CPU 的 AVX/SSE 向量指令集 | NumPy/BLAS 自动使用 SIMD，单条指令处理多个数据 |
| **缓存局部性** | 逐行访问内存，缓存命中率低 | 连续内存访问，充分利用 CPU 缓存 |
| **BLAS 优化** | 手写循环，无法利用 BLAS 矩阵运算库 | `X @ q`、`np.sum` 等操作由高度优化的 BLAS 例程执行 |
| **并行性** | 单线程逐元素计算 | 可自动利用多核 CPU 并行计算 |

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

| 方法 | 耗时（约） |
|---|---|
| 朴素循环 | ~5–10 s |
| 向量化 | ~0.05–0.2 s |
| 加速比 | ~30–100× |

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
