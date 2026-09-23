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

因此条件熵可理解为：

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
