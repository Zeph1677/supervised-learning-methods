# Worksheet Topics — 中文直白教你学会（Week 1–7）

下面把每周的知识点用最直白的中文讲清楚，包含必要的公式、证明要点和实践提示。

## Week 1：向量范数、概率大数定律、向量化与基准测试

1) 向量范数（直观与定义）

- p范数：对于向量 $x=(x_1,\dots,x_d)$，

  $$
  \|x\|_p = \left(\sum_{i=1}^d |x_i|^p\right)^{1/p}
  $$

  这是把每个分量绝对值的 $p$ 次幂求和后开 $p$ 次方根。

  $$


  $$
- 特例：2范数（欧氏范数）

  $$
  \|x\|_2 = \left(\sum_{i=1}^d x_i^2\right)^{1/2},
  $$

  ∞范数（最大范数）

  $$
  \|x\|_\infty = \max_{1\le i\le d} |x_i|.
  $$

2) 证明 $\|x\|_2 \le \|x\|_p$（当 $p\ge 2$）——关键思路：归一化比较。

- 令 $A=\|x\|_p$，并定义 $a_i=|x_i|/A$，则 $\sum_{i=1}^d a_i^p=1$ 且 $0\le a_i\le1$。
- 因为 $0\le a_i\le1$ 且 $p\ge2$，有 $a_i^2\le a_i^p$。于是

  $$
  \|x\|_2^2=\sum_{i=1}^d|x_i|^2 = A^2\sum_{i=1}^d a_i^2 \le A^2\sum_{i=1}^d a_i^p = A^2.
  $$
- 取平方根得到

  $$
  \|x\|_2\le A=\|x\|_p.
  $$
- 直观：较大的 $p$ 更强调最大分量，2范数小于等于任意较大的 $p$ 范数。

3) 证明 $\|x\|_\infty = \lim_{p\to\infty} \|x\|_p$

- 令 $M=\max_i |x_i|$，则对任意 $p$ 有

  $$
  M^p \le \sum_{i=1}^d |x_i|^p \le d M^p.
  $$
- 因此

  $$
  M \le \|x\|_p \le d^{1/p} M.
  $$
- 当 $p\to\infty$ 时，$d^{1/p}\to1$，故 $\|x\|_p\to M=\|x\|_\infty$。
- 直观：当 $p$ 越大，最大分量主导范数。

4) 向量化距离计算（实用公式）

- 给定数据矩阵 $X\in\mathbb{R}^{n\times d}$（第 $i$ 行为样本 $x_i^\top$）和查询向量 $q\in\mathbb{R}^d$，单个样本的平方欧氏距离为

  $$
  d_i^2=\|x_i-q\|_2^2 = x_i^\top x_i - 2 x_i^\top q + q^\top q.
  $$
- 对所有样本向量化：令 $v=\mathrm{diag}(XX^\top)$（长度 $n$，第 $i$ 元为 $x_i^\top x_i$），则

  $$
  d^2 = v - 2 X q + (q^\top q)\,\mathbf{1}_n,
  $$

  其中 $\mathbf{1}_n$ 是全 1 向量。
- 这样一次矩阵运算就能得到全部距离，避免 Python 循环，能显著加速（利用 BLAS）。

5) 基准测试建议（实践要点）

- 实验比较：实现（A）纯 Python 循环版，（B）NumPy 向量化版；用 `timeit` 比较 $n=10^6, d=10$ 的运行时间和内存使用。
- 注意：向量化更快但消耗内存，数据太大时需分块（chunking）。

## Week 2：偏差-方差分解与决策树熵/信息增益

1) 偏差-方差分解（直白证明）

- 目标：证明

  $$
  \mathbb{E}[(h-h^*)^2] = \mathrm{Var}(h) + (\mathbb{E}[h]-h^*)^2,
  $$

  其中期望对随机预测器 $h$（例如源于随机训练集或算法中的随机化）。
- 推导：

  \begin{align*}
  \mathbb{E}[(h-h^*)^2] &= \mathbb{E}[(h-\mathbb{E}[h]+\mathbb{E}[h]-h^*)^2]\\
  &= \mathbb{E}[(h-\mathbb{E}[h])^2] + 2\,\mathbb{E}[(h-\mathbb{E}[h])(\mathbb{E}[h]-h^*)] + (\mathbb{E}[h]-h^*)^2\\
  &= \mathrm{Var}(h) + 0 + (\mathbb{E}[h]-h^*)^2.
  \end{align*}
- 结论：总误差 = 方差 + 偏差²。

2) 条件偏差-方差（对随机叶/区域）

- 将“先对区域条件化”并使用全期望与全方差定律，可以把由训练集导致的区域随机性分离出来。

3) 决策树的熵与信息增益

- 节点熵（二分类）：若正类概率为 $p$，则

  $$
  H(p) = -p\log p - (1-p)\log(1-p).
  $$
- 信息增益：若 parent 被分为若干 child，信息增益为

  $$
  \mathrm{IG} = H(\mathrm{parent}) - \sum_{\mathrm{child}}\frac{|\mathrm{child}|}{|\mathrm{parent}|} H(\mathrm{child}).
  $$
- 直观：信息增益衡量分裂后平均不确定性减少的量。

4) 例题（快速计算）

- 父节点：6 正 4 负，$p=0.6$，

  $$
  H_{\mathrm{parent}} = -0.6\log 0.6 - 0.4\log 0.4.
  $$
- 子节点按题目分别计算并带权求和，然后 $\mathrm{IG}=H_{\mathrm{parent}}-H_{\mathrm{conditional}}$。

## Week 3：贝叶斯线性回归、逻辑回归梯度、泊松回归

1) 贝叶斯线性回归（核心思路）

- 模型：

  $$
  y = X\theta + \varepsilon, \quad \varepsilon\sim\mathcal{N}(0,\sigma^2 I).
  $$
- 先验：

  $$
  \theta\mid\sigma^2\sim\mathcal{N}(\mu_0,\sigma^2\Sigma_0), \quad \sigma^2\sim \mathrm{Inv\text{-}Gamma}(\alpha_0,\beta_0).
  $$
- 共轭性保证后验形式可解析写出：$\theta|\sigma^2,y$ 仍服从正态，$\sigma^2|y$ 仍为逆伽马。

2) 似然与先验（写法）

- 似然（去常数项）:

  $$
  p(y\mid X,\theta,\sigma^2) \propto (\sigma^2)^{-n/2}\exp\left(-\frac{1}{2\sigma^2}\|y-X\theta\|^2\right).
  $$

3) 逻辑回归梯度（演算要点）

- sigmoid: $\sigma(z)=1/(1+e^{-z})$，其导数为

  $$
  \sigma'(z)=\sigma(z)(1-\sigma(z)).
  $$
- 交叉熵损失：

  $$
  L(\theta) = -\sum_i \big[y_i\log\sigma(x_i^\top\theta) + (1-y_i)\log(1-\sigma(x_i^\top\theta))\big].
  $$
- 梯度（矩阵形式）：

  $$
  \nabla L(\theta)=X^\top(\sigma(X\theta)-y).
  $$

4) 泊松回归实践

- 模型：$y_i\sim\mathrm{Pois}(\lambda_i)$，$\lambda_i=\exp(x_i^\top\theta)$。负对数似然（去常数）为

  $$
  -\sum_i\big(y_i x_i^\top\theta - e^{x_i^\top\theta}\big).
  $$
- 解释系数：系数表示对 $\log$ 期望计数的影响；预测时用 $\hat\lambda=\exp(x^\top\hat\theta)$。

## Week 4：基于似然的损失、异方差模型与分类贝叶斯最优预测

1) 负对数似然（NLL）与经验风险

- 对于参数化条件分布 $p(y\mid x;\theta)$，定义损失

  $$
  \ell(y,x;\theta) = -\log p(y\mid x;\theta),
  $$

  经验风险为 $L(\theta)=(1/n)\sum_i \ell(y_i,x_i;\theta)$。最小化经验风险等价于极大似然。

2) 异方差高斯模型的 NLL（要点）

- 若 $p(y\mid x;\theta)=\mathcal{N}(f(x;\theta),\sigma^2(x;\theta))$，则（去常数）

  $$
  \frac{1}{2}\sum_i\Big[\log\sigma^2(x_i;\theta) + \frac{(y_i-f(x_i;\theta))^2}{\sigma^2(x_i;\theta)}\Big].
  $$
- 解释：$\sigma^2$ 大时，平方误差被放大分母削弱，但 log 项会惩罚过大的不确定性。

3) 分类的贝叶斯最优预测（交叉熵）

- 对固定 $x$，令真实条件分布为 $p^*(y\mid x)$，交叉熵期望 $\mathbb{E}[-\log t_y]$ 在概率向量 $t$ 上最小时，$t=p^*(\cdot\mid x)$。

4) 单纯形优化（拉格朗日乘子）

- 若在概率向量上最小化目标，使用拉格朗日乘子处理 $\sum_k t_k=1$ 约束可以得到解析条件或数值解。

## Week 5：随机森林的特征子采样 $q$ 与树数量 $B$ 的影响

1) $q$ 的含义与直观影响

- 在随机森林中，每次分裂只从 $p$ 个特征中随机抽 $q$ 个候选特征来寻找最佳分裂。$q$ 小意味着更强的随机化。
- 当存在一个非常强的特征时，bagging（$q=p$）会在多数树中优先选择该强特征，使其他弱信号被忽视。

2) $q$ 对偏差与方差的权衡

- $q$ 小：每棵树更不同（减小相关性，降低集成方差），但可能因弱化分裂选择而增加偏差。
- $q$ 大：更像 Bagging，偏差较低但树间相关性高，方差下降受限。

3) 实验要点（如何观察）

- 设计两类数据：稀疏强信号（少数特征很重要）与稠密弱信号（许多小贡献特征）。分别绘制 $q$ 对 Bias$^2$、Variance、MSE 的曲线，比较两种情形。

4) 树的数量 $B$

- 随着 $B$ 增大，随机森林的方差通常下降并收敛，而偏差基本不变。实践上 $B=100\text{–}1000$ 足够稳定。

## Week 6：Real AdaBoost（实值提升）要点与推导

1) 模型形式

- 最终模型为加法形式

  $$
  h^{(B)}(x)=\sum_{b=1}^B f^{(b)}(x),
  $$

  其中每个 $f^{(b)}$ 为弱学习器，最终预测取 $\mathrm{sign}(h^{(B)}(x))$。

2) 指数损失的角色

- 指数损失为

  $$
  L(h)=\sum_i e^{-y_i h(x_i)}.
  $$
- 当加入新弱学习器时，固定已有模型等价于对样本加权，权重为 $w_i=e^{-y_i h^{(b-1)}(x_i)}$，然后最小化加权指数损失。

3) 最优叶值（树的叶输出）

- 对叶区域 $R_j$，最优叶值近似为

  $$
  \gamma_j \approx \tfrac{1}{2}\log\frac{\sum_{i\in R_j,\;y_i=1} w_i}{\sum_{i\in R_j,\;y_i=-1} w_i}.
  $$

4) 提升轮数 $B$ 的影响（正则化视角）

- 轮数越多模型越复杂，可能过拟合；可用早停或缩小叶值（shrinkage）作为正则手段。

## Week 7：高斯过程分类与拉普拉斯近似

1) 为什么对潜在函数建模

- 分类问题中，常对潜在实值函数 $f(x)$ 建 GP 先验，再用 sigmoid/probit 将其映射为类别概率，而不是直接对标签建 GP。

2) 联合先验与似然

- 先验：$f\sim\mathcal{N}(0,K)$，$K$ 为核矩阵；似然：$p(y\mid f)=\prod_i \sigma(y_i f_i)$（$y_i\in\{\pm1\}$）。因此后验不可解析。

3) 后验为何非高斯

- 因为似然不是高斯，和先验高斯相乘不能得到高斯后验，无法直接求边缘或预测分布。

4) 拉普拉斯近似（实操要点）

- 求 MAP 点 $\hat f$，在 $\hat f$ 处对 $-\log p(f\mid y)$ 做二阶泰勒展开，得到近似后验

  $$
  p(f\mid y)\approx\mathcal{N}(\hat f,\;\Sigma),\quad \Sigma=[K^{-1}+W]^{-1},
  $$

  其中 $W$ 是对数似然的二阶导矩阵的负值。

5) 预测分布的大致计算

- 在拉普拉斯近似下，测试点的潜在值近似为高斯；结合 sigmoid，可通过数值积分或近似方法得到类别概率。

---

如果你希望我把上面任一周再进一步细化为：

- 更详细的证明（逐步代数）
- 例题与解答步骤
- Python 练习代码（可直接运行的 notebook 片段）

告诉我你要哪一项和哪一周，我会继续把那一周展开为教学笔记或可运行示例。
