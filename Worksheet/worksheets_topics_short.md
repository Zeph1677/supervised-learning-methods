# Worksheet Topics (中英对照)

## Week 1
- 向量范数：p范数与无穷范数的定义及比较，证明 kxk2 ≤ kxkp、kxk∞ = lim_{p→∞} kxkp。
  - Vector norms: definitions and comparisons of p-norms and infinity norm, with limit proofs.
- 大数定律：使用Chebyshev不等式证明弱大数定律，理解弱收敛与几乎必然收敛的区别。
  - Law of large numbers: prove weak law using Chebyshev and understand the difference from strong law.
- 向量化计算：用矩阵运算推导所有样本与查询点的平方欧氏距离。
  - Vectorized computation: derive squared distance formulas using matrix operations.
- 基准测试：实现循环方法和向量化方法，比较n=1,000,000、d=10时的速度差异。
  - Benchmarking: compare runtime of loop vs vectorized distance computation.

## Week 2
- 偏差-方差分解：证明 E[(h−h*)²] = Var(h)+(E[h]−h*)² 并理解条件偏差-方差展开。
  - Bias–variance decomposition: derive the decomposition and interpret conditional form for random tree regions.
- 决策树熵：定义节点熵和条件熵，说明熵如何衡量分类纯度。
  - Entropy: node entropy and conditional entropy as measures of label uncertainty.
- 信息增益：写出信息增益公式并说明最大化信息增益等价于最小化加权后续熵。
  - Information gain: compute gain from a split and explain its relation to weighted post-split entropy.
- 例题计算：用二分类例子计算父节点熵、子节点熵、条件熵和信息增益。
  - Example calculation: compute entropy and gain for a simple binary split.

## Week 3
- 贝叶斯线性回归：线性模型、共轭先验 θ|σ²∼N(µ₀,σ²Σ₀) 和 σ²∼Inv-Gamma(α₀,β₀)，写出后验形式。
  - Bayesian linear regression: model with conjugate priors for θ and σ², and posterior derivation.
- 似然与先验：写出高斯观测似然和联合先验，并结合贝叶斯公式得到后验。
  - Likelihood and prior: express Gaussian likelihood and joint prior for inference.
- 逻辑回归梯度：证明 σ'(z)=σ(z)(1−σ(z)) 并推导交叉熵损失梯度为 X(h(θ)−y)x.
  - Logistic gradient: derive derivative of the sigmoid and gradient of cross-entropy loss.
- 泊松回归实践：使用 temperature、humidity、windspeed 预测 count，解释参数意义并做预测。
  - Poisson regression: fit a count model, interpret coefficients, and predict expected counts.

## Week 4
- 似然损失：定义负对数似然 NLL，并写出经验风险 L(θ) = average loss。
  - Likelihood loss: define negative log-likelihood and empirical risk.
- 异方差模型：对 heteroskedastic Gaussian 写 NLL，说明误差方差随输入变化时的损失形式。
  - Heteroskedastic loss: derive NLL for Gaussian with input-dependent variance.
- 交叉熵与贝叶斯最优预测：分类问题中，最优预测是条件概率分布本身。
  - Bayes optimal predictor: show cross-entropy is minimized by true class probabilities.
- 单纯形优化：用拉格朗日乘子求解概率向量上的最优解。
  - Simplex optimization: solve constrained minimization over probability simplex.

## Week 5
- 随机森林子采样：q 表示每次分裂时抽取的候选特征数量，对弱/强信号的偏差影响不同。
  - RF feature subsampling: q controls how often weak predictors get used versus strong predictors.
- 偏差-方差关系：q 小时偏差增大、方差下降，q 大时更接近 Bagging。
  - Bias-variance tradeoff: small q increases bias but reduces variance; large q behaves like bagging.
- 程序实验：运行 notebook 比较稀疏强信号与稠密弱信号下 q 对 MSE 的影响。
  - Empirical observation: analyze q on error curves for sparse and dense signal regimes.
- 树数量 B：研究 B 增大对偏差、方差和预测性能的收敛效果。
  - Number of trees: more trees reduce variance and stabilize predictions.

## Week 6
- Real AdaBoost：理解实值提升模型 h^{(B)}(x)=∑f^{(b)}(x)，输出为加权弱分类器之和。
  - Real AdaBoost: build a strong classifier from additive real-valued weak learners.
- 指数损失：推导加入新弱学习器后等价的加权指数损失形式。
  - Exponential loss: show boosting step corresponds to minimizing weighted exponential loss.
- 最优叶值：对树叶区域求解最佳 γ，利用加权正例/反例比的对数形式。
  - Optimal leaf value: derive leaf output γ from weighted class counts.
- 迭代正则：解释提升轮数 B 如何作为隐式正则化，防止过拟合。
  - Boosting rounds: more rounds increase model complexity, acting like regularization.

## Week 7
- GP 分类：为潜在函数 f(x) 设高斯过程先验，再通过符号或逻辑函数得到观测标签。
  - GP classification: place a GP prior on latent function, not directly on labels.
- 联合先验与似然：写出 f 的高斯先验和条件独立的 logistic 似然。
  - Joint prior and likelihood: express prior p(f) and label likelihood p(y|f).
- 非高斯后验：说明 p(f|y) 不再是高斯，因 logistic 似然破坏了闭式高斯形式。
  - Non-Gaussian posterior: classification likelihood makes posterior non-Gaussian.
- 拉普拉斯近似：用 MAP 点和二阶泰勒展开把后验近似成 N(f̂,Σ)。
  - Laplace approximation: approximate posterior by Gaussian around MAP estimate.
- 预测分布：根据近似后验计算测试点的预测分布和类别概率。
  - Predictive distribution: derive predictive mean/variance and class probability under Laplace.

