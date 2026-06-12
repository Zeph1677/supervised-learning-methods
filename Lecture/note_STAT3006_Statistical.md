# STAT3006 Statistical Learning

## Chapter 1

### Slide 1.1 - Introduction

#### Machine Learning Task Definition

- Machine learning learns a mapping $f: \mathcal{X} \to \mathcal{Y}$ from observed data and applies it to unseen inputs.
  机器学习从已观测数据中学习输入到输出的映射，并用于未见样本的预测。
- The core goal is generalisation: good future performance, not only good fit on the training set.
  核心目标是泛化能力：在未来数据上表现好，而不是只在训练集上拟合得好。
- In this course, prediction is treated as a statistical problem under uncertainty.
  本课程把预测看作带不确定性的统计学习问题。
- Machine learning is an automated pipeline: process data, extract structure, predict unknowns, and support decisions.
  机器学习是自动化流程：处理数据、提取结构、预测未知并支持决策。
- Three cornerstones are data, model, and learning algorithm; missing any one makes the system unreliable.
  三个基石是数据、模型与学习算法，缺一都会使系统不可靠。

#### Supervised Learning Setup

- Training set: $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^n$, where $x_i$ is feature vector and $y_i$ is target.
  训练集记为 $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^n$，其中 $x_i$ 是特征，$y_i$ 是目标。
- Classification predicts discrete labels; regression predicts continuous values.
  分类预测离散类别，回归预测连续数值。
- Typical workflow: problem definition -> split data -> train model -> tune hyperparameters -> evaluate.
  典型流程是问题定义、数据划分、模型训练、超参数调优与评估。
- Inputs and outputs are viewed as random draws from an unknown joint distribution $p_{x,y}$.
  输入和输出可视为来自未知联合分布 $p_{x,y}$ 的随机样本。

### Slide 1.2 - Supervised Learning: k-NN

#### Core Idea

- k-NN is instance-based and nonparametric: it stores data and predicts by local neighbors.
  k-NN 是基于实例的非参数方法，核心是依赖邻域样本进行局部预测。
- Similar inputs are assumed to have similar outputs in feature space.
  核心假设是特征空间中“相近输入对应相近输出”。

#### Prediction Rules

- Regression prediction:
  回归预测公式：
  $$
  \hat f(x^*)=\frac{1}{k}\sum_{j\in\mathcal N_k(x^*)} y_j
  $$
- Classification prediction:
  分类预测公式：
  $$
  \hat y(x^*)=\operatorname{mode}\{y_j: j\in\mathcal N_k(x^*)\}
  $$
- Ties can be handled by odd $k$, distance-weighted vote, or deterministic tie-breaking.
  平票可通过选奇数 $k$、距离加权投票或固定规则打破。
- 1-NN is the special case $k=1$: conceptually simple but highly noise-sensitive.
  1-NN 是 $k=1$ 的特例：概念简单，但对噪声高度敏感。

#### Distance and Feature Scaling

- Common metrics include Euclidean ($L_2$) and Manhattan ($L_1$) distance.
  常见距离度量包括欧氏距离（$L_2$）和曼哈顿距离（$L_1$）。
- Without scaling, large-range features dominate distance and create false neighbors.
  不做标准化时，大量纲特征会主导距离，导致“伪近邻”。
- Fit scaling statistics on training data only, then transform validation/test with the same mapping.
  标准化参数必须只在训练集拟合，再一致应用到验证/测试集。

#### Bias-Variance via $k$

- Small $k$: low bias, high variance, sensitive to noise.
  小 $k$：偏差低、方差高，对噪声敏感。
- Large $k$: high bias, low variance, smoother but easier to underfit.
  大 $k$：偏差高、方差低，更平滑但更易欠拟合。
- Extreme cases: $k=1$ is unstable; $k=n$ tends to near-constant prediction.
  极端情况中，$k=1$ 不稳定，而 $k=n$ 往往接近常数预测。

#### Curse of Dimensionality

- In high dimensions, nearest and farthest distances become similar.
  在高维中，最近点与最远点的距离差异会显著缩小。
- Local neighborhoods lose discriminative power, so k-NN performance degrades.
  邻域区分能力下降，k-NN 的预测效果会恶化。
- Practical remedies: feature selection, dimensionality reduction, metric learning.
  常见缓解方式有特征选择、降维和度量学习。
- Hypercube intuition: to cover fixed mass $p$ in $[0,1]^d$, side length must be $\ell=p^{1/d}$, which approaches 1 as $d$ grows.
  超立方体直觉：在 $[0,1]^d$ 中覆盖固定比例 $p$ 的样本，边长需满足 $\ell=p^{1/d}$，且维度增大时会趋近 1。

#### Bayes Benchmark

- For binary classification, define posterior $\eta(x)=\mathbb P(Y=1|X=x)$; Bayes classifier predicts 1 if $\eta(x)\ge 1/2$.
  对二分类定义后验 $\eta(x)=\mathbb P(Y=1|X=x)$；当 $\eta(x)\ge 1/2$ 时 Bayes 分类器预测为 1。
- Bayes error is the irreducible lower bound:
  Bayes 误差是不可约下界：
  $$
  R^*=\mathbb E\big[\min(\eta(X),1-\eta(X))\big]
  $$
- Asymptotically, 1-NN error is upper-bounded around $2R^*$, while k-NN with $k\to\infty$ and $k/n\to 0$ can approach $R^*$.
  渐近上，1-NN 误差可被约 $2R^*$ 约束，而满足 $k\to\infty$ 且 $k/n\to 0$ 的 k-NN 可逼近 $R^*$。

### Slide 1.3 - Supervised Learning: Decision Trees

#### Tree Representation

- A decision tree recursively partitions feature space into regions and assigns a prediction to each leaf.
  决策树通过递归切分特征空间形成多个区域，并在叶节点给出预测。
- Internal nodes contain split rules, branches contain outcomes, leaves contain outputs.
  内部节点存放切分规则，分支表示规则结果，叶节点存放输出。

#### Regression and Classification Leaves

- Regression tree leaf value (under squared loss) is usually the mean target in that leaf.
  回归树在平方损失下，叶节点通常取该叶样本目标均值。
- Classification tree leaf output is majority class or class proportion.
  分类树叶节点可输出多数类或类别比例。

#### Split Criteria

- Regression split objective commonly minimises SSE decrease.
  回归树常用平方误差下降量作为切分目标。
- Classification commonly uses Gini or entropy; misclassification error is less sensitive during growth.
  分类树常用 Gini 或熵，误分类率在生长阶段敏感度较低。
- Tree training usually uses greedy recursive binary splitting, choosing feature-threshold pairs that maximise immediate impurity reduction.
  树训练通常采用贪心递归二叉切分，每步选择使杂质立即下降最大的特征与阈值。

#### Complexity Control

- Important controls: max depth, minimum samples split/leaf, minimum impurity decrease, pruning.
  关键复杂度控制包括最大深度、最小分裂样本、最小叶样本、最小纯度提升和剪枝。
- Deep tree: lower bias, higher variance; shallow tree: higher bias, lower variance.
  深树偏差低方差高，浅树偏差高方差低。
- Globally optimal tree search is computationally intractable (NP-hard), so CART-style heuristics are used in practice.
  全局最优树搜索在计算上不可行（NP-hard），实践中通常采用 CART 风格启发式算法。

## Chapter 2

### Slide 2.1 - Linear Regression (Optimisation Perspective)

#### Parametric Model

- Linear regression assumes
  线性回归模型设定为
  $$
  y_i = \beta_0 + x_i^T\beta + \epsilon_i
  $$
- It is linear in parameters and has fixed model complexity for fixed feature dimension.
  在固定特征维度下，其参数维度固定，属于参数模型。
- Unlike nonparametric methods, its parameter dimension does not grow with sample size.
  与非参数方法不同，其参数维度不随样本量增长。

#### Least Squares Objective

- Ordinary least squares solves
  最小二乘目标为
  $$
  \min_{\beta}\|y-X\beta\|_2^2
  $$
- First-order condition gives normal equation:
  一阶条件得到正规方程：
  $$
  X^TX\hat\beta=X^Ty
  $$
- If $X^TX$ is invertible:
  若 $X^TX$ 可逆，则
  $$
  \hat\beta=(X^TX)^{-1}X^Ty
  $$
- In implementation, direct matrix inversion is discouraged; stable solvers such as QR/SVD are preferred.
  实现中通常不直接求逆，而优先使用 QR/SVD 等数值稳定求解方法。

#### Numerical and Statistical Issues

- Multicollinearity or $p>n$ can make OLS unstable and high-variance.
  多重共线性或 $p>n$ 会导致 OLS 不稳定且方差偏大。
- Good training fit does not guarantee low test error.
  训练拟合好不代表测试误差低。

#### Regularisation

- Ridge:
  岭回归：
  $$
  \min_{\beta}\|y-X\beta\|_2^2+\lambda\|\beta\|_2^2
  $$
- Lasso:
  Lasso：
  $$
  \min_{\beta}\|y-X\beta\|_2^2+\lambda\|\beta\|_1
  $$
- Larger $\lambda$ usually increases bias and decreases variance.
  较大的 $\lambda$ 通常会提高偏差并降低方差。
- Regularisation operationalises the simplicity principle: among similarly fitting models, prefer simpler ones.
  正则化体现“简约优先”：在拟合相近的模型中优先选择更简单者。

### Slide 2.2 - Linear Regression (Probabilistic Perspective)

#### Gaussian Likelihood

- Assume
  假设
  $$
  y_i|x_i\sim\mathcal N(x_i^T\beta,\sigma^2)
  $$
- Under this assumption, maximising likelihood is equivalent to minimising squared loss.
  在该假设下，极大似然估计与最小二乘等价。

#### Loss from Noise Assumption

- Gaussian noise leads to $L_2$ loss; Laplace noise leads to $L_1$-type loss.
  高斯噪声对应 $L_2$ 损失，拉普拉斯噪声对应 $L_1$ 型损失。
- Therefore loss design reflects a statistical assumption, not only numerical convenience.
  因而损失函数选择反映统计假设，而不仅是计算方便。
- Heavy-tailed noise assumptions are typically more robust to outliers than Gaussian assumptions.
  与高斯假设相比，重尾噪声假设通常对离群点更鲁棒。

#### Bayesian Linear Regression

- Put prior on parameters and infer posterior:
  对参数施加先验并推断后验：
  $$
  p(\beta|X,y)\propto p(y|X,\beta)p(\beta)
  $$
- Gaussian prior + Gaussian likelihood gives Gaussian posterior (conjugacy).
  高斯先验与高斯似然可得到高斯后验（共轭）。

#### MAP and Ridge Link

- MAP with Gaussian prior yields ridge-like penalised objective.
  高斯先验下的 MAP 估计会得到岭回归形式的惩罚目标。
- This connects optimisation regularisation and Bayesian interpretation.
  这把优化中的正则化与贝叶斯解释连接起来。

#### Predictive Uncertainty

- Posterior predictive gives both mean and uncertainty.
  后验预测不仅给均值，也给不确定性。
- Typical decomposition: aleatoric noise + epistemic parameter uncertainty.
  常见分解为偶然噪声不确定性与参数认知不确定性。
- Uncertainty-aware prediction is useful for risk-sensitive decisions, not only point estimation.
  不确定性感知预测不仅用于点估计，也适用于风险敏感决策。

### Slide 2.3 - Logistic Regression

#### Binary Probability Model

- Logistic regression models
  逻辑回归建模
  $$
  p(y=1|x)=\sigma(x^T\beta),\quad \sigma(t)=\frac{1}{1+e^{-t}}
  $$
- It outputs probabilities instead of only hard labels.
  它输出概率而不是仅输出硬标签。

#### Log-Odds Form

- Equivalent linear log-odds form:
  等价对数几率线性形式：
  $$
  \log\frac{p}{1-p}=x^T\beta
  $$
- Boundary is linear in feature space; probability mapping is nonlinear.
  决策边界在特征空间是线性的，但概率映射是非线性的。

#### MLE and Cross-Entropy

- Training minimises negative log-likelihood (binary cross-entropy):
  训练目标是负对数似然（二分类交叉熵）：
  $$
  \min_\beta\sum_{i=1}^n \log\big(1+e^{-y_i x_i^T\beta}\big)
  $$
- Objective is convex for basic logistic regression but has no closed-form minimiser.
  基础逻辑回归目标是凸的，但没有闭式最优解。
- Parameters are thus learned by numerical optimisation (e.g., gradient or Newton-type methods).
  因而参数通常通过数值优化（如梯度法或牛顿类方法）求解。

#### Multiclass Softmax

- Multiclass probability:
  多分类概率模型：
  $$
  p(y=c|x)=\frac{e^{w_c^Tx}}{\sum_j e^{w_j^Tx}},\ c=1,\dots,C
  $$
- Optimise multiclass cross-entropy and predict by maximum posterior probability.
  训练多分类交叉熵，预测时取后验概率最大的类别。
- Softmax has additive parameter redundancy: adding the same vector to all class weights does not change probabilities.
  softmax 存在可加冗余：给所有类别权重加同一向量不会改变类别概率。

#### Threshold and Decision Cost

- Threshold 0.5 is default but not universally optimal.
  0.5 是默认阈值，但并非所有任务最优。
- If false negatives are expensive, lower threshold; if false positives are expensive, raise threshold.
  若 FN 代价高应降低阈值，若 FP 代价高应提高阈值。

## Chapter 3

### Slide 3.1 - Evaluating Performance

#### Evaluation Target

- The true target is expected error on unseen data from the unknown distribution.
  真正目标是在未知分布新样本上的期望误差。
- Training error is optimistic because the model has already seen training samples.
  训练误差常偏乐观，因为模型已看过训练样本。

#### Loss vs Evaluation Metric

- Loss is for optimisation; evaluation metric is for performance reporting.
  损失用于优化，评估指标用于报告性能。
- Example: train with cross-entropy, report accuracy/F1/AUC.
  例如可用交叉熵训练，用 accuracy/F1/AUC 报告结果。

#### Estimating Generalisation Error

- Hold-out: train on one split, evaluate on unseen validation split.
  留出法是在一部分数据训练，在未见验证集评估。
- k-fold CV: rotate folds and average estimates for better stability.
  k 折交叉验证通过轮换折并取平均提高估计稳定性。
- Keep final test set untouched until all tuning is finished.
  在完成调参与模型选择前，最终测试集应保持未触碰。
- Data splitting should be random (or stratified when needed) to avoid order-induced bias.
  数据划分应随机进行（必要时采用分层）以避免顺序偏差。

#### Common Metrics

- Regression metrics: MSE, MAE, RMSE.
  回归常用指标有 MSE、MAE、RMSE。
- Classification metrics: error rate, accuracy, log-loss, ROC-AUC, PR-AUC.
  分类常用指标有错误率、准确率、对数损失、ROC-AUC、PR-AUC。
- Under heavy class imbalance, PR-AUC is often more informative than ROC-AUC.
  在类别极不平衡场景下，PR-AUC 往往比 ROC-AUC 更有信息量。

#### Dataset-specific vs Averaged Generalisation

- One can distinguish data-conditional error $E^*(D)$ and dataset-averaged error $\bar E^*$ over repeated sampling.
  可区分数据集条件误差 $E^*(D)$ 与跨重复采样的平均误差 $\bar E^*$。
- Cross-validation mainly estimates expected out-of-sample performance; a single split estimate has larger sampling noise.
  交叉验证主要估计期望泛化表现；单次划分估计的采样噪声更大。

### Slide 3.2 - Model Complexity and Generalisation (Classical View)

#### Bias-Variance Decomposition

- Under squared loss:
  在平方损失下：
  $$
  \text{Expected Error}=\text{Bias}^2+\text{Variance}+\text{Noise}
  $$
- Bias comes from model class limitation; variance comes from sensitivity to sampled data.
  偏差来自模型表达限制，方差来自对训练样本扰动的敏感性。

#### U-shaped Test Error

- As complexity increases, bias typically decreases while variance increases.
  随复杂度上升，偏差通常下降而方差上升。
- Test error often shows a U-shape: underfitting -> sweet spot -> overfitting.
  测试误差常呈 U 形：欠拟合区 -> 最优区 -> 过拟合区。

#### Generalisation Gap

- Gap can be written as test-like error minus training error.
  泛化间隙可写成测试类误差减训练误差。
- More data usually reduces variance and shrinks the gap.
  更多数据通常有助于降低方差并缩小间隙。

### Slide 3.3 - Model Complexity and Generalisation (Modern View)

#### Interpolation and Double Descent

- Near interpolation threshold, train error approaches zero and test error may peak.
  在插值阈值附近，训练误差接近零而测试误差可能出现峰值。
- In overparameterised regimes, test error can decrease again (double descent).
  在过参数化区域，测试误差可能再次下降（双下降）。

#### Implicit Regularisation

- Optimisation dynamics can prefer low-norm/smoother solutions among many interpolating solutions.
  在多解插值情形下，优化路径常偏向低范数或更平滑解。
- Early stopping, optimiser choice, and architecture bias all contribute.
  早停、优化器选择和结构偏置都能产生隐式正则效果。

#### Practical Evaluation Principle

- Validation remains the operational standard for model selection.
  验证集证据仍是模型选择的操作标准。
- For unstable settings, evaluate with multiple seeds/splits and report dispersion.
  在不稳定任务中应多随机种子/多划分评估并报告波动范围。
- Even in double-descent regimes, validation-based model selection remains necessary in practice.
  即使在双下降区间，实践中仍需依赖验证集做模型选择。

### Slide 3.4 - Some Concepts in Classification Evaluation

#### Confusion Matrix Quantities

- Basic counts are TP, TN, FP, FN.
  基础计数包括 TP、TN、FP、FN。
- These quantities define threshold-based evaluation metrics.
  这些计数定义了所有阈值相关指标。

#### Key Formulas

- Precision $=\frac{TP}{TP+FP}$, Recall $=\frac{TP}{TP+FN}$.
  精确率衡量预测为正的可信度，召回率衡量真实正类覆盖率。
- Specificity $=\frac{TN}{TN+FP}$, F1 $=\frac{2PR}{P+R}$.
  特异度衡量负类识别能力，F1 在精确率与召回率间做平衡。

#### ROC and PR Curves

- ROC plots TPR versus FPR across thresholds; AUC summarises ranking quality.
  ROC 曲线描述不同阈值下 TPR 与 FPR 的权衡，AUC 概括排序能力。
- PR curves are usually more informative when positives are rare.
  在正类稀少场景下，PR 曲线通常更具信息量。

#### Metric-Cost Alignment

- Choose metrics by FP/FN cost asymmetry, not by habit.
  指标选择应基于 FP/FN 代价不对称，而非习惯。

## Chapter 4

### Slide 4.1 - Loss Functions: Regression and Classification

#### Role of Loss

- Loss determines which errors are penalised most during training.
  损失函数决定训练中哪类错误被重点惩罚。
- Learning recipe is model class + loss + optimiser.
  学习方法由模型类、损失函数与优化器共同决定。

#### Regression Losses

- $L_2$ loss is smooth and optimisation-friendly but sensitive to outliers.
  $L_2$ 损失平滑、易优化，但对离群点敏感。
- $L_1$ loss is robust to outliers but non-differentiable at zero.
  $L_1$ 损失更鲁棒，但在零点不可导。
- Huber loss combines both behaviours.
  Huber 损失结合了二者优点。

#### Classification Losses

- 0-1 loss is natural for evaluation but hard to optimise directly.
  0-1 损失适合评估但难以直接优化。
- Cross-entropy and hinge are common optimisable surrogate losses.
  交叉熵和 hinge 是常见可优化代理损失。
- Exponential loss is another classic surrogate (AdaBoost-related) but can be more sensitive to noisy labels.
  指数损失也是经典代理损失（与 AdaBoost 相关），但对噪声标签更敏感。

### Slide 4.2 - Decision-Theoretic Foundations

#### Bayes Decision Principle

- Optimal action minimises conditional expected loss:
  最优决策最小化条件期望损失：
  $$
  a^*(x)=\arg\min_a\mathbb E[L(a,Y)|X=x]
  $$

#### Functional Target Implied by Loss

- Squared loss targets conditional mean $\mathbb E[Y|X]$.
  平方损失对应条件均值目标。
- Absolute loss targets conditional median.
  绝对损失对应条件中位数目标。
- Under 0-1 loss, Bayes-optimal classification thresholds posterior probability at $1/2$ (or a cost-adjusted threshold).
  在 0-1 损失下，Bayes 最优分类等价于在 $1/2$（或代价调整阈值）处对后验概率做阈值决策。

#### Proper Scoring Rules

- Proper scoring rules encourage calibrated probabilities.
  proper 评分规则鼓励概率校准。
- Cross-entropy is strictly proper in probabilistic classification.
  交叉熵在概率分类中是严格 proper。

### Slide 4.3 - Optimisation

#### Gradient Descent

- Update rule:
  更新规则：
  $$
  \theta_{t+1}=\theta_t-\eta_t\nabla L(\theta_t)
  $$
- Learning rate controls convergence speed and stability.
  学习率控制收敛速度与稳定性。

#### SGD and Mini-batch

- Full-batch is accurate but expensive on large datasets.
  全批量梯度更准确但在大数据上代价高。
- Mini-batch gives cheaper noisy gradients and practical efficiency.
  mini-batch 用更便宜的噪声梯度换取计算效率。
- Proper step-size schedules can reduce stochastic noise while retaining scalability.
  合理步长调度可在保持可扩展性的同时降低随机噪声影响。

#### Generalisation and Optimisation Path

- Lower training loss does not always imply better test performance.
  训练损失更低并不总意味着测试更好。
- Early stopping can improve generalisation as implicit regularisation.
  早停可作为隐式正则提高泛化性能。

### Slide 4.4 - Regularisation

#### Explicit Regularisation

- L2 shrinks coefficients smoothly; L1 promotes sparsity.
  L2 平滑收缩系数，L1 促进稀疏。
- Elastic net combines L1 and L2 for stability + sparsity.
  Elastic Net 结合 L1 与 L2 兼顾稳定与稀疏。

#### Implicit Regularisation

- Optimiser bias, architecture constraints, and finite training time also regularise models.
  优化器偏置、结构约束与有限训练时间也会起正则化作用。

#### Bias-Variance Trade-off via Regularisation

- Strong regularisation lowers variance but increases bias.
  强正则降低方差但提升偏差。
- Weak regularisation risks overfitting; overly strong regularisation risks underfitting.
  正则过弱易过拟合，过强易欠拟合。

## Chapter 5

### Slide 5.1 - Ensemble Methods: Bagging and Random Forests

#### Bagging Procedure

- Train $B$ base models on bootstrap samples and aggregate predictions.
  在 bootstrap 重采样数据上训练 $B$ 个基学习器并聚合预测。
- Aggregation is averaging for regression and vote/probability averaging for classification.
  回归常用平均，分类常用投票或概率平均。

#### Variance Reduction Intuition

- Approximate ensemble variance:
  集成方差近似：
  $$
  \mathrm{Var}(\text{ensemble})\approx\frac{1-\rho}{B}\sigma^2+\rho\sigma^2
  $$
- Reducing inter-model correlation $\rho$ is as important as increasing $B$.
  降低模型间相关性 $\rho$ 与增加模型数 $B$ 同样关键。

#### OOB Estimation

- About 36.8% samples are out-of-bag for each bootstrap model on average.
  平均每棵树约有 36.8% 样本是 OOB。
- OOB error provides internal validation without an extra hold-out set.
  OOB 误差可在不额外划分验证集的情况下提供内部验证。

#### Random Forest Mechanism

- Random forest decorrelates trees by random feature subsets at each split.
  随机森林通过每次切分随机子特征来降低树间相关性。
- Typical starting defaults: $\sqrt p$ for classification and $p/3$ for regression.
  常见起始默认值是分类 $\sqrt p$、回归 $p/3$。

### Slide 5.2 - Ensemble Methods: Boosting

#### Additive Stage-wise Model

- Boosting builds
  Boosting 逐轮构建
  $$
  F_M(x)=\sum_{m=1}^M\alpha_m h_m(x)
  $$
- Each new learner focuses on correcting previous mistakes.
  每个新学习器都重点修正前一轮误差。

#### AdaBoost

- Misclassified samples receive larger weights in subsequent rounds.
  被误分样本在后续轮次获得更大权重。
- Final prediction is a weighted combination of weak learners.
  最终预测是弱学习器的加权组合。

#### Gradient Boosting

- Fit each new base learner to negative gradient (pseudo-residual) of current loss.
  每轮拟合当前损失的负梯度（伪残差）。
- Key regularisation knobs: learning rate, tree depth, number of rounds, subsampling.
  关键正则控制包括学习率、树深、迭代轮数和子采样。
- For squared loss, pseudo-residual reduces to $r_i=y_i-\hat y_i^{(m-1)}$.
  对平方损失，伪残差可直接写成 $r_i=y_i-\hat y_i^{(m-1)}$。

#### Bagging vs Boosting

- Bagging mainly reduces variance and is robust.
  Bagging 主要降方差，鲁棒性较强。
- Boosting mainly reduces bias and often reaches stronger fit, but is more sensitive to noise.
  Boosting 主要降偏差，拟合能力更强，但对噪声更敏感。

## Chapter 6

### Slide 6.1 - Kernel Methods: Introduction and Kernel Ridge Regression

#### Kernel Trick

- Kernel evaluates inner product in implicit feature space:
  核函数等价于隐式特征空间内积：
  $$
  k(x,x')=\langle\phi(x),\phi(x')\rangle
  $$
- It avoids explicit high-dimensional feature construction.
  它避免了显式构造高维特征。

#### KRR Dual Form

- Solve
  求解
  $$
  \hat\alpha=(K+n\lambda I)^{-1}y,
  \quad
  \hat f(x)=\sum_i\hat\alpha_i k(x_i,x)
  $$
- This works even if implicit feature dimension is very large or infinite.
  即使隐式特征维度很大甚至无限，该形式仍可计算。
- Push-through identity connects primal and dual forms and avoids explicit inversion in very high feature dimensions.
  push-through 恒等式连接原始与对偶形式，并避免在超高特征维度上显式求逆。

#### Regularisation and PSD

- Larger $\lambda$ gives smoother predictions and lower variance.
  更大的 $\lambda$ 会带来更平滑预测和更低方差。
- Valid kernel matrix must be symmetric PSD.
  合法核矩阵必须对称且半正定。

### Slide 6.2 - Kernel Methods: SVR and SVC

#### SVR with Epsilon-insensitive Loss

- Errors inside $\epsilon$ tube are ignored; only outside deviations are penalised.
  $\epsilon$ 管道内误差不惩罚，管道外误差才惩罚。
- Prediction depends on support vectors with active constraints.
  预测主要由活跃约束对应的支持向量决定。
- This yields sparse predictors because points inside the $\epsilon$ tube typically have zero dual coefficients.
  这会带来稀疏预测器，因为位于 $\epsilon$ 管道内的样本通常对应零对偶系数。

#### Soft-margin SVC

- SVC maximises margin while penalising violations with parameter $C$.
  SVC 在最大化间隔的同时用参数 $C$ 惩罚违例。
- With kernels, boundary is nonlinear in input space while optimisation remains convex.
  配合核函数后，输入空间边界可非线性，优化仍保持凸性。

#### Hyperparameter Coupling

- For RBF kernels, $C$ and $\gamma$ are strongly coupled.
  RBF 核下 $C$ 与 $\gamma$ 强耦合。
- SVR additionally needs tuning of $\epsilon$.
  SVR 还需要调节 $\epsilon$。

### Slide 6.3 - Kernel Methods: RKHS

#### RKHS Basics

- RKHS is a Hilbert space where function evaluation is represented via inner product.
  RKHS 是可通过内积表示函数取值的希尔伯特空间。
- This gives both geometric interpretation and computational tractability.
  该框架同时提供几何解释与可计算性。
- Kernel validity requires positive semidefiniteness, which guarantees existence of a corresponding RKHS feature map.
  核函数有效性要求半正定，这保证了相应 RKHS 特征映射的存在。

#### Representer Theorem

- Regularised ERM solutions lie in finite span of training kernels:
  正则化 ERM 的解位于训练核函数有限张成空间中：
  $$
  f(\cdot)=\sum_i \alpha_i k(x_i,\cdot)
  $$
- Infinite-dimensional optimisation is reduced to finite coefficient optimisation.
  无限维函数优化被转化为有限维系数优化。

#### Smoother and Spectral Shrinkage

- For KRR:
  对 KRR 有
  $$
  \hat f = S y,\quad S=K(K+n\lambda I)^{-1}
  $$
- Eigen-direction shrinkage factor is $\mu_i/(\mu_i+n\lambda)$.
  特征方向上的收缩因子为 $\mu_i/(\mu_i+n\lambda)$。

### Slide 6.4 - Kernel Interpretation and Examples

#### Similarity and Inductive Bias

- Kernel value encodes similarity under chosen inductive bias.
  核函数值编码了特定归纳偏置下的样本相似性。
- Induced kernel distance:
  诱导距离为
  $$
  d^2(x,x')=k(x,x)+k(x',x')-2k(x,x')
  $$

#### Common Kernels

- Linear kernel captures global linear trend.
  线性核捕捉全局线性趋势。
- Polynomial kernel captures finite-order interactions.
  多项式核捕捉有限阶交互关系。
- RBF kernel captures smooth local nonlinearity.
  RBF 核适合平滑局部非线性。
- Laplacian kernel gives sharper locality.
  拉普拉斯核体现更尖锐的局部性。
- In RBF kernels, smaller bandwidth gives more local/wiggly fits, while larger bandwidth gives smoother/global behaviour.
  在 RBF 核中，更小带宽对应更局部更曲折的拟合，更大带宽对应更平滑更全局的拟合。

#### PSD Closure Rules

- If $k_1,k_2$ are PSD, then $a k_1$ ($a>0$), $k_1+k_2$, and $k_1k_2$ remain PSD.
  若 $k_1,k_2$ 为 PSD，则 $a k_1$（$a>0$）、$k_1+k_2$ 与 $k_1k_2$ 仍为 PSD。

### Slide 6.5 - Gaussian Processes

#### GP Prior over Functions

- GP defines a distribution over functions:
  GP 在函数空间定义分布：
  $$
  f\sim\mathcal{GP}(\mu,\kappa)
  $$
- Any finite set of function values is jointly Gaussian.
  任意有限个函数值联合服从高斯分布。

#### Regression Model and Posterior

- Observation model:
  观测模型为
  $$
  y_i=f(x_i)+\epsilon_i,\quad \epsilon_i\sim\mathcal N(0,\sigma^2)
  $$
- Posterior mean provides point prediction; posterior variance provides uncertainty.
  后验均值提供点预测，后验方差提供不确定性。
- Uncertainty typically grows far from training data.
  通常在远离训练数据区域，不确定性会更大。

#### Hyperparameter Learning and Scalability

- Kernel/noise hyperparameters are commonly learned by maximising log marginal likelihood.
  核函数与噪声超参数通常通过最大化对数边际似然学习。
- Exact GP training has roughly cubic complexity in sample size.
  精确 GP 训练复杂度通常随样本数呈立方增长。
- Large-scale settings require sparse or approximate GP methods.
  大规模场景需要稀疏或近似 GP 方法。
- Predictive variance naturally increases in sparse-data regions, supporting active learning and risk-aware decision design.
  预测方差会在数据稀疏区域自然增大，这有助于主动学习与风险感知决策设计。
