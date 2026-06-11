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
