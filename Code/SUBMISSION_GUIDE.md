# STAT3006 Assignment 2 - Q3 & Q4 代码提交指南

## 📋 提交内容概览

你需要提交的是两个核心代码文件及其相关文档，分别对应作业的Q3和Q4问题。

```
提交文件清单:
├── Q3_LR_self.ipynb          [问题3：逻辑回归双下降]
├── Q4.py                     [问题4：欺诈检测模型对比]
├── Q3_code/IMPLEMENTATION_README.md    [Q3 实现指南]
├── Q4_code/IMPLEMENTATION_README.md    [Q4 实现指南]
└── Q4_code/requirements.txt  [Q4 依赖项]
```

---

## Q3: Logistic Regression Double Descent

### 📁 文件位置
- **笔记本:** `Code/Q3_code/Q3_LR_self.ipynb`
- **指南:** `Code/Q3_code/IMPLEMENTATION_README.md`
- **理论:** `Code/Q3_code/Q3_theory.md`

### 🎯 任务概述

实现梯度下降算法来研究**双下降现象**（double descent）：
- 在不同特征维度 $p$ 下训练逻辑回归模型
- 计算训练和测试集的日志损失与0-1错误
- 绘制测试/训练误差曲线
- 识别插值阈值、峰值误差和第二次下降

### 🔧 需要实现的代码

#### 1. 梯度下降函数 (`train_logistic_gd`)

```python
def train_logistic_gd(X, y, C=1e6, max_iter=2000):
    """
    实现全批次梯度下降（无截距项）
    
    损失函数: L(θ) = -(1/n)Σ[y_i*log(p_i)+(1-y_i)*log(1-p_i)] + (1/2C)||θ||²
    梯度: ∇L = (1/n)X^T(p-y) + (1/C)θ
    步长: η = 1 / (||X||₂²/(4n) + 1/C)
    
    返回: 学习到的参数向量 θ (形状: (p,))
    """
    # TODO: 实现代码
    pass
```

**步骤：**
1. 初始化 $\theta = 0$（零向量）
2. 计算步长 $\eta = 1 / (\|X\|_2^2/(4n) + 1/C)$
3. 循环 max_iter 次：
   - 计算预测: $\hat{p} = \sigma(X\theta)$
   - 计算梯度: $\nabla L = (1/n)X^T(\hat{p} - y) + (1/C)\theta$
   - 更新: $\theta := \theta - \eta \nabla L$
4. 返回 $\theta$

#### 2. 指标计算与绘图

- 计算测试集和训练集的**日志损失**和**0-1误差**
- 对每个维度 $p$ 平均多次试验的结果
- 生成双轴图表（左轴和右轴分别显示）

### 📊 预期结果

```
插值阈值（training error → 0）: p ≈ 100
峰值测试误差: p ≈ 100-200
第二次下降: p > 200 时测试误差下降（尽管训练误差为零）

这证实了"benign overfitting"现象：
- 完美拟合训练数据（训练误差=0）
- 但测试性能仍在改善
```

### ▶️ 运行方式

```bash
# 打开 Jupyter 笔记本
jupyter notebook Q3_code/Q3_LR_self.ipynb

# 依次运行各单元格：
# 1. 导入和参数设置
# 2. 实现 train_logistic_gd() 函数
# 3. 主实验循环
# 4. 绘图和可视化
```

### ✅ 验收标准

- ✅ 梯度下降正确实现
- ✅ 在 $\theta_0 = 0$ 初始化
- ✅ 使用 5000 次迭代
- ✅ 设置 $C = 10^6$
- ✅ 步长公式正确计算
- ✅ 计算并绘制训练/测试指标
- ✅ 识别三个关键现象（插值阈值、峰值、第二次下降）
- ✅ 比较日志损失与0-1损失的差异

---

## Q4: Fraud Detection Models

### 📁 文件位置
- **脚本:** `Code/Q4_code/Q4.py`
- **指南:** `Code/Q4_code/IMPLEMENTATION_README.md`
- **数据:** `Code/Q4_code/Q4_data.arff`
- **依赖:** `Code/Q4_code/requirements.txt`

### 🎯 任务概述

在高度不平衡的信用卡欺诈检测数据集上比较多个分类模型：

**4个模型:**
1. **逻辑回归 (LR)** - 线性基线
2. **k-最近邻 (kNN)** - 无参数方法
3. **随机森林 (RF)** - 集成树方法
4. **梯度提升 (GBC)** - 增强集成方法

**关键任务:**
- 加载和预处理数据（标准化、不平衡处理）
- 训练4个模型
- 计算多种评估指标
- 生成ROC曲线对比
- 分析并比较模型性能

### 🔧 代码结构

#### 1. 数据加载与预处理

```python
# 1. 从ARFF文件加载数据
dataset, _ = arff.loadarff(arff_file)
data = pd.DataFrame(dataset)

# 2. 处理类编码
data['Class'] = data['Class'].apply(lambda v: 
    int(v.decode('utf-8')) if isinstance(v, bytes) else int(v))

# 3. 分离特征和目标
X = data.drop(columns=['Class'])
y = data['Class']

# 4. 特征缩放（重要：用于距离度量）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. 分层训练测试集（保持类比例）
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)
```

#### 2. 类不平衡处理

```python
# 方法1：类权重平衡
model = LogisticRegression(class_weight='balanced')

# 方法2：样本权重
sample_weights = compute_sample_weight('balanced', y_train)
model.fit(X_train, y_train, sample_weight=sample_weights)
```

#### 3. 模型训练与评估

```python
models = {
    'LR': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'kNN': KNeighborsClassifier(n_neighbors=5),
    'RF': RandomForestClassifier(n_estimators=100, class_weight='balanced'),
    'GBC': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1)
}

results = {}
for name, model in models.items():
    if name == 'GBC':
        model.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    results[name] = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1': f1_score(y_test, y_pred),
        'ROC_AUC': roc_auc_score(y_test, y_proba),
        'Log_Loss': log_loss(y_test, y_proba)
    }
```

#### 4. ROC曲线可视化

```python
fig, ax = plt.subplots(figsize=(8, 6))
for name, model in models.items():
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})', linewidth=2)

ax.plot([0, 1], [0, 1], 'k--', label='Random')
ax.set_title('ROC Curves: Fraud Detection Models')
plt.savefig('Q4_roc_curves.png', dpi=300)
```

### 📊 预期结果

```
模型对比结果（测试集）:

           Accuracy  Precision  Recall    F1   ROC-AUC  Log-Loss
LR         0.9994    0.75       0.61     0.68  0.9685   0.0080
kNN        0.9977    0.40       0.71     0.52  0.9437   0.0502
RF         0.9994    0.80       0.71     0.75  0.9476   0.0120
GBC        0.9994    0.86       0.81     0.83  0.9772   0.0097

最佳模型: GBC（梯度提升）
- 最高F1分数：0.83
- 最高ROC-AUC：0.9772
- 最低Log-Loss：0.0097
```

**关键观察:**
- 所有模型精度~99.9%但这很误导（欺诈率仅0.17%）
- 应关注：精准率、召回率、F1分数、ROC-AUC
- GBC在精准率与召回率间取得最好平衡
- 不平衡处理至关重要

### ▶️ 运行方式

```bash
# 1. 安装依赖
pip install -r Q4_code/requirements.txt

# 简化依赖列表:
# - pandas
# - scikit-learn
# - scipy
# - numpy
# - matplotlib

# 2. 运行脚本
python Q4_code/Q4.py

# 3. 输出文件
# 生成: Q4_roc_curves.png
```

### ✅ 验收标准

- ✅ 数据加载与预处理完整
- ✅ 类不平衡处理适当
- ✅ 4个模型正确实现
- ✅ 多个评估指标计算
- ✅ 模型对比清晰
- ✅ ROC曲线可视化
- ✅ 结果可重现（random_state=42）
- ✅ 代码注释完善

---

## 📝 指标解释

### 为什么精度不可靠？

欺诈检测中类不平衡严重（欺诈率0.17%）：
```
随机分类器: 99.83% 精度（全预测为非欺诈）
但实际上: 0% 欺诈检出率！
```

**关键指标:**

| 指标 | 含义 | 公式 | 何时重要 |
|------|------|------|---------|
| 精准率 | 预测为欺诈中有多少是真的？ | TP/(TP+FP) | 避免误报 |
| 召回率 | 实际欺诈中有多少被检出？ | TP/(TP+FN) | 不漏检 |
| F1分数 | 精准率与召回率的调和平均 | 2·Precision·Recall/(P+R) | 综合评估 |
| ROC-AUC | 灵敏度vs特异性权衡 | 曲线下面积 | 总体性能 |

---

## 🚀 快速开始

### 最小可行提交

```bash
# Q3: 实现并运行笔记本
cd Code/Q3_code
jupyter notebook Q3_LR_self.ipynb
# → 运行所有单元格，保存输出

# Q4: 运行欺诈检测
cd ../Q4_code
pip install -r requirements.txt
python Q4.py
# → 检查输出和生成的图表
```

### 验证输出

**Q3应生成:**
- `Q3_LR_log_loss.png` - 日志损失vs维度
- `Q3_LR_01_loss.png` - 0-1损失vs维度

**Q4应生成:**
- `Q4_roc_curves.png` - ROC曲线对比
- 控制台输出：性能对比表格

---

## 📚 文档文件

每个问题都有详细的实现指南：

### [Q3 实现指南](Q3_code/IMPLEMENTATION_README.md)
- 完整的问题描述
- 梯度下降算法细节
- 逐步实现说明
- 调试与常见问题
- 预期结果示例

### [Q4 实现指南](Q4_code/IMPLEMENTATION_README.md)
- 数据集和问题描述
- 代码结构详解
- 每个模型的解释
- 类不平衡处理方法
- 指标解释与最佳实践

### [理论背景](Q3_code/Q3_theory.md)
- 边界和几何直觉
- 双下降现象解释
- 最大边界原理
- 隐含偏差理论

---

## ⚠️ 常见问题

### Q3: 梯度下降不收敛？

**检查:**
```python
# 1. 步长计算
spectral_norm = np.linalg.norm(X, 2)  # 应该正确
eta = 1.0 / (spectral_norm**2 / (4.0 * n) + 1.0 / C)

# 2. 梯度计算
grad = (X.T @ (sigmoid(X @ w) - y)) / n + (1.0 / C) * w

# 3. 监控损失
for t in range(max_iter):
    loss = compute_loss(X, y, w, C)
    if t % 100 == 0:
        print(f"iter {t}: loss = {loss}")
```

### Q4: 模型性能出乎意料？

**检查:**
1. 类不平衡处理是否启用？
2. `stratify=y` 是否在train_test_split中？
3. StandardScaler.fit_transform是否正确？
4. random_state是否设为42？

### 两个文件都提示导入错误？

```bash
# 检查依赖项
python -m pip list | grep -E "(numpy|pandas|scikit|scipy)"

# 重新安装
pip install --upgrade numpy pandas scikit-learn scipy matplotlib
```

---

## 📦 提交清单

在提交前检查：

### Q3 文件
- [ ] `Q3_code/Q3_LR_self.ipynb` - 已完成实现
- [ ] `Q3_code/IMPLEMENTATION_README.md` - 提供实现指南
- [ ] `Q3_code/Q3_theory.md` - 理论背景
- [ ] 笔记本已运行并保存输出

### Q4 文件
- [ ] `Q4_code/Q4.py` - 主脚本
- [ ] `Q4_code/Q4.py` 已运行无错误
- [ ] `Q4_code/Q4_data.arff` - 数据文件
- [ ] `Q4_code/requirements.txt` - 依赖清单
- [ ] `Q4_code/IMPLEMENTATION_README.md` - 实现指南
- [ ] `Q4_roc_curves.png` - 可视化输出

### 文档
- [ ] 两个README都已审阅
- [ ] 理论说明清晰
- [ ] 代码注释完善
- [ ] 结果可解释

---

## 📞 支持资源

### 相关文档
- [作业规范](../assign02.txt)
- [Q3 理论分析](Q3_code/Q3_theory.md)
- [Q4 详细指南](Q4_code/IMPLEMENTATION_README.md)
- [整体项目README](../README.md)

### 外部资源
- Scikit-learn文档: https://scikit-learn.org
- NumPy文档: https://numpy.org
- Matplotlib教程: https://matplotlib.org

---

## ✨ 提交建议

1. **逐个测试:** 先在本地运行，确保无错误
2. **保留输出:** 不要删除生成的图表和结果
3. **记录时间:** 注意Q4可能需要较长时间运行（大数据集）
4. **验证可重现性:** 改变random_seed验证其他运行是否给出接近结果
5. **清理代码:** 移除调试输出和临时变量

---

**最后更新:** 2026年4月30日  
**提交截止:** 2026年5月1日 下午5:00  
**学号:** 49109706

祝提交顺利！🎉
