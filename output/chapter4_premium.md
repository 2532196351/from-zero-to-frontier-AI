# 第 4 章 · 经典机器学习

> **一句话**：深度学习没替代经典 ML，反而**至今 90% 的工业表格数据系统在跑 XGBoost / LightGBM**。本章建立的"偏差-方差 / 交叉验证 / 模型选择"思维方式，是后续所有深度学习章节的"母版"。

---

## 学习目标

- **L1** 区分**监督 / 无监督 / 半监督 / 自监督 / 强化学习** 五种范式；
- **L2** 推导逻辑回归 / SVM / 决策树的损失与梯度；
- **L3** 解释 Bagging vs Boosting 的偏差-方差差异，选用 XGBoost / LightGBM；
- **L4** 用贝叶斯网络表达条件独立结构；
- **L5** 设计 K 折 / 时间序列交叉验证，避开 4 种常见数据泄漏。

## 本章导读

§4 是后续所有深度学习概念的"母版"——偏差-方差、过拟合、正则化、模型选择，**先在浅层模型上学透，到深度学习时只是换了模型而已**。本章 5 节：

- §4.1 监督 + 回归分类
- §4.2 无监督 + 聚类降维
- §4.3 集成学习 (Bagging / Boosting)
- §4.4 概率图模型 + 贝叶斯
- §4.5 模型选择 + 交叉验证 + 统计学习理论

## 前置知识 Checklist

- [ ] §2 全章数学基础；
- [ ] §3.1-3.2 损失 + 优化器；
- [ ] Python + scikit-learn 基础（可同步学）。

---

## 4.1 监督学习：回归与分类

![Fig 4.1](figures/png/fig_4_1_paradigms.png)

**Fig 4.1 ｜** 五种学习范式 + 现代 AI 系统的多范式融合。

### 主线故事

#### 五种学习范式

> **▎定义 4.1.1 — 五种范式**
>
> - **监督**: (x, y) 标注对 → 学 f: x → y
> - **无监督**: 只有 x → 找结构 (聚类、降维)
> - **半监督**: 少 (x,y) + 大量 x → 用 unlabel 辅助
> - **自监督**: 让数据本身定义 y (LLM next-token 预测)
> - **强化**: (s, a, r) 序列 → 学策略 π

#### 监督学习：回归与分类

| 类型 | 输出 | 损失 | 代表算法 |
|---|---|---|---|
| **回归** | 连续值 | MSE, MAE, Huber | 线性回归, 树回归 |
| **二分类** | 0/1 | Binary CE, Hinge | LR, SVM, 决策树 |
| **多分类** | one-hot | Softmax CE | LR, RF, XGBoost |
| **多标签** | multiple 0/1 | Element-wise BCE | 多模态分类 |
| **结构化输出** | 序列/图 | CRF, BCE 序列 | 命名实体识别 |

#### 逻辑回归：最简单也最重要

> **▎公式 4.1.1 — Logistic Regression**
>
> $$P(y=1|x) = \sigma(w^T x + b), \quad \sigma(z) = \frac{1}{1 + e^{-z}}$$
>
> 损失：Binary Cross-Entropy
> $$L = -\sum_i [y_i \log \hat{p}_i + (1 - y_i) \log(1 - \hat{p}_i)]$$

> **▎直觉 — LR 是凸的，所以训练永远收敛**
>
> Binary CE + sigmoid + 线性模型 = **凸优化问题**。任何初始化、任何 lr 都能收敛到全局最优。**这是 LR 至今仍是工业 baseline 的根本原因**——可预测、可解释、训练快、不需要调参。

### 本节要点
- 五种范式不互斥，现代 AI 是多范式融合 (ChatGPT = 自监督 + 监督 + 强化)；
- 任务类型决定损失函数选择；
- LR 是凸的，永远是好 baseline。

---

## 4.2 无监督学习：聚类、降维与密度估计

### 主线故事

#### 聚类：K-Means

> **▎算法 4.2.1 — K-Means (Lloyd 1957)**
>
> 1. 随机选 K 个中心 μ~k~
> 2. 把每个点分到最近中心
> 3. 把每个中心移到分到它的所有点的均值
> 4. 重复 2-3 直到不变
>
> 目标：最小化 $\sum_k \sum_{x \in C_k} \|x - \mu_k\|^2$

> **▎误区警告 — K-Means 的 4 个坑**
>
> 1. **K 怎么选**：肘部法 / Silhouette / Gap statistic
> 2. **对初始化敏感**：用 K-Means++ 智能初始化
> 3. **假设球形簇**：椭圆簇用 GMM
> 4. **对量纲敏感**：必须先 standardize

#### 降维：PCA

> **▎算法 4.2.2 — PCA via SVD**
>
> 数据 $X \in \mathbb{R}^{N \times d}$ 中心化后 SVD：$X = U \Sigma V^T$。
>
> 取 V 的前 k 列作为新基，$X_k = X V_k$ 是 k 维表示。
>
> **几何意义**：投影到方差最大的 k 个方向。**Eckart-Young 保证这是最优 rank-k 近似**。

#### 现代降维：t-SNE / UMAP

PCA 是线性，对非线性流形差。**t-SNE (van der Maaten 2008)** 保留局部邻域结构，是高维数据可视化的标准。**UMAP (McInnes 2018)** 比 t-SNE 快且保留全局结构更好。

> **▎例题 4.2.1 — Word2Vec 用 t-SNE 可视化**
>
> 30k 个 300 维词向量 → t-SNE 投到 2D → 可视化发现"king-queen-man-woman"形成平行四边形 → 证明 embedding 捕捉了语义关系。

### 本节要点
- K-Means 简单但 4 个坑，必须先标准化；
- PCA = SVD 找方差最大方向；
- t-SNE / UMAP 是非线性降维，可视化首选。

---

## 4.3 集成学习：Bagging / Boosting / 随机森林

![Fig 4.3](figures/png/fig_4_3_trees.png)

**Fig 4.3 ｜** 树模型三件套：单树 → Bagging (RF) → Boosting (XGBoost)。

### 主线故事

#### Bias-Variance 分解

总误差 = Bias² + Variance + Noise (irreducible)

- **简单模型**：高 bias，低 variance
- **复杂模型**：低 bias，高 variance

集成学习 = 在某一维度降低误差：

| 方法 | 训练方式 | 效果 |
|---|---|---|
| **Bagging** (Random Forest) | 并行多棵，bootstrap 采样 | **降 variance** |
| **Boosting** (AdaBoost / XGBoost) | 串行多棵，拟合残差 | **降 bias** |
| **Stacking** | 多模型 + meta-learner | 综合 |

#### 决策树

> **▎算法 4.3.1 — 决策树构造 (CART)**
>
> 递归地：
> 1. 对每个特征 + 每个可能阈值算 split gain (Gini / Entropy / MSE)
> 2. 选 gain 最大的 split
> 3. 把数据分到两子节点，递归
> 4. 停止条件：叶子样本 < min_samples 或 depth = max_depth

> **▎误区警告 — 单棵决策树极易过拟合**
>
> 不限 depth → 训练集 100% 准 → 测试集崩。**必须**剪枝或集成。

#### Random Forest (Breiman 2001)

并行训 N 棵树，每棵树：
- **Bootstrap**: 从训练集随机有放回抽样 N 个点
- **特征子集**: 每次 split 只考虑 √d 个特征 (而非全部 d 个)

预测时：分类投票 / 回归平均。**降 variance 的标准方法**。

#### Gradient Boosting：XGBoost / LightGBM

> **▎算法 4.3.2 — Gradient Boosting**
>
> 1. 用常数初始化 F~0~
> 2. 对 $m = 1, ..., M$：
>    - 算残差/伪残差 $r_i = -\partial L / \partial F(x_i)|_{F = F_{m-1}}$
>    - 训一棵树 h~m~ 拟合 r~i~
>    - $F_m = F_{m-1} + \gamma_m h_m$
> 3. 最终 $F_M = \sum_m \gamma_m h_m$

**XGBoost / LightGBM** 是 GBDT 的工业实现，加了：
- 正则化（叶子数 + 叶值平方）
- 二阶 Taylor 展开（用 Hessian 加速）
- 直方图算法 (LightGBM) → 速度提升 10×
- GPU 训练

> **▎例题 4.3.1 — Kaggle 表格数据 top-3**
>
> 2014-2024 Kaggle 表格比赛：**前 3 名几乎 100% 用 LightGBM / XGBoost** 或其与 NN 的 stacking。深度学习在表格上至今没赢过 GBDT (除非数据 > 10M)。

### 本节要点
- Bias-Variance 分解是 ML 核心；
- Bagging (RF) 降方差，Boosting (XGBoost) 降偏差；
- 工业表格数据：XGBoost / LightGBM 是事实标准。

---

## 4.4 概率图模型与贝叶斯学习

![Fig 4.4](figures/png/fig_4_4_bayes_net.png)

**Fig 4.4 ｜** 贝叶斯网络医疗诊断示例 DAG。

### 主线故事

#### 贝叶斯网络 (Bayesian Network)

> **▎定义 4.4.1 — Bayesian Network**
>
> 一个 DAG，节点 = 随机变量，有向边 = 因果依赖。联合分布分解为：
> $$P(X_1, ..., X_n) = \prod_i P(X_i | \text{Parents}(X_i))$$

> **▎例题 4.4.1 — 医疗诊断的因果链**
>
> Fig 4.4 的网络：
> $$P(\text{Smoker, LC, XRay}) = P(\text{Smoker}) P(\text{LC|Smoker}) P(\text{XRay|LC})$$
>
> 给定 XRay = positive，可用贝叶斯定理算后验：
> $$P(\text{LC}|\text{XRay}) = \frac{P(\text{XRay}|\text{LC}) P(\text{LC})}{P(\text{XRay})}$$
>
> 这就是医疗 AI 中"症状 → 疾病概率" 的标准推理框架。

#### 朴素贝叶斯

最简化：所有特征条件独立给定类别。
$$P(y | x_1, ..., x_d) \propto P(y) \prod_i P(x_i | y)$$

**至今在垃圾邮件分类、情感分析 baseline 中常用**——简单、快、不依赖标签量。

#### HMM、CRF：序列贝叶斯模型

| 模型 | 用途 | 已被替代 |
|---|---|---|
| **HMM** | 语音识别（pre-DL） | 被 RNN / Transformer 取代 |
| **CRF** | 命名实体识别 | 仍在低算力场景用 |

### 本节要点
- 贝叶斯网络 = DAG + 条件独立 + 联合分布分解；
- 朴素贝叶斯仍是简单基线；
- HMM/CRF 历史悠久，深度学习后退居二线。

---

## 4.5 模型选择、交叉验证与统计学习理论

![Fig 4.5](figures/png/fig_4_5_cv.png)
![Fig 4.6](figures/png/fig_4_6_bias_variance.png)

**Fig 4.5 ｜** K-fold (i.i.d.) vs Forward-chaining (时间序列) 交叉验证。
**Fig 4.6 ｜** 经典 U 形 vs 现代 Double Descent。

### 主线故事

#### K 折交叉验证

> **▎定义 4.5.1 — K-Fold CV**
>
> 把数据切 K 份。每次用 K-1 份训练，1 份验证。重复 K 次取平均。
>
> 典型 K = 5 或 10。**降低单次划分的随机性**。

#### 时间序列 CV

时间序列数据**绝不能**用标准 K-fold（数据穿越 → 性能虚高）。必须 **forward chaining**：每次用前 t 天训，t+1 天验。

#### 4 种常见数据泄漏

> **▎误区警告 — 数据泄漏 4 大坑**
>
> 1. **测试集进入训练**：标准化、特征选择必须只在 train fold 上 fit
> 2. **未来信息**：时间序列必须用 forward chaining
> 3. **同主体跨 split**：医疗数据按 patient 切，不按 image 切
> 4. **目标信息编码到特征**：如"是否客户" 编码进了 prediction 时不可知的字段

#### 模型选择的标准

| 准则 | 公式 | 何时用 |
|---|---|---|
| Train Loss | $L_{\text{train}}$ | 永远不用做模型选择 |
| CV Loss | average over folds | 标准做法 |
| AIC | $2k - 2 \log L$ | 经典统计模型 |
| BIC | $k \log n - 2 \log L$ | 更强的 sparsity 偏好 |
| Test Loss | held-out 一次 | 最终评估 |

#### 偏差-方差与 Double Descent

> **▎Deep Dive — Belkin 2019 Double Descent**
>
> 经典 U 形曲线告诉你"模型越复杂越过拟合"。但深度学习发现：**当参数量远超数据量后，test error 反而下降**（Fig 4.6b）。
>
> 解释：在 interpolation threshold（参数恰好能 fit 训练集）附近，模型陷入"最差泛化区"；继续扩大参数量后，无穷多解中优化器倾向选 "low norm" 的解 → 泛化好。
>
> 这是深度学习对传统统计学习理论 (VC 维) 的挑战。

#### PAC 学习简介

> **▎定理 4.5.1 — PAC Learning (Valiant 1984)**
>
> 一个概念类是 PAC 可学习，iff 存在算法在 poly(1/ε, 1/δ, d) 样本数内学出 error ≤ ε with prob ≥ 1-δ。
>
> 关键：样本复杂度 ∝ **VC 维 / ε²**

### 本节要点
- 交叉验证是模型选择的金标准；
- 时间序列必须 forward chaining，避免数据穿越；
- 4 大数据泄漏坑必须避免；
- 经典 U 形 → 现代 Double Descent 颠覆传统理论。

---

## 本章小结

1. **5 种学习范式** 不互斥，现代 AI 是多范式融合；
2. **LR 是凸的、永远 work**，仍是工业首选 baseline；
3. **K-Means / PCA / t-SNE** 是无监督三件套；
4. **Bagging (RF) 降方差，Boosting (XGBoost) 降偏差**；
5. **XGBoost / LightGBM 至今统治工业表格数据**；
6. **贝叶斯网络** 在小数据 + 可解释场景仍不可替代；
7. **交叉验证 + Bias-Variance 思维** 贯穿所有 ML 章节。

---

## 关键术语

| 中文 | English |
|---|---|
| 监督 / 无监督 / 半监督 / 自监督 / 强化 | Supervised / Unsupervised / Semi / Self / RL |
| 逻辑回归 | Logistic Regression |
| 支持向量机 | SVM (Support Vector Machine) |
| 核方法 | Kernel Method |
| K-Means / DBSCAN | (同名) |
| PCA / t-SNE / UMAP | (同名) |
| 决策树 / 随机森林 | Decision Tree / Random Forest |
| 梯度提升 (XGBoost/LightGBM) | Gradient Boosting |
| Bagging / Boosting / Stacking | (同名) |
| 贝叶斯网络 | Bayesian Network |
| 朴素贝叶斯 | Naive Bayes |
| HMM / CRF | Hidden Markov / Conditional Random Field |
| 交叉验证 (K-fold / Time-series) | Cross-Validation |
| 偏差-方差权衡 | Bias-Variance Tradeoff |
| Double Descent | 双下降 |
| PAC 学习 / VC 维 | PAC Learning / VC Dimension |
| AIC / BIC | Akaike / Bayesian Info Criterion |

---

## 延伸阅读

- Bishop. *Pattern Recognition and Machine Learning* (PRML, 2006) —— 最系统的 ML 教科书
- Hastie, Tibshirani, Friedman. *Elements of Statistical Learning* (open PDF) —— 统计视角
- scikit-learn 官方文档 —— 工程实战必读
- Chen & Guestrin (2016). *XGBoost: A Scalable Tree Boosting System*
- Ke et al. (2017). *LightGBM*
- Belkin et al. (2019). *Reconciling modern machine-learning practice and the classical bias–variance trade-off* (Double Descent)
- van der Maaten & Hinton (2008). *t-SNE*
- McInnes et al. (2018). *UMAP*

---

> **下一章预告 (§5 神经网络基础)**：现在你有了 ML 思维框架。下一章把视角从 SVM/树切到神经网络——本书后续所有深度学习内容的细胞。
