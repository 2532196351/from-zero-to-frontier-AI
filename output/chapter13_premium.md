# 第 13 章 · 强化学习、决策智能与具身 AI

> **一句话**：所有前面章节都假设有"标签"（监督）或"配对"（自监督）。**强化学习 (RL) 是唯一一类"从交互中学，只靠标量奖励"的范式**——它是 AlphaGo、机器人、RLHF 共同的数学根基。

---

## 学习目标

- **L1** 推导 Bellman 方程，并区分 V / Q / Advantage 三种价值函数；
- **L2** 实现 Q-Learning 与 REINFORCE 算法；
- **L3** 解释 PPO 的 clipping / GAE / 信任域作用；
- **L4** 区分 model-free vs model-based RL，并描述 Dyna / Dreamer 架构；
- **L5** 评估 sim-to-real 迁移的主要挑战 (Reality Gap / Domain Randomization)；
- **L6** 解释 RLHF / Reasoning RL 与传统 RL 的同与异。

## 本章导读

§13 是 §8 RLHF 与未来"具身智能"的数学准备。6 节：

- §13.1 MDP + Bellman 方程（数学起点）
- §13.2 Q-Learning vs SARSA（基于价值的方法）
- §13.3 Policy Gradient → Actor-Critic（基于策略的方法）
- §13.4 PPO 与现代 RL 工程
- §13.5 世界模型（Dreamer/MuZero）+ Model-based RL
- §13.6 具身智能 + Sim-to-Real

## 前置知识 Checklist

- [ ] §4 监督学习基础；
- [ ] §5 神经网络（policy / value network）；
- [ ] §8.4 PPO（已接触过 RL 应用）。

---

## 13.1 MDP + Bellman 方程：RL 的数学起点

![Fig 13.1](figures/png/fig_13_1_mdp.png)

**Fig 13.1 ｜** MDP 五元组 + 三种价值函数 (V / Q / A) 关系。

### 主线故事

#### MDP 五元组

> **▎定义 13.1.1 — Markov Decision Process**
>
> MDP = (S, A, P, R, γ):
> - **S**: 状态空间
> - **A**: 动作空间
> - **P(s'|s, a)**: 状态转移概率
> - **R(s, a)**: 奖励函数
> - **γ ∈ [0, 1]**: 折扣因子

#### Markov 性质

下一状态只依赖当前状态 + 动作，与历史无关：
$$P(s_{t+1} | s_t, a_t, s_{t-1}, a_{t-1}, ...) = P(s_{t+1} | s_t, a_t)$$

> **▎直觉 — Markov 是简化假设**
>
> 真实世界很多任务**不是** Markov 的（你的健康状态依赖过去几十年）。**RL 工程中的常见做法**：把历史 K 步压成一个 "state representation"（如 RNN/Transformer 的 hidden state），让"扩展状态"满足 Markov 性。

#### 三种价值函数

| 价值 | 定义 |
|---|---|
| **V^π^(s)** | 从 s 起按 π 走的期望累积折扣奖励 |
| **Q^π^(s, a)** | 在 s 做 a 后按 π 走的期望累积 |
| **A^π^(s, a)** | Q − V，"比平均好多少" |

#### Bellman 方程：递归关系

> **▎定理 13.1.1 — Bellman 最优方程**
>
> 最优价值满足递归：
> $$V^*(s) = \max_a \left[R(s, a) + \gamma \sum_{s'} P(s'|s, a) V^*(s')\right]$$
>
> Q 版本：
> $$Q^*(s, a) = R(s, a) + \gamma \sum_{s'} P(s'|s, a) \max_{a'} Q^*(s', a')$$
>
> **这是所有 RL 算法的数学起点**。值迭代、Q-Learning、Policy Iteration 都是这个方程的不同求解方式。

> **▎例题 13.1.1 — 一个 5×5 网格世界**
>
> 玩家在 5×5 网格找出口，每步 -1 reward，到出口 +10。γ = 0.9。
>
> 用 Bellman 方程迭代求解 V*：
> 1. 初始化 V~0~(s) = 0
> 2. V~k+1~(s) = max_a [R(s,a) + γ Σ P V~k~(s')]
> 3. 收敛后 V*(s) 就是从 s 出发的最优期望累积奖励
>
> 这就是 **value iteration**。小问题可以严格解，大问题需要近似（神经网络）。

### 本节要点
- MDP 是 RL 的数学语言；
- Markov 性是简化，真实任务需要 "state representation"；
- V / Q / A 是三种价值函数；
- Bellman 方程是所有 RL 算法的数学起点。

---

## 13.2 Q-Learning vs SARSA：基于价值的 RL

![Fig 13.2](figures/png/fig_13_2_qlearning.png)

**Fig 13.2 ｜** Q-Learning (off-policy) vs SARSA (on-policy)。一字之差，离线/在线 RL 分水岭。

### 主线故事

#### Q-Learning 更新规则

> **▎公式 13.2.1 — Q-Learning Update**
>
> $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[r + \gamma \max_a Q(s_{t+1}, a) - Q(s_t, a_t)\right]$$
>
> **关键**：用 max_a 计算 next value，**与实际行动的 next action 无关**。

#### SARSA 更新规则

> **▎公式 13.2.2 — SARSA Update**
>
> $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[r + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)\right]$$
>
> **关键**：用实际的 a~t+1~（同样 ε-greedy 选的），与行动 policy 一致。

#### Off-policy vs On-policy

| | Q-Learning | SARSA |
|---|---|---|
| 类型 | Off-policy | On-policy |
| 行动 policy | ε-greedy | ε-greedy |
| 学习 policy | greedy (target) | ε-greedy (与行动相同) |
| 能用 Replay Buffer | ✓ | ✗ |
| 能用离线数据 | ✓ | ✗ |
| 探索风险下表现 | 乐观 (估计最优) | 保守 (估计真实) |

> **▎直觉 — 悬崖问题**
>
> 经典例子：智能体走悬崖边缘。
> - SARSA: 学到"远离悬崖" (保守路径)
> - Q-Learning: 学到"沿悬崖最短路" (乐观估计)
>
> 实践中：**Q-Learning 乐观会高估，但能复用离线数据 → 工业首选**。

#### DQN：把 Q 函数变成神经网络

> **▎算法 13.2.1 — Deep Q-Network (Mnih 2015)**
>
> 1. 用神经网络 Q_θ(s, a) 替代表格 Q
> 2. **Replay Buffer**: 存储 (s, a, r, s') 经验
> 3. **Target Network**: 用一个 frozen 副本 Q_φ 算 target，防止"追自己的尾巴"
> 4. Loss = MSE(Q_θ(s,a), r + γ max_a Q_φ(s', a))
>
> Atari 50+ 游戏达到人类水平 → 深度强化学习的开山之作。

### 本节要点
- Q-Learning (off-policy) vs SARSA (on-policy) 一字之差；
- Off-policy 能用 Replay Buffer + 离线数据 → 工业首选；
- DQN = Q-Learning + 神经网络 + Replay + Target Net。

---

## 13.3 Policy Gradient + Actor-Critic：基于策略的 RL

![Fig 13.3](figures/png/fig_13_3_actor_critic.png)

**Fig 13.3 ｜** REINFORCE 纯 PG vs Actor-Critic + baseline 降方差。

### 主线故事

#### Policy Gradient 思想

直接参数化 policy π_θ(a|s)，**对 θ 求梯度优化期望累积奖励**：

> **▎定理 13.3.1 — Policy Gradient Theorem**
>
> $$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot R_t\right]$$
>
> 直观：把概率往"高回报 action"的方向推。

#### REINFORCE (Williams 1992)

最简版本：跑完一条 trajectory → 用整条 return G~t~ 更新。

> **▎误区警告 — REINFORCE 的痛点**
>
> G~t~ 高方差 → 训练剧烈震荡。两个改进：
> 1. **减去 baseline b(s)**：$\nabla_\theta \log \pi \cdot (G_t - b(s))$。减去 baseline 不改变期望梯度但显著降方差。
> 2. **用 V(s) 当 baseline → Advantage**：A = G - V。这就引出 Actor-Critic。

#### Actor-Critic 框架

| 角色 | 学什么 | 用什么 |
|---|---|---|
| **Actor π_θ** | policy | Policy Gradient |
| **Critic V_φ** | 价值函数 | TD learning |

每步用 Critic 算 advantage $A = r + \gamma V(s') - V(s)$，Actor 用 A 更新策略。

#### GAE: Generalized Advantage Estimation

> **▎公式 13.3.1 — GAE (Schulman 2016)**
>
> $$A_t^{\text{GAE}} = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}$$
>
> 其中 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$。
>
> λ 是 GAE 参数 (典型 0.95)：在 bias (λ→0) 与 variance (λ→1) 之间权衡。

> **▎例题 13.3.1 — A3C 训练 Atari**
>
> A3C (Asynchronous Advantage Actor-Critic, Mnih 2016):
> - 16 个 worker 并行跑环境
> - 每个 worker 维护 actor + critic
> - 异步更新全局参数
>
> 这是把 RL 推到工业规模的关键工程突破。

### 本节要点
- Policy Gradient 直接对 π 求梯度；
- REINFORCE 简单但高方差 → Baseline / Advantage 修正；
- Actor-Critic = PG + value baseline；
- GAE 是 actor-critic 的标准 advantage 估算。

---

## 13.4 PPO 与现代 RL 工程

![Fig 13.4](figures/png/fig_13_4_ppo_clip.png)

**Fig 13.4 ｜** PPO Clipping：把策略变化锁在信任域 [1-ε, 1+ε]。

### 主线故事

> **▎定理 13.4.1 — PPO Clipped Surrogate (Schulman 2017)**
>
> $$L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t \hat{A}_t, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) \hat{A}_t\right)\right]$$
>
> 其中 $\rho_t = \pi_\theta(a_t|s_t) / \pi_{old}(a_t|s_t)$, ε 典型 0.2。

#### 为什么 clip？

> **▎直觉 — clipping 是"信任域"的简单实现**
>
> 传统 TRPO (Schulman 2015) 用二阶 KL 约束实现信任域 → 数学复杂 + 计算贵。
>
> PPO 用 first-order clip 实现："新旧 policy 概率比超过 [1-ε, 1+ε] → 梯度截断" → 简单高效，是 RLHF / Reasoning RL 默认。

#### PPO 工程实践

```python
# 简化 PPO 训练循环
for iter in range(N):
    # 1. Rollout: 用当前 policy 跑 K 个 episode
    trajs = rollout(policy, env, K)

    # 2. 算 advantage 用 GAE
    advs = compute_gae(trajs, value_net, gamma, lam)

    # 3. 多 epoch SGD 更新
    for epoch in range(4):
        for batch in trajs:
            ratio = exp(log_pi(batch.a) - batch.old_log_p)
            clip_ratio = clip(ratio, 1-eps, 1+eps)
            loss_pi = -min(ratio * advs, clip_ratio * advs).mean()
            loss_v = (value_net(batch.s) - batch.returns).pow(2).mean()
            loss = loss_pi + 0.5 * loss_v - 0.01 * entropy
            loss.backward(); optimizer.step()
```

#### PPO 在不同领域

| 领域 | PPO 角色 |
|---|---|
| Atari / MuJoCo | 经典 RL benchmark |
| **RLHF** | LLM 对齐核心 (InstructGPT, ChatGPT) |
| **Robotics** | OpenAI Dactyl, Boston Dynamics |
| **DeepSeek-R1** | GRPO (PPO 简化版) 用于推理 RL |

> **▎Deep Dive — GRPO: DeepSeek 简化版**
>
> GRPO (Group Relative Policy Optimization) 去掉 value network：
> - 一组 K 个 samples 之间相对排序 → advantage
> - 不需 critic → 显存省半
> - 适合 reasoning RL 中"答对/答错"的离散 reward

### 本节要点
- PPO clipping 是"信任域"的简单高效实现；
- ε = 0.2 是 sweet spot；
- 多 epoch SGD on same rollout 是工程提速关键；
- GRPO 是 PPO 的简化变体，DeepSeek-R1 用。

---

## 13.5 世界模型与 Model-based RL

![Fig 13.5](figures/png/fig_13_5_world_model.png)

**Fig 13.5 ｜** Dreamer / MuZero：在脑海里规划，少量真实交互。

### 主线故事

#### Model-free vs Model-based

| | Model-free | Model-based |
|---|---|---|
| 学 | 直接学 V/Q/π | 学环境模型 P, R |
| 样本效率 | 低 (需百万级交互) | **高** (10-100× 提升) |
| 收敛 | 稳 | 受模型误差影响 |
| 代表 | DQN, PPO | Dreamer, MuZero |

#### Dreamer (Hafner 2020-2023)

> **▎算法 13.5.1 — Dreamer**
>
> 三个组件：
> 1. **Encoder φ**: obs → latent z
> 2. **World Model**: p(z' | z, a), r(z, a)
> 3. **Policy π_θ(a | z)**
>
> 训练流程：
> - 真实交互少量 → 训 encoder + world model
> - 在 world model 内 "imagined rollouts" 训 policy
> - 真实 + 想象数据混合

**关键优势**：样本效率高 → 适合机器人 / 实验昂贵的任务。

#### MuZero (Schrittwieser 2020)

DeepMind 把 AlphaGo Zero 思想用到任意 MDP：**不知道游戏规则也能学规则**。在 Atari + 围棋 + 国际象棋上达到 SOTA。

> **▎直觉 — Dreamer/MuZero 是 LLM 时代值得复习的方向**
>
> LLM 内部隐含一个"语言世界模型"。把它和 Dreamer 类思想结合 → "虚拟环境中规划 + 真实环境验证" → 可能是未来 AGI 路径之一。

### 本节要点
- Model-based RL 用 world model 提升样本效率 10-100×；
- Dreamer = encoder + world model + policy；
- MuZero 是规则未知场景的代表；
- 与 LLM 结合是未来方向。

---

## 13.6 具身智能与 Sim-to-Real

![Fig 13.6](figures/png/fig_13_6_sim2real.png)

**Fig 13.6 ｜** Sim-to-Real：跨过现实鸿沟的 4 大策略。

### 主线故事

#### 具身智能 (Embodied AI)

智能体必须**有物理身体 + 与真实世界交互**。机器人、自动驾驶都属于。

#### Reality Gap

仿真训出来的策略，**到真实环境往往直接崩**。原因：
- 传感器噪声 / 校准误差
- 物理参数（摩擦、质量、惯性）与 sim 不同
- 控制延迟
- 光照变化、磨损、温度
- "未建模"的环境因素

#### 四大对策

| 策略 | 思路 | 代表 |
|---|---|---|
| **Domain Randomization** | 训练时大量随机化 sim 参数 | OpenAI Dactyl, Boston Dynamics |
| **System Identification** | 测真实参数，精调 sim | 传统机器人 |
| **Few-shot Fine-tuning** | sim 预训 + 少量真实样本微调 | 大多商业方案 |
| **Sim-to-Real Co-training** | 联合训 sim + real | RT-2, OpenVLA |

#### 视觉-语言-动作模型 (VLA)

2023+ 趋势：**把 VLM 接到机器人控制**。

| 模型 | 特点 |
|---|---|
| RT-2 (Google 2023) | VLM + 动作 token 化 |
| OpenVLA (2024) | 开源 VLA，可在消费 GPU 微调 |
| π0 / π0.5 (Physical Intelligence) | 大规模机器人基础模型 |

> **▎例题 13.6.1 — Tesla FSD 怎么处理 sim-to-real？**
>
> Tesla 走 **"数据飞轮"** 路线（非纯仿真）：
> - 数百万辆量产车每天收集真实路况数据
> - shadow mode 在车上跑新模型，对比人类决策
> - 罕见场景人工标注 + 重训
> - **避免 sim-to-real gap 的根本方法是直接用真实数据训练**
>
> 这与传统机器人公司（强调仿真）路线分歧明显，反映"数据规模 vs 仿真精度"的不同信仰。

> **▎误区警告 — 具身智能比 LLM 难得多**
>
> LLM 错了：用户重试。机器人错了：可能伤人、损坏。**安全 + 可靠性的标准比 LLM 高 2-3 个数量级**，这是为什么 humanoid robot 商业化到 2026 仍未真正爆发。

### 本节要点
- Reality Gap 是具身智能的根本挑战；
- Domain Randomization 是最常用对策；
- VLA (视觉-语言-动作) 是 2023+ 主流路线；
- 安全要求让机器人商业化比 LLM 慢得多。

---

## 本章小结

1. **MDP + Bellman** 是所有 RL 算法的数学起点；
2. **Q-Learning (off-policy) vs SARSA (on-policy)** 是核心范式分水岭；
3. **Actor-Critic + GAE** 是当代 PG 标准实现；
4. **PPO Clipping** 是简化的信任域，RLHF / Reasoning RL 都用；
5. **World Model (Dreamer/MuZero)** 提升样本效率 10-100×；
6. **Sim-to-Real** 是具身智能的根本挑战，Domain Randomization + VLA 是当代答案。

---

## 关键术语

| 中文 | English |
|---|---|
| 马尔可夫决策过程 | MDP |
| 价值函数 (V/Q/A) | Value / Q / Advantage |
| Bellman 方程 | (同名) |
| Q-Learning / SARSA | (同名) |
| DQN | Deep Q-Network |
| Replay Buffer / Target Network | (同名) |
| Policy Gradient | (同名) |
| REINFORCE | (同名) |
| Actor-Critic / A3C | (同名) |
| GAE | Generalized Advantage Estimation |
| PPO / TRPO / GRPO | (同名) |
| Model-based RL | 基于模型的 RL |
| World Model / Dreamer / MuZero | (同名) |
| 具身智能 | Embodied AI |
| Sim-to-Real | (同名) |
| Domain Randomization | 域随机化 |
| VLA | Vision-Language-Action |

---

## 延伸阅读

- Sutton & Barto. *Reinforcement Learning: An Introduction* (2nd ed.) —— RL 圣经
- Mnih et al. (2015). *Human-level control through deep reinforcement learning* (DQN)
- Schulman et al. (2017). *Proximal Policy Optimization* (PPO)
- Hafner et al. (2023). *DreamerV3*
- Brohan et al. (2023). *RT-2: Vision-Language-Action Models*
- Black et al. (2024). *π0: A Vision-Language-Action Flow Model*

---

> **下一章预告 (§14 MLOps)**：现在你有了模型 + RL 训练能力。下一章是**让模型真正进入生产**——并行训练、推理服务、模型压缩、监控反馈，是工业 AI 系统的命脉。
