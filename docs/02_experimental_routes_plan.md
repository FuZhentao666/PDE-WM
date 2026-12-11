# ICML 2027 冲刺计划大纲：PDE 世界模型（PDE-WM）四条差异化实验路线设计

> **文档定位**：基于 [`01_literature_survey.md`](01_literature_survey.md) 确立的五大科研空白，结合 **ICML 2027 官方截稿时间与两阶段审稿新政**，以及当前**两段式算力窗口（12 月 10–17 日 4–8× RTX PRO 5000 72GB 突发算力 + 12 月 18 日后双卡 RTX 4090 24GB 与单卡 RTX 5080 16GB 稳态算力）**，设计四条范式迥异、可独立冲刺顶会且完全避免与 2026 年 9–12 月已有工作撞车的实验路线供最终拍板。

---

## 1. ICML 2027 审稿新政与 43 天冲刺生存指南

根据 ICML 2027 官方发布的 Dates 与 Call for Papers（当前日期：**2026 年 12 月 10 日**）：

| 关键节点 | 官方时间（AoE） | 距今时间 | 对应任务状态 |
| :--- | :--- | :--- | :--- |
| **Phase-1 大显存突发期到期** | `2026-12-17` | **7 天** | 必须抢先完成轨迹生成、大显存基线与首轮 MVP Kill-Test |
| **建议 OpenReview 建号截止** | `2026-12-31` | 21 天 | 确认所有合著者 OpenReview 账号及互审资格（最多署 2 篇） |
| **投稿系统开放** | `2027-01-08` | 29 天 | 冻结主实验表与统计显著性（3–5 随机种子） |
| **摘要截稿（Abstract）** | **`2027-01-14`** | **35 天** | 定稿论文题目、贡献类型（Contribution Type）与 8 页结构框架 |
| **全文截稿（Full Paper）** | **`2027-01-22`** | **43 天** | 完成 8 页正文 + 无限制附录（证明/实验细节）+ 影响声明提交 |
| **一阶段拒稿通知（新政）** | `2027-02-23` | — | AC 与 SAC 初筛，明显不合格稿件直接一轮拒稿 |
| **最终录用通知 / 会议** | `2027-05-03` / `2027-07-31–08-06` | — | 巴西里约热内卢（支持可选线上/仅论文集收录） |

### 1.1 针对 ICML 2027“两阶段审稿 + 贡献类型标签”的投稿策略

1. **Contribution Type 选择建议**：四条路线均推荐主选 **`General`**（算法+理论+实证均衡，最不易在初筛因单一维度短板被归类淘汰）；若最终路线 B 偏重控制稳定性定理，亦可辅以扎实的数学证明作为卖点；**避免选 `Concept and Feasibility`**（极易被 Stage-1 当作初步想法淘汰）。
2. **8 页正文（Main Body）黄金篇幅预算**：
   - 第 1 页：摘要 + 引言（前两段即用 2026 年证据直击“为什么需要 PDE 世界模型而不是神经算子” + 图 1 架构与核心实证对比图）。
   - 第 2 页：形式化问题定义 + 与最近邻工作（如 `PDE-JEPA`、`PLatent`、`LGS`、`DiffPhyCon`）的显式边界表。
   - 第 3–4.5 页：方法论（核心公式、结构保证机制、测试时规划/同化算法伪代码）。
   - 第 5–6 页：理论分析（1 个核心定量定理 + 1 个结构/谱性质命题，全部完整证明放附录）。
   - 第 6.5–8 页：主实验（跨基准闭环控制/规划对比表 + 零样本/OOD/稀疏观测压力测试 + 关键机制消融 + 失败边界讨论）+ 简洁结论。
   - 正文之后（不计入 8 页）：致谢、强制性 Impact Statement、参考文献、完整数学证明与复现附录。
3. **Stage-1 初筛红线自检清单（AC/SAC 3 分钟速览通过标准）**：
   - [x] **无撞车硬伤**：引言与相关工作必须正面点名 `PDE-JEPA` (2609.34715)、`Audited Gradients` (2611.13203)、`PLatent` (2612.02247)、`LGS` (2602.11229) 等 2026 年最新论文并用定量指标拉开差距。
   - [x] **基准合规性**：全部采用社区公认主流基准（如 `FluidGym` ICML'26、`ControlGym` L4DC'24、`PDE Control Gym`、`DiffPhyCon Suite`），严禁只在自造玩具方程上验证。
   - [x] **理论与实证闭环**：理论界（Bound）中的关键量（如动作雅可比余弦对齐度 $\cos\theta$、离散功率平衡残差、谱畸变率）必须在实验消融中被显式测量并验证与下游性能的相关性。
   - [x] **多种子与误差棒**：所有主要对比必须汇报至少 3–5 个随机种子的均值与标准差/置信区间。

---

## 2. 四条差异化实验路线全景对比矩阵

| 对比维度 | **路线 A：`ActPDE-JEPA`** *(主推首选)* | **路线 B：`pH-PDE-WM`** *(理论与稀疏传感首选)* | **路线 C：`CF-FlowWM`** *(高上限生成/反事实赛道)* | **路线 D：`WorldAdapter-PDE`** *(借力基础模型赛道)* |
| :--- | :--- | :--- | :--- | :--- |
| **世界模型范式** | **预测表征型（Action-Conditioned JEPA）** | **物理结构状态空间型（Port-Hamiltonian Belief WM）** | **生成传输型（Async Flow-Forcing WM）** | **基础模型世界模型化适配（FM Adapter + Koopman）** |
| **核心创新（Why WM ≠ NO）** | 频谱分层 Band-Wise SIGReg + **切空间动作敏感度对齐** $\mathcal{L}_{\text{sens}}$ + 免解码零样本潜空间梯度混合 MPC | 无限维 **Port-Hamiltonian 潜算子** + 离散功率平衡保结构积分 + **特权-稀疏神经信念同化滤波** + 能量安全规划 | 动作条件**异步潜流强迫** + **精确可逆 ODE Pearl 反事实推理** + 潜空间共形安全引导（比像素扩散快 10–30×） | 冻结 `Poseidon`/`DPOT` 零初始化控制端口（**零灾难性遗忘**）+ **谱收缩双线性 Koopman 控制头** + 少样本 MPC |
| **2026 直接竞品与精确增量** | `PDE-JEPA` (被动无动作)；`LeWM` (各向同性破坏能谱且 SLIM 崩塌)；`Audited Gradients` (无免解码 MPC) | `PH-Dreamer` (仅限刚体 DMControl)；`PLatent` (仅反应式 SAC，无能量结构与测试时规划) | `LGS` (被动无动作与反事实)；`CL-DiffPhyCon` / `SafeDiffCon` (物理空间慢且非可逆因果) | `Poseidon`/`Walrus` (纯被动)；`2611` 遗忘论文 (LoRA 仍遗忘)；`2605.29283` (误差放大) |
| **理论支撑锚点** | 潜空间动作雅可比误差下的滚动优化次优性界；各向同性 vs 分带正则频谱畸变命题 | **严格离散无源性（Discrete Passivity）与长程非发散定理**；稀疏观测可观性耦合闭环稳定界 | 可逆流 ODE 驱动的反事实场 $L_2$/Wasserstein 误差界；动作条件流强迫收缩界 | 零初始化微扰保真与 $\ell_2$ 谱收缩滚动误差界；微扰算子少样本复杂度优势定理 |
| **主战标准基准** | `FluidGym` + `ControlGym` + `DiffPhyCon`（2D Smoke / 1D Burgers） | `ControlGym`（稀疏带噪）+ `PDE Control Gym`（边界）+ `FluidGym`（双圆柱/3D 尾流壁面传感） | `DiffPhyCon` / `SafeDiffCon` 套件 + `FluidGym` 强迫湍流 + `APEBench` 配对反事实 | `Poseidon-T/B` / `DPOT` $\to$ `FluidGym` + `PDE Control Gym` + `The Well` 2D 子集 |
| **算力匹配（12.10–17 突发 / 12.18+ 稳态）** | **极佳**：12.10–17 生成共享轨迹与伴随扰动集并跑重基线；12.18+ 在 **2×4090 / 5080** 上训练轻量 JEPA 与全消融 | **极佳**：12.10–17 生成特权-稀疏对比数据并跑 `DreamerV3` / `PLatent`；12.18+ 在 **4090 / 5080** 上迭代保结构求解器 | **重度吃满 12.10–17**：务必在 12.17 前用 4–8× PRO 5000 完成 `PhyVAE`、流主干与慢速扩散基线；12.18+ 在 4090 做引导与评估 | **好**：12.10–17 在 72GB 卡缓存 `Poseidon-B` 多尺度特征与跑全量微调/LoRA 基线；12.18+ 在 4090 训轻量适配器 |
| **43 天 ICML 2027 可行性** | **9.5 / 10（风险最低，最易成稿）** | **9.0 / 10（理论最厚实，中风险）** | **7.5 / 10（极度依赖 12.17 前跑通主干）** | **8.0 / 10（依赖开源权重与工程适配顺畅度）** |
| **若未赶上或二选一备选会议** | NeurIPS 2027（通常 5 月截稿） | L4DC 2027 / NeurIPS 2027 | NeurIPS 2027 / ICLR 2028 | NeurIPS 2027 / ICLR 2028 |

> **混合路线提示（可选选项 A+B：`pH-ActJEPA`）**：若你希望同时拥有路线 A 的“免解码快速测试时规划与动作梯度对齐”和路线 B 的“稀疏传感与能量无源性”，也可在选定路线后将 **Band-Wise Spectral JEPA + 动作敏感度对齐** 嵌入 **Port-Hamiltonian 潜转换算子** 中；但需注意工作量略增，建议仅在 12.17 前首轮验证跑通后再做叠加，以免 43 天内分散战线。

---

## 3. 路线 A 详细大纲：`ActPDE-JEPA` — 面向零样本 PDE 规划与控制的频谱-伴随对齐动作条件 JEPA 世界模型

> **推荐优先级：#1（最契合 43 天 ICML 2027 冲刺节奏、创新密度极高、工程可控）**

### 3.1 核心科研钩子与 Stage-1 叙事

2026 年下半年连续出现了两个看似独立、实则同源的瓶颈：
1. `PDE-JEPA`（2026 年 9 月）证明了掩码潜预测在物理参数表征上优于重构，但它完全是被动的、无法接收动作也无法规划。
2. `Audited Gradients`（2026 年 11 月）证明**预测相关性 $0.9996$ 的高精代理模型，动作梯度相关性仅 $0.459$**；同时 `arXiv:2610.03137`（2026 年 10 月）发现通用视觉 JEPA（`LeWM`）在动作仅影响局部区域的场景中，由于各向同性高斯正则（SIGReg）忽略动作可分辨模态，规划成功率暴跌至 **$3/1200$**。在流体边界喷射/局部强迫控制中，动作同样只作用于极少数自由度或局部波数模态！

因此，**`ActPDE-JEPA` 的核心主张**是：**连续 PDE 场的非重建世界模型要支持零样本测试时规划，潜空间必须同时满足“多尺度频谱保真”与“切空间动作敏感度对齐”，而非简单堆叠重构误差或各向同性高斯白化。**

### 3.2 形式化方法设计

```mermaid
flowchart LR
    X["物理场序列 u_t / 观测 y_t"] --> Enc["频谱分层编码器 E_theta (FFT/Wavelet 多带特征)"]
    Enc --> Reg["分带各向同性正则 L_Band-SIGReg (防坍缩且保能谱 E(k))"]
    Enc --> Zt["多尺度潜状态 z_t"]
    At["控制动作 a_t"] --> Aff["仿射半群潜转换: z_{t+1} = Phi_theta(z_t) + B_theta(z_t) a_t"]
    Zt --> Aff
    Aff --> Loss1["多步递归半群预测损失 L_semi"]
    Aff --> Loss2["切空间动作敏感度对齐 L_sens (对照可微/差分扰动方向)"]
    Aff --> Plan["测试时梯度混合潜空间 MPC (CEM + dJ/da 解析梯度)"]
    Goal["任意零样本目标 z_goal / 物理代价函数 c(z,a)"] --> Plan
    Plan --> Act["闭环执行最优动作序列 a_t*"]
```

1. **多尺度频谱分层编码与分带 SIGReg（Band-Wise SIGReg）**：
   将潜表征按物理空间频率或 Haar 小波尺度拆分为 $M$ 个正交频带 $z_t = [z_t^{(1)}, \dots, z_t^{(M)}]$。不同于 `LeWM` 将整条向量拉向同一方差的各向同性高斯（会抹平 PDE 惯性区能谱衰减律 $E(k) \propto k^{-\alpha}$），我们对每个频带内部做规范化 SIGReg，同时保留可学习的带间能谱包络权重 $\sigma_m^2$，防止高频数值噪声被等权重放大。
2. **控制仿射半群潜动力学（Control-Affine Semigroup Latent Operator）**：
   为兼容任意控制步长 $\Delta t$ 与快速梯度反传，采用控制仿射半群更新：
   $$
   \hat{z}_{t+1} = \Phi_\theta(z_t, \Delta t) + B_\theta(z_t, \Delta t)\, a_t, \qquad \hat{z}_{t+k} = \mathcal{T}_\theta(\hat{z}_{t+k-1}, a_{t+k-1})
   $$
   其中 $\Phi_\theta$ 满足时间演化半群自洽性，控制输入矩阵 $B_\theta(z_t)$ 显式编码状态依赖的控制权限（Actuation Authority）。
3. **切空间动作敏感度对齐损失（Tangent-Space Action-Sensitivity Alignment, $\mathcal{L}_{\text{sens}}$）**：
   **路线 A 最亮眼的创新点**。在离线数据集生成阶段（可利用 `FluidGym` 原生可微性或低成本短视界中心有限差分 $\delta a = \epsilon e_i$），记录成对的物理扰动响应差 $\Delta_\epsilon u_{t+h}^{(i)} = u_{t+h}(a + \epsilon e_i) - u_{t+h}(a - \epsilon e_i)$。训练时我们不强制解码，而是直接用目标编码器 $\bar{\mathcal{E}}_\theta$ 编码扰动后的真实状态，计算方向性余弦/切空间对齐：
   $$
   \mathcal{L}_{\text{sens}} = \sum_{h=1}^{H_s} \sum_{i=1}^{d_a} \left(1 - \cos\!\left(\frac{\partial \hat{z}_{t+h}}{\partial a_{t,i}},\; \frac{\bar{\mathcal{E}}_\theta(u_{t+h}(a+\epsilon e_i)) - \bar{\mathcal{E}}_\theta(u_{t+h}(a-\epsilon e_i))}{2\epsilon}\right)\right) + \lambda_{\text{IDM}} \mathcal{L}_{\text{IDM}}(z_t, z_{t+1}, a_t)
   $$
   同时辅以轻量级逆动力学辅助头 $\mathcal{L}_{\text{IDM}}$，从根本上避免局部小扰动动作模态在编码器中丢失。
4. **测试时零样本梯度混合潜空间 MPC（Gradient-Hybrid Latent MPC）**：
   由于 $\hat{z}_{t+H}$ 对 $a_{t:t+H-1}$ 具有已对齐的高保真解析雅可比，测试时收到**训练中从未见过的目标场** $u_{\text{goal}}$（编码为 $z_{\text{goal}}$）或新的代价权衡时，先通过 CEM 全局探索多峰候选序列，再以 **3–5 步潜空间 L-BFGS / Adam 梯度精修**（$O(\text{ms})$ 级，完全免解码！）输出当前步动作 $a_t^*$。

#### 核心算法伪代码

```text
Algorithm 1: ActPDE-JEPA Training & Zero-Shot Gradient-Hybrid Latent MPC
Input: Offline trajectories D = {(u_{0:T}, a_{0:T-1})} + paired local perturbations {(u_{t+h}^{+/-}, eps e_i)}
1. Training Phase (Offline, Reward-Free):
   For each minibatch of windows (u_{t:t+H}, a_{t:t+H-1}):
     z_k = E_theta(u_{t+k})   # multi-band spectral/wavelet latent tokens
     Rollout hat_z_{k+1} = Phi_theta(hat_z_k) + B_theta(hat_z_k) a_{t+k}
     Compute L_semi = sum_k || hat_z_k - sg(z_k) ||^2
     Compute L_Band-SIGReg on {z_k^{(m)}}_{m=1}^M
     Compute L_sens aligning d(hat_z_{t+h})/da with encoded tangent finite-diff targets
     Compute L_IDM predicting a_t from (z_t, z_{t+1})
     Update theta minimizing L_semi + alpha * L_Band-SIGReg + beta * L_sens + gamma * L_IDM
2. Zero-Shot Test-Time Control (Online, Arbitrary Goal z_goal or Cost c_test):
   At each step t:
     Encode current observation z_t = E_theta(u_t) (and z_goal = E_theta(u_goal) if goal-conditioned)
     Sample N candidate action sequences via CEM in latent space using T_theta
     Refine top-K elites with M gradient steps using analytic d(J_H)/da_{t:t+H-1}
     Execute a_t^* = a_{t:t+H-1}^*[0], observe u_{t+1}, replan (Receding Horizon)
```

### 3.3 理论分析锚点（贴合 ICML 审稿偏好）

- **定理 1（潜空间动作雅可比对齐误差下的滚动优化次优性界）**：假设潜空间目标代价 $c_z$ 对状态满足 $L_c$-Lipschitz、真动力学与潜转换的局部单步逼近误差上界为 $\epsilon_{\text{dyn}}$，且潜空间动作梯度 $\hat{g}_a$ 与真实物理伴随梯度 $g_a$ 在局部光滑常数为 $L$ 的域内满足方向角对齐 $\cos\theta(\hat{g}_a, g_a) \ge \tau > 0$，则由梯度混合潜空间 MPC 产生的闭环策略 $\pi_{\text{WM}}$ 与真实最优控制 $\pi^*$ 的 $H$-步性能差距满足：
  $$
  J_H(\pi_{\text{WM}}) - J_H(\pi^*) \le \mathcal{O}\!\left(\sum_{k=0}^{H-1} \gamma_z^k \epsilon_{\text{dyn}}\right) + \mathcal{C}(L) \cdot \left(1 - \tau^2\right) \|g_a\|^2
  $$
  *物理意义*：定量解释了为什么仅把 $\epsilon_{\text{dyn}}$ 降到极低（如 `0.9996` 预测相关）但 $\tau$ 很低（`0.459`）时控制依然崩溃，以及 $\mathcal{L}_{\text{sens}}$ 如何通过直接抬高 $\tau \to 1$ 收紧控制次优界。
- **命题 2（各向同性白化 vs. 分带正则的频谱条件数畸变）**：分析当 PDE 解场呈现幂律谱衰减 $\lambda_k \propto k^{-\alpha}$ 时，强制各向同性白化如何将 $\mathcal{O}(k^{\alpha/2})$ 的高频误差放大率注入动作雅可比，而分带 SIGReg 在保证非坍缩下界的同时维持算子谱条件数有界。

### 3.4 完整实验矩阵与算力分配

- **基准套件**：
  1. `FluidGym`（ICML 2026）：2D 圆柱尾流减阻（$Re=100$ 层流与更高雷诺数变体）、Fluidic Pinball（多智能体三圆柱协调控制）、2D 强迫湍流能量调制。
  2. `ControlGym`（L4DC 2024）：1D Burgers（低黏滞激波区）、1D 混沌 Kuramoto-Sivashinsky（8 执行器）、1D 对流扩散反应（CDR）。
  3. `DiffPhyCon` 标准化任务：1D Burgers 边界/初值控制、2D 不可压烟雾目标入桶控制（评估“从未见过的目标桶位置”零样本泛化）。
- **核心对比基线**：
  - 被动神经算子 + MPC：`FNO-MPC`、`DeepONet-MPC`、`U-Net-MPC`
  - 被动/通用 JEPA 世界模型：`PDE-JEPA + Action`（给 `2609.34715` 加上动作条件的直接消融对照）、`LeWM-PDE`（直接迁移 `2603.19312`）、`DINO-WM`（冻结视觉特征基线）
  - 经典 MBRL 与 Model-Free RL：`TD-MPC2`、`DreamerV3`、`PPO`、`SAC`
  - 扩散控制强基线：`DiffPhyCon` / `CL-DiffPhyCon`
- **评估指标**：控制总收益 / 减阻率（%）；**动作梯度余弦相似度审计（Held-out $\cos\theta$ & 符号一致率）**；**零样本未见目标（Unseen Goal / Cost Weight）成功率**；OOD 雷诺数/黏滞系数迁移误差；单步规划延迟（ms/step）；能谱误差 $E(k)$。
- **核心消融（6 组）**：（1）去 $\mathcal{L}_{\text{sens}}$；（2）去 $\mathcal{L}_{\text{IDM}}$；（3）各向同性 SIGReg vs 分带 SIGReg；（4）仅 CEM vs 仅梯度 vs CEM+梯度混合；（5）成对扰动样本比例扫描（$1\%, 5\%, 10\%, 20\%$）；（6）潜维度与频带数敏感度。
- **双阶段算力部署**：
  - **12.10–12.17（4–8× PRO 5000 72GB）**：运行 `FluidGym` / `ControlGym` / `DiffPhyCon` 高保真环境生成离线轨迹 + 局部有限差分/可微扰动标签库；并行跑完重型基线 `PPO/SAC`（多环境交互）、`DreamerV3`、`DINO-WM`、`DiffPhyCon`；并在 **12.16 前**完成 Burgers + 圆柱尾流上的 `ActPDE-JEPA` MVP 验证。
  - **12.18–01.15（2× RTX 4090 24GB + 1× RTX 5080 16GB）**：在 4090 上精调多带架构与损失权重、完成全套 5 种子主表、6 组消融、OOD $Re$ 外推和推理耗时对比。
- **Day-7 Go/No-Go 门槛**：在 `FluidGym` 2D 圆柱尾流与 `ControlGym` KS 上，相比 `LeWM-PDE` 与 `PDE-JEPA+Action`，持有测试集动作梯度余弦对齐提升 $\ge 0.25$，且在未见目标/参数偏移上的闭环控制性能显著优于无规划基线与 `FNO-MPC`。

---

## 4. 路线 B 详细大纲：`pH-PDE-WM` — 面向部分可观测与能量安全 PDE 控制的无限维端口-哈密顿潜空间世界模型

> **推荐优先级：#2（理论含金量最高、直击工程级“稀疏传感器 + 安全”痛点）**

### 4.1 核心科研钩子与 Stage-1 叙事

实际物理系统控制面临双重硬约束：第一，测试时几乎永远**无法测量全场网格**（只能靠壁面 4–16 个带噪稀疏传感器）；第二，离线学出的世界模型在闭环规划时极易出现**模型利用（Model Exploitation）**与非物理能量发散。
近期工作各执一端：`PH-Dreamer`（2026 年 5 月）只针对有限维机器人关节与图像，没有 PDE 空间算子结构也没有稀疏滤波同化；`PLatent`（2026 年 12 月 1 日）在 `FluidGym` 用特权蒸馏让 4–16 个表面传感器恢复了 $98.1\%$ 减阻率，但它本质上是**固定奖励的反应式 SAC 策略，不具备结构化能量无源性，也不支持测试时 MPC 想象规划与零样本目标/约束切换**；同时，2026 年 12 月 8 日的 `arXiv:2612.11606`（附录 E）刚刚提出警告：**“纯粹靠构造保证稳定性的模型往往会欠拟合（Stability by construction underfits）”**。

**`pH-PDE-WM` 的破局点**：构建首个**面向无限维 PDE 场的离散无源 Port-Hamiltonian 信念空间世界模型**——既用训练期特权全场蒸馏出稀疏观测下的递归状态同化滤波器，又通过可调耗散矩阵 $R_\theta(z)$ 与无源结构积分器确保能量有界但不至于过度欠拟合强迫湍流，进而支持测试时安全想象与能量塑造规划！

### 4.2 形式化方法设计

```mermaid
flowchart LR
    Priv["训练期特权全场 u_t (仅训练可见)"] --> Target["目标物理编码器 -> 真相空间相坐标 q_t, p_t"]
    Sparse["部署期稀疏带噪传感器历史 y_{t-L:t}"] --> Filter["神经信念滤波器 q_phi(z_t | z_{t-1}, a_{t-1}, y_t)"]
    Filter --> Zt["信念潜相状态 z_t = (q_t, p_t) + 不确定度 Sigma_t"]
    Target -. "特权蒸馏对齐 + 动态一致性" .-> Filter
    At["控制动作 a_t"] --> PH["Port-Hamiltonian 潜算子: dz/dt = (J - R) dH/dz + G a_t"]
    Zt --> PH
    PH --> Int["离散梯度 / 隐式中点保结构积分器 (严格离散功率平衡)"]
    Int --> Znext["想象轨迹 z_{t+1:t+H} + 哈密顿能量 H(z)"]
    Znext --> SafeMPC["安全能量塑造规划 / 策略优化 (惩罚能量越界 + 不确定度)"]
```

1. **无限维降阶 Port-Hamiltonian 潜算子与防欠拟合参数化**：
   将压缩后的 PDE 场潜状态组织为带空间耦合模态的广义相坐标 $z_t \in \mathbb{R}^{2d}$，定义神经哈密顿量 $H_\theta(z) \ge 0$、反对称互联算子 $J_\theta(z) = -J_\theta(z)^\top$、对称半正定耗散算子 $R_\theta(z) = L_\theta(z) L_\theta(z)^\top \succeq 0$ 与端口输入映射 $G_\theta(z)$：
   $$
   \frac{\mathrm{d}z}{\mathrm{d}t} = \big(J_\theta(z) - R_\theta(z)\big)\nabla_z H_\theta(z) + G_\theta(z)\, a_t, \qquad y_{\text{port}}(z) = G_\theta(z)^\top \nabla_z H_\theta(z)
   $$
   为回应 `arXiv:2612.11606` 的“构造稳定导致欠拟合”质疑，在连续强迫流体场景中允许 $R_\theta(z)$ 仅约束在物理耗散子空间上，或叠加**有界外部强迫残差端口 $f_{\text{ext}}(z)$**，在保留精确功率平衡的同时保证拟合并行强迫非自治流。
2. **保结构离散梯度积分器（Discrete-Gradient Structure-Preserving Integrator）**：
   使用显式欧拉/RK4 会破坏能量几何；我们采用**隐式中点或两步 Gonzalez 离散梯度形式**（在低维潜相空间如 $2d \le 128$ 时单步牛顿/不动点迭代仅需 2–3 步、耗时亚毫秒）：
   $$
   \frac{z_{t+1} - z_t}{\Delta t} = \big(J_\theta(\bar{z}) - R_\theta(\bar{z})\big)\,\overline{\nabla}_z H_\theta(z_t, z_{t+1}) + G_\theta(\bar{z}) a_t
   $$
   利用离散梯度恒等式 $H_\theta(z_{t+1}) - H_\theta(z_t) = \langle \overline{\nabla}_z H_\theta, z_{t+1} - z_t \rangle$，直接推导出**精确离散时间功率平衡（无数值能量虚增）**。
3. **特权-稀疏神经信念同化滤波器（Informed pH-RSSM）**：
   训练期：利用全场或密集传感器作为特权信息学习干净的相空间目标 $z_t^{\text{priv}}$；同时训练一个仅输入**稀疏带噪传感历史与历史动作** $(y_{t-L:t}^{\text{sparse}}, a_{t-L:t-1})$ 的高斯/卡尔曼式信念滤波网络，在每步控制前融合先验推演 $\hat{z}_t$ 与新观测 $y_t$。
4. **能量证书驱动的安全想象规划（Passivity-Certified Safe Planning）**：
   规划时直接把学到的哈密顿量 $H_\theta(z_{t+k})$ 作为系统内禀 Lyapunov / 能量安全障碍，联合信念方差 $\mathrm{tr}(\Sigma_{t+k})$ 惩罚高不确定性区域，彻底遏制离线世界模型的幻觉发散与越界控制。

#### 核心算法伪代码

```text
Algorithm 2: pH-PDE-WM Privileged Belief Assimilation & Safe Energy-Shaping MPC
Input: Simulation/offline trajectories {(u_t^{priv}, y_t^{sparse}, a_t)}, safety threshold H_max
1. Privileged Phase-Space & pH-Operator Learning:
   Encode z_t^{priv} = E_priv(u_t^{priv}) and learn Hamiltonian H_theta >= 0, J_theta = -J_theta^T, R_theta >= 0, G_theta
   Rollout z_{t+1}^{hat} via discrete-gradient implicit midpoint step (2-3 fixed-point steps)
   Minimize multi-step latent consistency + energy-balance residual + decoded physical observable loss
2. Informed Sparse-Sensor Belief Filter Training:
   Filter prior (mu_{t|t-1}, Sigma_{t|t-1}) = Predict_pH(mu_{t-1}, Sigma_{t-1}, a_{t-1})
   Posterior update (mu_t, Sigma_t) = Update_KalmanNeural(mu_{t|t-1}, Sigma_{t|t-1}, y_t^{sparse})
   Distill posterior distribution q_phi(z_t | y_{<=t}^{sparse}, a_{<t}) toward privileged z_t^{priv}
3. Online Sparse-Sensing Closed-Loop Deployment (Only y_t^{sparse} available!):
   Assimilate new sensor packet y_t^{sparse} -> (mu_t, Sigma_t)
   Optimize a_{t:t+H-1}^* via differentiable latent MPC minimizing:
     sum_k [ task_cost(mu_{t+k}, a_{t+k}) + lambda_H * ReLU(H_theta(mu_{t+k}) - H_max) + lambda_u * tr(Sigma_{t+k}) ]
   Execute a_t^*[0] in physical PDE environment
```

### 4.3 理论分析锚点

- **定理 1（离散无源性与任意长时程非发散界）**：证明在上述离散梯度积分下，只要耗散矩阵 $R_\theta \succeq 0$ 且动作能量有界 $\|a_t\| \le A_{\max}$，潜空间哈密顿能量对任意推演步数 $H \to \infty$ 严格满足耗散不等式：
  $$
  H_\theta(z_{t+1}) - H_\theta(z_t) \le \Delta t \langle y_{\text{port}}, a_t \rangle - \Delta t \, \overline{\nabla}_z H_\theta^\top R_\theta(\bar{z}) \overline{\nabla}_z H_\theta \le \Delta t \langle y_{\text{port}}, a_t \rangle
  $$
  当 $a_t = 0$ 时 $H_\theta(z_t)$ 单调不增，从而严格排除自回归自由推演的指数爆炸（对比无约束 RSSM 与神经算子）。
- **定理 2（稀疏观测可观性耦合闭环稳定界）**：假设信念滤波估计误差 $\mathbb{E}[\|z_t - \hat{z}_t\|^2] \le \epsilon_{\text{obs}}(\mathcal{H}, \Sigma_v)$，导出闭环反馈控制下物理系统期望 Lyapunov 函数的稳态吸引域上界，明确给出“传感器数量/噪声 $\to$ 同化误差 $\to$ 控制性能退化”的定量标度律。

### 4.4 完整实验矩阵与算力分配

- **基准套件**：
  1. `FluidGym`（对标 `PLatent` `2612.02247`）：非混沌与混沌双圆柱尾流（全 200 传感器特权训练 $\to$ **仅 4 个表面传感器部署**）、3D 圆柱尾流 $Re=250$（2416 特权传感器 $\to$ **16 个表面传感器部署**）。
  2. `ControlGym`：Burgers、KS、CDR、Wave 方程（可原生调节传感器比例 $5\% / 10\% / 25\% / 100\%$ 与观测噪声 $\Sigma_v$）。
  3. `PDE Control Gym`：1D Transport、1D Reaction-Diffusion 与 2D NS **边界控制**（与 PDE Backstepping 解析最优解对比）。
- **核心对比基线**：
  - 结构化与通用 MBRL：`PH-Dreamer`（2605.18303 适配版）、`DreamerV3`、`TD-MPC2`
  - 2026 最强稀疏流体基线：**`PLatent`（2612.02247，特权反应式 SAC）**
  - 同化与控制基线：`DA-MIRL`（2025）、`FNO-MPC` + EnKF、`PPO/SAC`（全观测 Oracle vs 稀疏历史）、`PDE Backstepping` / `LQR`
- **评估指标**：全传感器恢复率（% of Oracle Drag Reduction）；能量越界/发散崩溃率（Blow-up Rate）；**测试时突然遮蔽/丢包 50% 传感器的鲁棒性**；**零样本切换控制目标（如从纯减阻切为稳升力或能量上限约束）**；相空间体积紧凑度与长时预测能量谱误差。
- **双阶段算力部署**：
  - **12.10–12.17（4–8× PRO 5000 72GB）**：运行 `FluidGym` 2D/3D 尾流全仿真并行采集特权-稀疏配对缓冲池；并行跑完重型强化学习基线 `PLatent`、`DreamerV3`、`PH-Dreamer`、Full-Obs Oracle `SAC/PPO`；在 12.17 前完成 KS + 双圆柱上的 `pH-PDE-WM` 核心收敛验证。
  - **12.18–01.15（2× RTX 4090 24GB + 1× RTX 5080 16GB）**：在 4090 上开展离散梯度步长、耗散子空间放缩（验证不过度欠拟合）、传感器丢包压力测试、零样本目标切换与 5 种子复现实验。
- **Day-7 Go/No-Go 门槛**：在双圆柱和 KS 稀疏传感任务上，原目标性能追平/超越 `PLatent`（恢复率 $\ge 98\%$），同时在**传感器突发丢包与未见安全约束/新目标切换**两项 `PLatent` 不具备的能力上展现显著绝对优势（且推演能量零爆炸）。

---

## 5. 路线 C 详细大纲：`CF-FlowWM` — 面向反事实物理干预与约束安全控制的潜空间异步流强迫世界模型

> **推荐优先级：#3（学术想象力与天花板极高；必须吃满 12.10–17 72GB 突发算力方可控风险）**

### 5.1 核心科研钩子与 Stage-1 叙事

2026 年的 `LGS`（`arXiv:2602.11229`）证明“Physics VAE + 流强迫（Flow Forcing）”能把长程 PDE 误差降一半并加速 $13\text{--}77\times$，但 `LGS` **仅做被动演化**；而西湖大学 `DiffPhyCon` / `CL-DiffPhyCon` / `SafeDiffCon`（2024–2025）虽然能做物理控制与安全约束，却直接在高维物理网格或小波空间去噪，采样步数多、难以实时闭环，且无法回答科学界极度关注的 **Pearl 第三层级反事实（Counterfactual）问题**——即在保持同一未知扰动/随机湍流外源噪声 $U$ 不变下，精确合成“如果当时换了一个边界控制序列 $a'$ 或改变物理参数 $\gamma'$，整个流场会怎样演化？”

**`CF-FlowWM` 的定位**：将流强迫生成求解器升维为**动作条件可逆潜流世界模型**，在一个统一流匹配 Transformer 中同时实现（1）4–8 步超快闭环 MPC 控制，（2）基于精确概率流 ODE 反演（Abduction）的物理反事实场生成，（3）潜空间共形/物理硬投影安全转向。

### 5.2 形式化方法设计

```mermaid
flowchart LR
    Field["历史物理场 u_{<=t} + 动作/物理干预 c_t=(a_t, gamma)"] --> VAE["物理守恒 VAE 编码器 (频谱+散度惩罚)"]
    VAE --> Zhist["潜轨迹 z_{<=t}"]
    Noise["外源隐变量 U (ODE 反演可得精确对应)"] --> ODE["动作条件异步流强迫 Transformer v_theta(z_tau, tau, c)"]
    Zhist --> ODE
    ODE -->|"正向快速积分 (4-8 NFE)"| Pred["多模态未来轨迹 + 反事实分支 z_{>t}^{do(a', gamma')}"]
    Pred --> Guide["潜空间障碍 / 共形安全分位数引导"]
    Guide --> Ctrl["闭环流控最优序列 a_t*"]
```

1. **物理结构保持 VAE（Physics-Preserving VAE）**：在标准重构与 KL 正则上加入频谱加权损失与可微物理守恒投影（如不可压速度场的旋度/散度自由投影层），将高维时空场压缩 $16\times\text{--}64\times$，使 4090/5080 在测试时能高速运行流积分。
2. **动作条件异步流强迫（Action-Conditioned Asynchronous Flow-Forcing）**：
   受 `CL-DiffPhyCon` 异步去噪与 `LGS` 金字塔流强迫启发，对预测窗口内每个未来帧 $k=1,\dots,H$ 分配**独立流时间** $\tau_k \in [0, 1]$，学习整流速度场（Rectified Flow Velocity）$v_\theta(z^{(\tau)}_{t+1:t+H}, \tau_{1:H} \mid z_{\le t}, a_{t:t+H-1}, \gamma)$：
   $$
   \frac{\mathrm{d} z_{t+k}^{(\tau_k)}}{\mathrm{d}\tau_k} = v_\theta^{(k)}\big(z^{(\tau)}_{t+1:t+H}, \tau_{1:H} \mid z_{\le t}, a_{t:t+H-1}, \gamma\big)
   $$
   训练时以逐渐递增的独立噪声水平暴露前缀帧（模拟自回归推演误差），从而在单次或少数 NFE（4–8 步 Euler/Heun）即可生成联合状态-动作轨迹或闭环自回归滚动，速度较像素扩散控制快一个数量级以上。
3. **三步 Pearl 反事实推理（Exact ODE Abduction $\to$ Intervention $\to$ Prediction）**：
   因为流匹配诱导了光滑确定的概率流 ODE，给定已观测的真实轨迹 $(u_{0:T}, a_{0:T-1}, \gamma)$：
   - **Abduction（反演）**：在观测条件 $(a, \gamma)$ 下沿流 ODE 反向积分（$\tau: 1 \to 0$），唯一还原外源初态潜噪声 $U = z^{(0)}$；
   - **Action（干预）**：将条件替换为反事实动作 $a' = \text{do}(a')$ 或参数 $\gamma' = \text{do}(\gamma')$；
   - **Prediction（预测）**：从**同一个** $U$ 出发正向积分，生成配对反事实物理场 $\hat{u}^{\text{CF}}$，严格保留非干预物理背景与随机扰动相干性。
4. **潜空间共形安全引导（Latent Conformal Safety Steering）**：在少步流积分的每一步引入在校验集上标定的共形安全分位数边界与控制障碍梯度，避免高代价物理空间求导。

#### 核心算法伪代码

```text
Algorithm 3: CF-FlowWM Closed-Loop Control & Pearl Counterfactual PDE Inference
1. Two-Stage Pretraining (Dec 10-17 on PRO 5000):
   Stage 1a: Train Physics-VAE (E, D) with spatial + spectral + divergence-free losses
   Stage 1b: Freeze (E, D); train Async Flow-Forcing Transformer v_theta with per-frame flow time tau_k ~ U[0,1]
             and input-noised context trajectories conditioned on actions a and PDE params gamma
2. Fast Closed-Loop Control (4-8 NFE):
   At control step t: encode history z_{<=t} = E(u_{<=t})
   Jointly integrate flow ODE with terminal/trajectory control cost + conformal safety barrier guidance
   Execute first action block a_t*, advance physical system, warm-start next window (Async Shifting)
3. Exact Counterfactual Field Synthesis:
   Given factual (u_{0:T}, a, gamma) -> reverse ODE integrate (tau: 1 -> 0) to abduct exogenous noise U = z^{(0)}
   Under intervention do(a', gamma') -> forward ODE integrate (tau: 0 -> 1) from SAME U -> decode D(z_{CF})
```

### 5.3 理论分析锚点

- **定理 1（基于可逆潜流 ODE 的反事实物理场误差界）**：若速度场网络 $v_\theta$ 对输入满足 $L_v$-Lipschitz 且与真连续流条件速度场的局部逼近误差为 $\epsilon_v$、VAE 重构误差为 $\epsilon_{\text{AE}}$，则“反演-干预-前向积分”所得反事实场与真反事实场的 $L_2$/Wasserstein 误差被显式界定为 $\mathcal{O}\!\big(\epsilon_{\text{AE}} + e^{L_v} \epsilon_v + \| \text{do}(a'-a)\|\big)$，并解释为什么非可逆扩散随机采样会产生额外反事实方差退化。
- **定理 2（异步动作条件流强迫的闭环收缩性）**：将 `LGS` 被动收敛界推广到存在动作扰动的闭环流强迫窗口，给出上下文加噪强度与滚动视界稳定性的充分条件。

### 5.4 完整实验矩阵与算力分配（严格依赖 12.17 前突发算力）

- **基准套件**：
  1. `DiffPhyCon / SafeDiffCon` 官方套件：1D Burgers、2D 不可压烟雾控制（PhiFlow）、2D 水母运动控制（直接对标 NeurIPS'24 / ICLR'25 / ICML'25 原装任务）。
  2. `FluidGym`：2D 强迫湍流（验证随机分叉流场与不确定性建模）。
  3. **配对反事实评测协议**：利用 `APEBench`（Exponax）+ `The Well` 2D 子集构造严格固定随机初场 $u_0$ 与固定强迫噪声但改变 $\nu / a(x,t)$ 的真值反事实轨迹对。
- **核心对比基线**：`DiffPhyCon`、`CL-DiffPhyCon`、`SafeDiffCon`、`WDNO`、`DiffusionPDE`、`LGS + Action`（给 `2602.11229` 加动作头对照）、`FNO-MPC`。
- **评估指标**：控制代价、安全约束违背率（%）、**单步闭环采样延迟与 NFE**、配对反事实相对 $L_2$ 误差 / CRPS / 高频能谱误差。
- **双阶段算力部署（关键生死线）**：
  - **12.10–12.17（4–8× PRO 5000 72GB，必须抢跑完成！）**：72GB 大显存并行跑完 `Physics-VAE` 预训练、多尺度流强迫 Transformer 训练，以及最慢的像素/小波扩散基线 `DiffPhyCon` / `CL-DiffPhyCon` / `SafeDiffCon` / `WDNO`；**12.17 前必须拿到可运行的潜流控制与反事实反演 Checkpoint**。
  - **12.18–01.15（2× RTX 4090 + 1× RTX 5080）**：基于冻结 VAE 与流主干，在 4090 上高速执行少步共形安全引导优化、反事实 ODE 反演验证、全基线耗时与 5 种子对齐评测（无需重训重型主干）。
- **Day-7 Go/No-Go 门槛（硬熔断线）**：如果在 **12 月 17 日 24:00** 前 `Physics-VAE` + `Async Flow-Forcing` 尚未在 2D 烟雾或 Burgers 上收敛到超越 `FNO-MPC` 的水平且未产生合格的流主干权重，**立即切回备选路线 A 或 B**（防止 12.18 后 24GB 显存不足以重训高维时空流模型）。

---

## 6. 路线 D 详细大纲：`WorldAdapter-PDE` — 面向跨方程少样本控制的预训练 PDE 基础模型世界模型化适配器

> **推荐优先级：#4（紧密绑定基础模型社区热点；聚焦开源权重轻量改造）**

### 6.1 核心科研钩子与 Stage-1 叙事

社区已经投入巨资训练出 `Poseidon`（628M）、`DPOT`（1.2B）、`Walrus`（1.3B）等开源 PDE 基础模型。然而：
1. **它们只能被动预测，无法做控制与规划**——此前仅有局部探索将基础模型用作无模型 RL 的状态编码器，或做可解释性激活干预（`Physics Steering`），未将其改造成完整的闭环规划器；
2. **`arXiv:2605.29283` 与 2026 年 11 月遗忘研究揭示了两大致命弱点**：基础模型自身存在长程误差放大，且一旦微调到新边界条件/有障碍物绕流，**常规微调和 LoRA 都会灾难性遗忘预训练物理知识**。

**`WorldAdapter-PDE` 的定位**：提出一种**参数高效（仅 2–5% 可训练参数）、严格零遗忘且具备 Koopman 谱稳定保证的世界模型适配器**，把开源被动 PDE 基础模型“唤醒”为可在 10–50 条轨迹下快速上手新几何与新流场控制的通用物理世界模型。

### 6.2 形式化方法设计

```mermaid
flowchart LR
    State["当前物理场 u_t + 障碍物掩码"] --> Backbone["冻结开源 PDE 基础模型 Poseidon / DPOT (零遗忘)"]
    Ctrl["控制动作 a_t + 边界条件激励"] --> Port["零初始化 Control-Port 多尺度注入适配器"]
    Port --> Backbone
    Backbone --> Feat["物理基础模型潜特征 h_t"]
    Feat --> Lift["Koopman 提升映射 g_phi(h_t) = z_t"]
    At["动作 a_t"] --> Koop["谱收缩双线性 Koopman 控制头: z_{t+1} = K z_t + sum_i a_{t,i} N_i z_t + B a_t (||K||_2 <= 1)"]
    Lift --> Koop
    Koop --> MPC["快速二次规划 / 双线性 Koopman-MPC (毫秒级)"]
```

1. **零初始化控制端口注入（Zero-Initialized Control-Port Adapter）**：
   完全冻结 `Poseidon-T/B`（或 `DPOT-Ti/S`）的主干权重（物理保证当 $a_t = 0$ 时 **100% 保留预训练动力学，灾难性遗忘精确为 $0$**）。仿照 ControlNet 零卷积思想，在多尺度编码器/瓶颈块注入轻量化控制动作与边界掩码残差分支。
2. **谱收缩双线性 Koopman 控制头（Spectral-Contracting Bilinear Koopman-with-Control Head）**：
   基础模型的瓶颈潜特征往往维度高且自回归放大失稳（`arXiv:2605.29283`）。我们加装一个轻量 Koopman 提升映射 $z_t = g_\phi(h_t)$，并建立动作双线性演化模型：
   $$
   z_{t+1} = K\, z_t + \sum_{i=1}^{d_a} a_{t,i} N_i\, z_t + B\, a_t, \qquad \|K\|_2 \le 1
   $$
   通过谱归一化（Spectral Normalization）强制漂移矩阵满足 $\|K\|_2 \le 1$，从结构上压制 `Poseidon`/`DPOT` 原生存在的长程滚动放大失稳。
3. **快速序列线性化 Koopman-MPC**：由于双线性结构在固定预测动作猜测下退化为线性时变系统（LTV），每步规划可化为轻量 QP 或少数次迭代的序列二次规划（SQP），单步决策快于端到端 Transformer rollout 两个数量级。

#### 核心算法伪代码

```text
Algorithm 4: WorldAdapter-PDE Few-Shot Adaptation & Koopman-MPC
Input: Pretrained passive PDE Foundation Model M_0 (Poseidon / DPOT, FROZEN), few-shot controlled dataset D_few
1. Zero-Forgetting Adapter Initialization:
   Attach zero-initialized Control-Port blocks P_theta into frozen M_0 scales
   Verify M_0(u, a=0) === M_0_orig(u) exactly at initialization
2. Few-Shot World Model Adaptation (2-5% trainable params):
   Extract multi-step latent features h_{t:t+H} under (u_t, a_{t:t+H-1})
   Lift to Koopman coordinates z_t = g_phi(h_t), enforce ||K||_2 <= 1 via spectral norm
   Optimize multi-step Koopman prediction + decoded observable reconstruction + control-perturbation alignment
3. Closed-Loop Bilinear Koopman-MPC:
   At step t: compute z_t = g_phi(Enc(u_t)); solve sequence of convex QPs via LTV linearization along nominal u/a
   Apply a_t^*[0] and warm-start next timestep
```

### 6.3 理论分析锚点

- **定理 1（零遗忘微扰保持与谱收缩滚动界）**：证明在零初始化残差端口下，模型对无控制预训练流家族保持零遗忘；同时基于 $\|K\|_2 \le 1$ 与有限控制幅值 $\|a_t\| \le A_{\max}$，推导任意控制步数 $H$ 下的稳定滚动误差界，解释其对基础模型自带放大率（如 `DPOT` $4.34\times$）的抑制作用。
- **定理 2（微扰算子学习的少样本复杂度优势）**：利用线性/双线性受控扰动低秩特性，证明在已知近似自由漂移演化 $\Phi_0$（来自冻结基础模型）时，学习控制响应所需的样本复杂度仅取决于控制有效秩而非全流场自由度。

### 6.4 完整实验矩阵与算力分配

- **基准套件**：以开源预训练 **`Poseidon-T / Poseidon-B`**（及 **`DPOT-Ti/S`** 作跨骨干验证）为起点，迁移至：
  1. `FluidGym`（未见壁面边界：圆柱、三圆柱 pinball）
  2. `PDE Control Gym`（2D NS 边界控制）
  3. `DiffPhyCon` 2D Smoke 障碍物控制
  4. `The Well` 轻量级 2D 子集（用于验证无控制任务上的**零遗忘保留率**）
- **核心对比基线**：全参数微调（Full FT + Control）、常规 LoRA 微调、冻结 `Poseidon` 编码器接 `SAC/PPO`（不学世界模型）、从零训练的 `FNO-MPC` / `TD-MPC2` / `Deep Koopman (EDMD)-MPC`。
- **评估指标**：**少样本学习曲线（10 / 50 / 200 条控制轨迹下的减阻率与控制收益）**；预训练家族保留率（Zero-Forgetting Retention）；长程误差放大率衰减；Koopman-MPC 求解速度；OOD 雷诺数与未见障碍物几何迁移。
- **双阶段算力部署**：
  - **12.10–12.17（4–8× PRO 5000 72GB）**：下载并验证 `Poseidon-T/B` 与 `DPOT` 开源权重，在 72GB 显存上跑通极耗显存的 **Full Fine-Tuning 与长序列端到端微调对照基线**，并批量导出/缓存下游任务轨迹的冻结基础模型特征张量。
  - **12.18–01.15（2× RTX 4090 + 1× RTX 5080）**：基于 2–5% 参数适配器与缓存特征，在 24GB 4090 上极速训练各少样本档位、完成 Koopman-MPC 消融与跨骨干复现。
- **Day-7 Go/No-Go 门槛**：在 50 条轨迹的少样本设置下，冻结 `Poseidon` + 控制端口适配器在 `FluidGym` 壁面绕流上显著超越从零训练的 `TD-MPC2`/`FNO-MPC` 且在预训练分布上的误差增长几乎为 $0$（对比 LoRA 的明显遗忘退化）。

---

## 7. 组合推进策略与 43 天 ICML 2027 作战时间表（2026.12.10 – 2027.01.22）

为了把 **2026 年 12 月 10–17 日到期的高贵 72GB 显存算力**发挥到极致，同时保证 12 月 18 日回落到双卡 4090 + 单卡 5080 后研究不卡脖子，推荐采用**“共享基准底座 + 12.17 前重资产抢跑 + 12.18 后轻量冲刺”**的作战节奏：

```mermaid
flowchart LR
    W1["Phase 1 突发抢跑期: 12.10 - 12.17 (4-8x PRO 5000 72GB)"]
    W2["Phase 2 核心实验与消融: 12.18 - 01.05 (2x 4090 + 1x 5080)"]
    W3["Phase 3 论文成稿与双阶段提交: 01.06 - 01.22"]

    W1 --> W1a["D1-D3: 搭建 FluidGym+ControlGym 统一评测底座并生成共享轨迹/扰动/稀疏传感数据集"]
    W1a --> W1b["D4-D7: 并行跑完重型基线 (PPO/SAC/DreamerV3/DiffPhyCon/PLatent) + 选定主路线 MVP 达标门禁"]
    W1b --> W2
    W2 --> W2a["D8-D18: 主方法架构打磨 + 5 种子全主表 + OOD/零样本/稀疏传感压力测试"]
    W2a --> W2b["D19-D26: 全套消融实验 + 理论界与实证测量闭环校验 + 物理可视化出图"]
    W2b --> W3
    W3 --> W3a["D27-D35: 完成 8 页英文初稿 -> 01.14 AoE 摘要提交"]
    W3a --> W3b["D36-D43: 附录证明与代码匿名清理 + 两阶段审稿红线通检 -> 01.22 AoE 全文提交"]
```

### 7.1 分阶段里程碑任务详表

| 时间段 | 可用算力 | 核心交付目标 | 必须守住的风险门禁 |
| :--- | :--- | :--- | :--- |
| **12.10 – 12.12（D1–D3）** | 4–8× PRO 5000 (72GB) | 环境一次搭通（`FluidGym` + `ControlGym` + 选定基准），固化随机种子与离线数据格式；生成带动作、成对扰动、特权/稀疏传感的**统一离线数据集** | 若某个外部求解器（如 `PhiFlow` 旧依赖）装包卡壳超 6 小时，立即隔离或切至 PyTorch 原生 `FluidGym` |
| **12.13 – 12.17（D4–D7）** | 4–8× PRO 5000 (72GB) **12.17 到期！** | 72GB 多卡并发跑完重基线（`DreamerV3`、`PLatent`、`PPO/SAC`、`DiffPhyCon` 或 `Poseidon` 特征缓存），同时运行**主选路线的 MVP Kill-Test** | **12.17 死线**：高显存需求基线与重预训练必须归档至本地存储；若某路线 MVP 指标无起色，果断按备用机制切换 |
| **12.18 – 12.28（D8–D18）** | 2× 4090 (24GB) + 1× 5080 (16GB) | 完成主方法全部机制迭代，在 `4090` 与 `5080` 上并行跑满 3–5 种子主表（控制收益、动作梯度审计、稀疏/零样本/OOD 测试） | 严格控制单次训练 $\le 4\text{--}8$ 小时，确保单卡 24GB/16GB 显存裕度（合理使用 `bf16` 与梯度检查点） |
| **12.29 – 01.05（D19–D26）** | 2× 4090 + 1× 5080 | 完成全部消融实验、理论界关联曲线验证、壁钟推理延迟基准测试，并产出所有高精度流场/相空间/能谱可视化矢量图 | **01.05 冻结核心实验**：此后不再大改模型结构，仅做补充小消融 |
| **01.06 – 01.14（D27–D35）** | 2× 4090（补图/小实验） | 撰写出完整的 ICML 2027 8 页 LaTeX 初稿（含完整定量定理表述），**`2027-01-14 AoE` 前提交 Abstract** | 确认所有合著者 OpenReview 账号已在 `12.31` 前就绪且满足互审额度 |
| **01.15 – 01.22（D36–D43）** | 2× 4090（终审补数） | 精细打磨数学证明附录、Impact Statement、双盲匿名检查、代码打包，`2027-01-22 AoE` 前完成**最终 PDF 提交** | 检查 PDF $\le 20\text{MB}$、正文严格 $\le 8$ 页、无匿名泄露 |

---

## 8. 拍板决策检查表（请你在确认后指示我进入 Phase-2 工程实施）

在进入编码阶段、为你搭建统一实验仓库骨架与 12 月 10–17 日抢跑脚本前，请核对并确定以下 4 项最终决策：

1. **主选路线确认（推荐单选主线，或“主线 + 1 备选 MVP”）**：
   - [ ] **路线 A (`ActPDE-JEPA`)** *(综合推荐第 1：紧扣 2026 最火 JEPA+动作梯度审计痛点，开发最顺滑、43 天把握最大)*
   - [ ] **路线 B (`pH-PDE-WM`)** *(综合推荐第 2：Port-Hamiltonian 离散无源性 + 稀疏传感同化，理论最硬核、贴合高价值工程闭环控制)*
   - [ ] **路线 C (`CF-FlowWM`)** *(高上限生成式潜流控制 + Pearl 物理反事实，前提是 12.17 前能全力推进重训)*
   - [ ] **路线 D (`WorldAdapter-PDE`)** *(立足开源 `Poseidon`/`DPOT` 权重做零遗忘控制适配器，少样本迁移卖点鲜明)*
   - [ ] **组合方案（例如：主推路线 A，并在 12.10–12.17 利用多卡顺带生成同时兼容路线 A & B 的 `FluidGym + ControlGym` 共享离线+稀疏+扰动数据包，以防万一）**
2. **首要标准基准确认**：是否同意以 **`FluidGym`（ICML 2026）+ `ControlGym`（L4DC 2024）** 为共用主基准（外加所选路线对应的 `PDE Control Gym` / `DiffPhyCon` / `Poseidon`）？
3. **12 月 10–17 日 PRO 5000 机器接入方式**：届时由你通过远端 SSH/脚本同步运行，还是需要我预先写出可直接一键部署到远端多卡机器的 Docker / Conda 环境脚本与自动化调度命令？
4. **论文贡献重心倾向**：更倾向于 `General`（方法 + 定理 + 全面实验均衡），还是刻意压重某一部分（如更偏应用物理场景验证，或更偏控制/统计收敛理论）？

---

## 9. 严格审稿人加固方案与路线 A + B 并行实施规范（已拍板执行版）

> **当前执行决议（2026-12-10）**：用户已正式确认 **路线 A（`ActPDE-JEPA`）与路线 B（`pH-PDE-WM`）并行推进**，全部采用下列针对 ICML 2027 严格审稿人（Reviewer #2）的理论与实验加固设计，并在共享多卡 `pro5000` 机器上通过分流网络与协同显卡调度执行。

### 9.1 为什么纳入 `PDEBench` 作“补强基准”，而不作“唯一主基准”？

| 基准层 | 选定基准与任务 | 承担的审稿举证职责 | 为何不可偏废 |
| :--- | :--- | :--- | :--- |
| **主战控制与规划层** | `FluidGym`（ICML'26，2D 圆柱 / Fluidic Pinball / 2D 强迫湍流 / 3D 尾流）、`ControlGym`（L4DC'24，Burgers / KS / CDR）、`PDE Control Gym`（边界控制） | 证明**为什么需要世界模型而非被动神经算子**：动作干预、动作梯度审计（$\cos\theta$）、零样本目标/代价切换、稀疏传感器（4–16 测点）闭环控制 | 若只测被动 `PDEBench`，无法体现控制与规划，Stage-1 初筛即被认定为“非 World Model” |
| **标准 `PDEBench` 补强层** | `PDEBench` 2D 子集（`2D Shallow-Water`、`2D Diffusion-Reaction`、`2D Incompressible NS`） | **路线 A**：验证被动演化下高频能谱 $E(k)$ 与长程相对 $L_2$ 误差不退化（对标 `PDE-JEPA` / `FNO`）；**路线 B**：验证 5%–10% 随机稀疏带噪传感器下的 **100+ 步长程同化零发散** | 若完全缺失 `PDEBench`，审稿人会质疑架构仅针对少数控制环境特化、跨多物理场泛化未验证 |

### 9.2 路线 A（`ActPDE-JEPA`）三项严格审稿加固

1. **Rademacher 随机方向导数 + 严格同总仿真预算（解决“额外扰动样本不公平”拒稿点）**：
   - 弃用逐维 $O(2 d_a)$ 有限差分；对每个采样状态仅抽取 1 个随机单位方向 $v \sim \mathcal{U}(\mathbb{S}^{d_a-1})$（或 Rademacher 方向），计算单对扰动 $(a + \epsilon v, a - \epsilon v)$ 的编码差，或直接调用可微求解器 JVP，采样复杂度降为与动作维度无关的 **$O(2)$ 常数级**。
   - **Matched-Solver-Budget 硬规矩**：所有切空间扰动步数全部计入总求解器交互预算（例如：`95%` 轨迹步数 + `5%` 切空间方向扰动步数 = `100%` 纯轨迹基线步数），在**完全相等的仿真代价**下对比 `LeWM-PDE`、`PDE-JEPA+Action`、`TD-MPC2`、`FNO-MPC`。
2. **Sobolev $H^s(\Omega)$ 分辨率无关频谱命题（从工程技巧升维至算子理论）**：
   - 证明当 PDE 物理场频谱能量按幂律 $\lambda_k \propto k^{-\alpha}$ 衰减时，传统各向同性高斯白化（`LeWM` 的全局 SIGReg）会将第 $k$ 模态相对放大 $k^{\alpha/2}$ 倍，导致潜空间转移算子与动作雅可比的条件数随截断波数发散 $\mathcal{O}(K_{\max}^{\alpha/2})$；而 **Band-Wise SIGReg** 在保留带间能谱包络 $\sigma_m^2$ 下维持算子条件数与离散分辨率解耦。
3. **无奖励世界模型 + 轻量物理观测量读出头（解决 $C_D$ 阻力等泛函目标不可微/非图像目标问题）**：
   - 世界模型骨干全程无奖励自监督训练；在冻结或微调潜空间之上挂载极简任务无关观测量读出头 $\hat{q}_\psi(z_t) \approx (C_D, C_L, E_{\text{kin}}, \|\omega\|_2^2)$，既支持目标场追踪 $\|z_t - z_{\text{goal}}\|^2$，也支持测试时任意组合阻力、升力方差与控制能耗的泛函代价函数进行零样本 MPC。

### 9.3 路线 B（`pH-PDE-WM`）三项严格审稿加固

1. **双端口耗散吸引球动力学（正面攻克 `arXiv:2612.11606` “构造稳定即欠拟合”陷阱）**：
   - 不再要求 $a_t = 0$ 时能量绝对单调归零（卡门涡街与混沌 KS 本身由连续来流/背景强迫维持极限环），而是构建对齐 Temam 耗散吸引子理论的双端口系统：
     $$
     \frac{\mathrm{d}z}{\mathrm{d}t} = \big(J_\theta(z) - R_\theta(z)\big) z + G_\theta(z)\, a_t + F_\theta^{\text{env}}(z), \quad J_\theta = -J_\theta^\top,\; R_\theta = \alpha I + L_\theta L_\theta^\top \succeq \alpha I,\; \|F_\theta^{\text{env}}(z)\|_2 \le M_{\text{env}}
     $$
   - 吸引子内部：有界外源供给端口 $F_\theta^{\text{env}}$ 精确维持周期脱落与混沌脉动；吸引子外部：强制耗散下界 $\alpha > 0$ 确保二次能量 $H(z)=\frac{1}{2}\|z\|_2^2$ 严格被锁定在紧致正不变球 $\|z\|_2 \le R_{\text{abs}}(M_{\text{env}}, \alpha, A_{\max})$ 内，任意长程 rollout 永不爆炸。
2. **二次规范哈密顿量 + 闭式预测-校正 Cayley 保结构积分器**：
   - 将隐式非线性吸收进编码器与状态依赖算子 $(J_\theta, R_\theta)$，采用规范二次能量 $H(z)=\frac{1}{2}\|z\|_2^2$，使隐式中点步化为单步批量闭式线性求解（$64\times 64$ GPU `torch.linalg.solve` 微秒级，无需内循环牛顿迭代、梯度干净无爆炸）：
     $$
     \left(I - \frac{\Delta t}{2}\big(J_\theta(\bar{z}) - R_\theta(\bar{z})\big)\right) z_{t+1} = \left(I + \frac{\Delta t}{2}\big(J_\theta(\bar{z}) - R_\theta(\bar{z})\big)\right) z_t + \Delta t\big(G_\theta(\bar{z}) a_t + F_\theta^{\text{env}}(\bar{z})\big)
     $$
3. **相对 `PLatent` (`2612.02247`) 的三大决定性差异化评测**：
   - 除原始减阻率外，重点测试：（i）**零样本控制目标/安全能量上限切换**（`PLatent` 必须重训策略，`pH-PDE-WM` 直接免重训规划）；（ii）**测试时突发 50% 传感器随机丢包与高斯强噪声**；（iii）**`PDEBench` 稀疏观测 100+ 步长程同化非发散率与能谱保真度**。

### 9.4 共享 `pro5000` 集群安全调度与实测分流网络规范

- **分流网络路由（基于 2026-12-10 14:07–14:12 实测测速结果）**：
  - **`pip` / `conda` 安装**：显式绕过本地代理（`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY`），直接走腾讯云 / 阿里云 PyPI 源（4.7–10 MiB/s）及中科大/清华 `conda-forge`。
  - **Hugging Face 模型/数据集**：直连 `HF_ENDPOINT=https://hf-mirror.com` 并把 `hf-mirror.com` 加入 `NO_PROXY`。
  - **GitHub 源码/仓库拉取**：经本地代理 `http://127.0.0.1:7897` 下载与克隆（配合 tarball/重试容错）。
  - **禁止操作**：严禁修改或强制刷新已报 404 的 `TencentOS BaseOS/AppStream` 系统仓库。
- **共享显卡协同原则**：每次派发任务前通过 `scripts/remote/gpu_scheduler.py` 自动扫描 `nvidia-smi` 与占用进程列表——空闲卡（无他人计算进程且已用显存 $\le 1.5\text{ GB}$）充分利用；与他人共用卡仅当对手利用率 $\le 40\%$ 且在**为对方保留 $\ge 14\text{ GB}$ 安全显存余量**后仍可容纳任务时才通过 `torch.cuda.set_per_process_memory_fraction` 限额共享，绝对不中断任何现有进程。

