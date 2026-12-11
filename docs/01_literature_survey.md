# 世界模型方法作用于 PDE 场：前沿文献全景调研与科研空白分析（截至 2026 年 12 月）

> **调研目标**：面向 **ICML 2027**（摘要截稿 `2027-01-14 AoE`，全文截稿 `2027-01-22 AoE`）系统梳理“世界模型（World Model）”与“偏微分方程（PDE）场建模、预测、反事实干预及闭环控制”交叉领域的最新进展（重点覆盖 2024–2026 年 12 月），精准定位尚存的科研空白，避免与已有工作（特别是 2026 年 9–12 月刚刚发布的 `PDE-JEPA`、`LGS`、`PH-Dreamer`、`Audited Gradients` 与 `PLatent`）发生撞车，并回答审稿人最关心的问题：**为什么 PDE 场需要世界模型，而不仅仅是神经算子（Neural Operator）？**

---

## 1. 核心界定：PDE 世界模型（PDE World Model）vs. 神经算子（Neural Operator）的本质分野

过去五年间，科学机器学习（SciML）在 PDE 代理建模领域以**神经算子（Neural Operator, NO）**为主导范式，如 `FNO`、`DeepONet`、`Transolver` 以及 2024–2026 年涌现的 `DPOT`、`Poseidon`、`Walrus` 等 PDE 基础模型。然而，按照 2026 年世界模型路线图论文 [`wmroadmap2026`](references.bib) 的科学界定，**“一个有价值的 World Model 不是仅仅被动复现观测分布的视频或帧生成器，而是能够表征决策相关状态、预测外部干预（action / intervention）后果、追踪潜空间不确定性并服务于反事实想象与测试时规划（Test-Time Planning）的内部可动作模拟器（Actionable Internal Simulator）”**。

### 1.1 形式化数学对比

设时空物理场 $u(t, \cdot) \in \mathcal{U} \subset L^2(\Omega; \mathbb{R}^d)$ 受控于含参数 $\gamma$ 与外部控制/边界干预 $a_t \in \mathcal{A}$ 的 PDE 系统：

$$
\frac{\partial u}{\partial t} = \mathcal{N}_\gamma(u, \nabla u, \nabla^2 u, \dots) + \mathcal{B}_\gamma(u, a_t), \qquad y_t = \mathcal{H}(u_t) + \varepsilon_t
$$

其中 $y_t \in \mathbb{R}^{n_y}$ 为实际部署中往往**部分可观测且带噪声的稀疏传感器测量**（$n_y \ll \dim(u_t)$）。

- **传统神经算子 / PDE 基础模型范式（Passive Surrogate）**：学习从过去场快照（或初始/边界条件）到未来场快照的确定性映射：

$$
\hat{u}_{t+1} = \mathcal{G}_\theta(u_{t-k:t}; \gamma)
$$

  其本质是**函数空间中的状态回归器（Snapshot Regressor）**。即使在潜空间自回归推进（如 `LNS`、`AROMA`），其潜表征也主要服务于像素/网格场重构，既缺乏对动作/干预的因果响应对齐，也无法在部分观测下闭环修正状态信念（Belief State），更不能在无微调的情况下于测试时求解新目标规划问题。

- **PDE 世界模型范式（Actionable PDE World Model）**：由五个耦合算子构成的动力学推理系统 $\mathcal{W}_\theta = (\mathcal{E}_\theta, \mathcal{T}_\theta, \mathcal{Q}_\theta, \mathcal{D}_\theta, \Pi)$：

$$
\begin{aligned}
z_t &= \mathcal{E}_\theta(y_{\le t}, u_t^{\text{priv}}) & &\text{(物理表征编码器 / 特权-稀疏蒸馏)} \\
q_\theta(z_t \mid z_{t-1}, a_{t-1}, y_t) &\approx p(z_t \mid y_{\le t}, a_{< t}) & &\text{(序列同化 / 信念更新算子)} \\
z_{t+1} &\sim \mathcal{T}_\theta(z_{t+1} \mid z_t, a_t; \text{do}(\gamma')) & &\text{(动作与干预条件潜动力学)} \\
a_{t:t+H-1}^* &= \arg\min_{a_{t:t+H-1}} \mathbb{E}_{z \sim \mathcal{T}_\theta}\!\left[\sum_{k=0}^{H-1} c(z_{t+k}, a_{t+k}) + V_T(z_{t+H})\right] & &\text{(测试时潜空间想象与规划 / 策略优化)}
\end{aligned}
$$

  （当任务仅需决策或潜空间目标规划时，解码器 $\mathcal{D}_\theta: z_t \mapsto \hat{u}_t$ 在推理阶段甚至可完全省去。）

### 1.2 七个核心维度对比

| 对比维度 | 传统神经算子 / PDE 基础模型 | 真正意义上的 PDE 世界模型（PDE-WM） |
| :--- | :--- | :--- |
| **核心学习对象** | 观测空间或重构建潜空间的被动演化解算子 $\mathcal{G}: u_t \mapsto u_{t+1}$ | **动作/干预条件下的决策相关潜动力学** $p(z_{t+1} \mid z_t, a_t)$ 与物理不变流形 |
| **因果与反事实能力** | 仅关联预测；难以在固定初始/外源条件下精确执行结构干预 $\text{do}(\gamma')$ 或 $\text{do}(a')$ | 支持在想象空间并行评估反事实分支（What-If Rollouts） |
| **部分可观测与数据同化** | 假定全网格输入；稀疏传感器需先插值或额外配准逆问题求解器 | 原生具备**观测更新步（Posterior / Filter）与时间预测步（Prior）**双回路 |
| **测试时适应性** | 任务目标（Goal / Cost / Safety Constraint）改变时必须重新训练策略或微调 | 支持**零样本测试时规划（Zero-Shot MPC / CEM / 梯度引导优化）** |
| **对控制的关键指标** | 仅优化状态 $L_2$/VRMSE 误差（2026 研究证实高预测精度 $\neq$ 正确动作梯度） | 显式追求**动作雅可比/敏感度保真度**（$\nabla_a \hat{J}$）与能量耗散一致性 |
| **长时稳定性机制** | 依赖多步 rollout 训练、频谱加权或 Patch Jittering 等工程启发式 | 可内嵌 Port-Hamiltonian 无源性、Koopman 收缩性或流匹配收缩界 |
| **典型代表（2024–2026）** | `FNO`、`DPOT`、`Poseidon`、`Walrus`、`PDE-JEPA`（纯预测） | `DiffPhyCon` / `SafeDiffCon`、`Audited MBRL`、`PLatent`、`PH-Dreamer`（刚体）及本课题拟构建的四条路线 |

### 1.3 2024–2026 PDE 世界模型及相关赛道学术谱系图

```mermaid
flowchart TB
    Root["PDE 代理模型与控制演进 (2021 - 2026.12)"]

    P1["支柱一: 神经算子与 PDE 基础模型"]
    P2["支柱二: JEPA 与非重建潜世界模型"]
    P3["支柱三: 生成式扩散与流匹配控制"]
    P4["支柱四: 物理结构化与 MBRL 控制"]
    P5["支柱五: 数据同化与反事实 PDE"]

    Root --> P1
    Root --> P2
    Root --> P3
    Root --> P4
    Root --> P5

    P1 --> P1a["算子架构: FNO / DeepONet / Transolver / AROMA"]
    P1 --> P1b["基础模型: MPP / DPOT / Poseidon / Walrus (ICML'26)"]
    P1 --> P1c["2026 三大天花板批判: 2605.29283 / 遗忘研究 / 2611.13203"]

    P2 --> P2a["控制型 JEPA: DINO-WM / LeWM / FF-JEPA / Semigroup-JEPA"]
    P2 --> P2b["2026.10-12 警示: 2610.03137 (SLIM崩塌) / LeHami / Hop-JEPA"]
    P2 --> P2c["被动物理 JEPA: PI-JEPA / AeroJEPA / D-JEPA / PDE-JEPA (2609.34715)"]

    P3 --> P3a["像素/小波扩散控制: DiffPhyCon / CL-DiffPhyCon / WDNO / SafeDiffCon"]
    P3 --> P3b["潜流求解与物理约束: PDE-Refiner / LGS (2602.11229) / PCFM / Adjoint Matching"]

    P4 --> P4a["结构化 WM: PH-Dreamer (2605.18303) / Koopman Control / HNS"]
    P4 --> P4b["高维流场控制: Audited Gradients (2611.13203) / PLatent (2612.02247)"]

    P5 --> P5a["在线同化: DA-MIRL / EnFF / Control-Augmented ARDM (2510.06637)"]
    P5 --> P5b["反事实场: Counterfactual PINNs / Latent Causal Diffusion"]
```

---

## 2. 支柱一：神经算子与 PDE 基础模型及其 2026 年暴露的“天花板”

神经算子从单方程走向跨方程基础模型经历了快速扩张：早期 `FNO` [`li2021fno`](references.bib) 与 `DeepONet` [`lu2021deeponet`](references.bib) 确立了分辨率无关的算子逼近框架；随后 `LNS` [`li2023lns`](references.bib)、`Transolver` [`wu2024transolver`](references.bib) 与 `AROMA` [`serrano2024aroma`](references.bib) 通过局部神经场与物理注意力切片将高维时空场压缩至紧凑潜 token 序列以降低自回归推演成本。

2024–2026 年，PDE 基础模型进入规模化预训练阶段：`MPP` [`mccabe2024mpp`](references.bib)、`DPOT`（1.2B 参数，基于 Fourier 注意力与自回归去噪预训练）[`hao2024dpot`](references.bib)、`Poseidon`（628M，基于时间条件归一化与半群性质的 `scOT` 多尺度窗口注意力架构）[`herde2024poseidon`](references.bib)、`MORPH` [`rautela2025morph`](references.bib)、`GPhyT` [`wiesner2025gphyt`](references.bib)、`HotPOT` [`hotpot2026`](references.bib)，以及 ICML 2026 代表性成果 **`Walrus`**（1.3B 参数，19 个跨领域连续介质数据集，提出维度填充、张量定律增强与 Patch Jittering 将长程误差中位数降低超过 50%）[`mccabe2026walrus`](references.bib)。与此同时，`DRIFT-NET`（ICLR 2026）指出 `Poseidon` 的局部窗口自注意力会削弱全局频谱耦合从而诱发长程漂移 [`driftnet2026`](references.bib)；而 `Physics Steering`（NeurIPS 2025 Workshop）开始尝试对物理基础模型内部激活做跨领域因果概念干预 [`fear2025steering`](references.bib)。

然而，**2026 年下半年发表的三项重磅诊断研究彻底揭示了“被动式神经算子 / 基础模型”的结构性天花板，恰好构成了我们转向 PDE 世界模型的最强动机**：

1. **短程精度与长程误差放大率完全脱节（`arXiv:2605.29283`）** [`chu2026physbias`](references.bib)：Mengdi Chu 等人在包含 8 类 PDE 动力学与 $5 \times 5$ 分布偏移网格（60,000 组测量）的 `PhysBiasBench` 上系统评测了 `DPOT`、`GPhyT`、`MORPH`、`MPP` 与 `Poseidon`。结果惊人地发现：**1 步误差与 10 步误差的 Spearman 相关性为 $\rho = 0.86$，但与 10 步误差放大率几乎完全不相关（$\rho = 0.04$）！** 例如 `DPOT` 拥有最低的平均首帧误差（$0.019$），但其 10 步误差放大率高达 $4.34\times$；`MORPH` 甚至出现平均 $9.11\times$、极端达 $31.5\times$（Fisher-KPP）与 $22.1\times$（Wave）的放大失稳；`Poseidon` 放大率相对较低（$2.09\times$），但首帧误差最大（$0.072$）。此外，`MPP` 存在明显的跨任务预训练负迁移。论文明确指出：**单纯扩大数据与参数规模无法消除基础模型的动力学偏差**，另见 [`rollout2026`](references.bib)。
2. **新边界与新流动机制下的灾难性遗忘（2026 年 11 月）** [`forgetting2026`](references.bib)：针对预训练在周期性无界区域上的 `Poseidon`，当下游引入固体障碍物壁面边界条件（Wall-bounded Flow）时，不仅微调会产生显著的旧物理家族遗忘，**常规 LoRA 或冻结主干网络（Frozen Trunk）也无法阻止性能退化**（除非使用数据重放）。这对如何将大型 PDE 基础模型安全改造成控制用世界模型提出了尖锐挑战。
3. **高轨迹预测精度 $\neq$ 可用的动作梯度（Kong & Fresca, `arXiv:2611.13203`, 2026 年 11 月）** [`kong2026audited`](references.bib)：这是支持“控制导向世界模型”最具杀伤力的实证发现。作者在旋转圆柱尾流、三圆柱群与 2D 强迫湍流中发现：**一个对控制目标预测相关性高达 $0.9996$ 的高精代理模型，其自动微分得到的动作梯度 $\nabla_a \hat{J}_H$ 与真实高保真求解器有限差分梯度的相关性仅有 $0.459$**；甚至另一个在固定参考动作下梯度相关性高达 $0.996$ 的代理模型，若直接无锚点地沿其梯度优化策略，反而会使真实物理目标恶化 $0.52\%$——因为代理模型的局部梯度在策略移动后发生偏移。

> **对 ICML 2027 的启示**：传统神经算子只在“像素/场重建误差”这一维度优化，既无法保证长程误差不放大，也无法保证动作扰动方向（Action Jacobian）与高保真 PDE 伴随敏感度一致。**世界模型必须在潜空间设计、动作敏感度对齐或物理结构约束上从根本上解决这两个问题。**

---

## 3. 支柱二：JEPA 与非重建式潜空间世界模型（2026 年爆发赛道与防撞车预警）

Joint-Embedding Predictive Architecture（JEPA）主张**放弃代价高昂且容易过拟合高频无关纹理的观测空间重构，转而在抽象潜空间中直接预测未来表征** [`assran2023ijepa`](references.bib), [`bardes2024vjepa`](references.bib)。这一范式在 2025–2026 年成为世界模型最活跃的主线之一。

### 3.1 通用视觉与控制型 JEPA 世界模型的演进（2025–2026.12）

- **`DINO-WM`（ICML 2025）** [`zhou2025dinowm`](references.bib)：冻结预训练 DINOv2 编码器输出约 196 个空间 Patch Token，仅在离线无奖励轨迹上训练潜空间 ViT 动力学预测器，从而支持测试时使用交叉熵方法（CEM）进行零样本目标图像规划。缺陷在于依赖冻结视觉骨干且单次规划耗时高。
- **`LeWorldModel (LeWM)`（2026 年 3 月）** [`maes2026lewm`](references.bib)：Yann LeCun 团队等提出首个仅用**两项损失、单个有效超参数**即可从原始像素稳定端到端训练的 JEPA 世界模型。其核心是用 **SIGReg（Sketched Isotropic Gaussian Regularization）**——通过 Cramér-Wold 随机一维投影与 Epps-Pulley 正态性检验将潜变量分布推向各向同性高斯——取代了脆弱的 EMA/Stop-Gradient/VICReg 多项调参。`LeWM` 仅使用 192 维单 CLS Token，规划速度比 `DINO-WM` 快约 **48 倍**（L40S 上 1s vs 47s）。
- **规划结构与零样本泛化改进（2026 年 6–12 月）**：`FF-JEPA` [`masip2026ffjepa`](references.bib) 在冻结 JEPA 上引入无动作任务条件子目标预测器解决长程规划退化；`Semigroup-JEPA` [`liu2026sgjepa`](references.bib) 通过重力参数条件化与递归潜空间 rollout 的半群一致性联合训练编码器与预测器，在 OOD 重力泛化中将位置误差降低 34%、闭环抓取成功率从 9.5% 提升至 23.3%；`Skill-JEPA` [`skilljepa2026`](references.bib) 联合学习规划对齐的技能动作空间；最新 **`Training-Free Long-Horizon Planning with JEPA World Models`（2026 年 12 月 8 日）** [`hopjepa2026`](references.bib) 更指出 JEPA 潜空间距离在长程上会发生饱和（Saturate），且与纯物理结构模型（`HamJEPA`）存在“结构稳定性以欠拟合为代价”的权衡。
- **物理结构融合与失效警告（2026 年 10 月）**：
  - **`LeHami`（2026 年 10 月）** [`yalovetzky2026lehami`](references.bib)：将 `LeWM` 的无约束预测器替换为辛蛙跳积分器（Symplectic Leapfrog）驱动的动作条件哈密顿流，在视觉摆等低维机械系统上保持相空间体积不变。
  - **关键失效警示 `arXiv:2610.03137`（2026 年 10 月）** [`plannablejepa2026`](references.bib)：作者发现在 PushT 上高达 98% 成功率的 `LeWM`，一旦遇到只有少量局部区域受动作影响的场景（SLIM 基准，动作仅改变 $0.37\%$ 帧内容），成功率骤降至 **$3/1200$（$0.25\%$）**！原因是**各向同性高斯正则（SIGReg）只防止全局坍缩，却不区分“受动作控制的物理模态”与“背景模态”**，编码器会丢弃动作敏感信息（潜空间对动作敏感度下降 $1500\times$）。作者通过引入共享的**一步逆动力学模型（IDM）辅助损失**将成功率从 $0.003$ 恢复至 $0.35$。**注意：这一现象对高雷诺数流体边界/射流控制（动作仅作用于极小边界或少数涡模态）具有极其直接的预警意义！**

### 3.2 面向物理场与 PDE 的 JEPA 研究及“防撞车预警”

2026 年已有四篇论文将 JEPA 引入连续物理场，**务必逐一厘清边界以免撞车**：

1. **Qu et al.（2026 年 3 月，`arXiv:2603.13227`）** [`qu2026spatiotemporal`](references.bib)：证明 JEPA 自监督预训练在物理参数估计（如雷诺数、黏度探测）上显著优于基于像素重建的 `VideoMAE`。
2. **`PI-JEPA`（2026 年 4 月，`arXiv:2604.01349`）** [`pijepa2026`](references.bib)：针对地下多物理场代理建模的无标签预训练框架，解决观测与仿真数据不对称。
3. **`AeroJEPA`（2026 年 5 月，`arXiv:2605.05586`）** [`giral2026aerojepa`](references.bib) 与 **`D-JEPA`（2026 年 9 月，`arXiv:2609.33110`）** [`kulkarni2026djepa`](references.bib)：面向 3D 气动场与工程外形设计恢复的可插拔物理解码器 JEPA。
4. **最高度相关预警论文——`PDE-JEPA`（Tan, Zhang, Quan, Yang, `arXiv:2609.34715`, 2026 年 9 月 28 日）** [`tan2026pdejepa`](references.bib)：
   - **已做的工作**：明确指出传统 PDE 潜动力学模型（`AROMA` 等）依赖重构损失无法保证潜空间适合时间演化；提出先用掩码潜预测（Masked-Latent Prediction）预训练编码器，再用**几何投影器（Geometry Projector）**对齐潜轨迹几何与物理场演化几何，最后通过**参数无关演化 + 参数依赖响应分解**的物理结构化潜预测器进行推进，在 9 个 PDE 基准上实现 ID 平均提升 $33.4\%$、参数外推提升 $51.4\%$。
   - **未做的空白（我们的防撞车切入点）**：`PDE-JEPA` **完全是被动式预测求解器（Passive Forecasting）**——它没有任何动作输入 $a_t$、没有任何测试时规划/MPC、没有针对“各向同性正则摧毁多尺度 PDE 频谱能量分布”的处理，也没有对齐控制所需的高保真**动作敏感度 / 伴随梯度（Action Jacobian）**，更未涉及稀疏噪声传感器的实时数据同化闭环！

---

## 4. 支柱三：扩散模型与流匹配驱动的 PDE 生成式仿真与控制

在不确定性量化、多模态未来分布建模与最优控制方面，扩散模型（Diffusion）和流匹配（Flow Matching）构成了另一条主流路线，可清晰划分为**物理/小波空间直接控制**与**潜空间生成式动力学**两大分支。

### 4.1 物理空间 / 小波空间生成式 PDE 仿真与控制

- **长期推演与部分观测修复**：`PDE-Refiner` [`lippe2023pderefiner`](references.bib) 率先利用多步去噪迭代精炼抑制高频信息丢失，`PDE-SpectralRefiner` [`spectralrefiner2025`](references.bib) 进一步加入频谱自适应调整；`DiffusionPDE`（NeurIPS 2024）[`huang2024diffusionpde`](references.bib) 将物理方程残差作为扩散后验采样（DPS）的引导项，实现了在静态与时变 PDE 极稀疏部分观测下的联合重建与前向求解。
- **西湖大学 Tailin Wu 团队的 DiffPhyCon 系列（目前 PDE 生成式控制的最强直接基线）**：
  - `DiffPhyCon`（NeurIPS 2024）[`wei2024diffphycon`](references.bib)：联合建模整条轨迹状态与控制序列的生成能量函数，通过先验重加权在测试时发现超越训练分布的最优控制（1D Burgers、2D 烟雾控制、2D 水母运动控制）。缺点是开环一次性生成整条轨迹，高频反馈慢且采样开销大。
  - `CL-DiffPhyCon`（ICLR 2025）[`wei2025cldiffphycon`](references.bib)：提出异步去噪时间表实现闭环滚动控制并显著提速。
  - `WDNO`（ICLR 2025）[`hu2025wdno`](references.bib)：在小波空间做扩散以捕捉突变特征并泛化至更高分辨率，在烟雾泄漏控制中再降 $33.2\%$ 泄漏量。
  - `SafeDiffCon`（ICML 2025）[`hu2025safediffcon`](references.bib)：引入**共形预测（Conformal Prediction）不确定性分位数**做后训练重加权与推理期引导微调，在 Burgers、2D 不可压流体和托卡马克核聚变控制中实现严格满足安全约束的最优控制。

### 4.2 潜空间扩散/流匹配与物理约束传输

- **`Text2PDE`（ICLR 2025）** [`zhou2025text2pde`](references.bib) 与 **`Lost in Latent Space`（2025 年 7 月）** [`rozet2025lostinlatent`](references.bib) 系统研究了物理场潜扩散模型（LDM）在自编码器压缩失真与隐空间动力学失配方面的经验规律。
- **`Latent Generative Solvers (LGS)`（Chen & Deng, `arXiv:2602.11229`, 2026 年 2 月 / 9 月）** [`chen2026lgs`](references.bib)：该领域的里程碑级工作。结合三部分：（i）将 12 类 PDE 家族压缩至统一流形的 `PhyVAE`；（ii）基于流匹配（Flow Matching）与 Diffusion Forcing 的金字塔流强迫 Transformer（`PFlowFT`）；（iii）输入加噪训练及由此推导的**长程稳定性收缩界（Contraction Bound）**。在 250 万条轨迹、16 个系统预训练后，20 步相对 $L_2$ 误差由 $56.1\%$ 降至 $30.2\%$，单步动力学计算量减少 **$13\text{--}77\times$**。但 `LGS` **同样是纯被动求解器**（且局限于 2D 全可观测规则网格），不支持外部动作输入、安全约束控制或因果反事实推断。
- **物理约束流匹配与随机最优控制视角**：`Physics-Constrained Flow Matching (PCFM)` [`pcfm2025`](references.bib) 解决硬物理约束下的流匹配采样；`Adjoint Matching`（ICLR 2026）[`adjointmatching2026`](references.bib) 与 `PIRF` [`pirf2025`](references.bib) 将流/扩散模型微调表述为无记忆随机最优控制与物理奖励微调；视角论文 `Flow Learners for PDEs`（2026 年 4 月，`arXiv:2604.07366`）[`flowlearners2026`](references.bib) 正式呼吁将 PDE 求解的默认学习目标从“状态回归”转为“物理约束分布传输”，同时指出了 **推理延迟（NFE 过高）、硬物理可行性保证与跨方程传输泛化** 三大未解难题。

---

## 5. 支柱四：物理结构化世界模型、Koopman/端口-哈密顿动力学与 PDE 强化学习

另一条极具理论深度（非常契合 ICML 审稿胃口）的路线，是将**哈密顿/端口-哈密顿力学（Port-Hamiltonian）、Koopman 算子理论与基于模型的强化学习（MBRL）**注入世界模型中。

- **刚体与可视化系统的物理结构世界模型**：`DreamerV3` [`hafner2025dreamerv3`](references.bib) 奠定了 RSSM 潜空间想象训练的通用范式；2026 年 5 月的 **`PH-Dreamer`（Luan et al., `arXiv:2605.18303`）** [`luan2026phdreamer`](references.bib) 将 Port-Hamiltonian（pH）理论引入 `R2Dreamer`，隐式正则化潜状态的能量注入与耗散路由，并通过本体感觉能量估计引导 Actor-Critic，在 DMControl 上压缩相空间体积 $4.18\%\text{--}8.41\%$、节能量最高 $7.80\%$、降低加加速度 $9.38\%$。**但 `PH-Dreamer` 仅面向有限维机器人/视觉基准，依赖本体感觉通道，从未扩展到无限维连续 PDE 场或离散无源积分器（Discrete Passivity），也未解决稀疏部分观测与离线模型利用（Model Exploitation）**。另一方面，[`hns2025`](references.bib) 探索了纯保守（无控制、无耗散）PDE 的哈密顿神经泛函求解器。
- **Koopman 算子与 PDE 解析控制**：2026 年 7 月综述 [`koopmansurvey2026`](references.bib) 系统梳理了 EDMD、Kernel EDMD 误差界以及 Deep Koopman + Koopman MPC 与世界模型架构的联系；Bhan/Shi/Krstic 等人 [`lamarque2025adaptive`](references.bib) 将 Neural Operator 应用于双曲/反应扩散 PDE 的 Backstepping 边界控制，获得了严格的 Lyapunov 稳定证明，但依赖已知显式 PDE 解析结构且主要限于 1D 场景。
- **2026 年 11–12 月两篇高能直接竞品**：
  1. **`Audited Gradients, Anchored Policies`（Kong & Fresca, `arXiv:2611.13203`, 2026 年 11 月 9 日）** [`kong2026audited`](references.bib)：首次提出“动作梯度审计（Action Gradient Audit）”与基于审计梯度拟合的低维锚定控制律（Anchored/Released Policy），在主动流控制中相对无模型 RL 减少 $3\text{--}156\times$ 高保真求解器交互。**局限**：并非统一世界模型，无法做零样本新目标规划（需针对特定流提取特定低维函数族如涡脱落相位），且重度依赖审计后的策略锚定。
  2. **`PLatent`（`arXiv:2612.02247`, 2026 年 12 月 1 日）** [`platent2026`](references.bib)：在 `FluidGym` 的非混沌/混沌双圆柱与 3D 圆柱尾流（$Re=250$）中，利用训练期特权全传感器（200–2416 个传感器）学出由价值、奖励与多步动力学塑造的低维目标表征，再蒸馏至仅观测 **4–16 个表面传感器历史** 的上下文编码器，**仅用稀疏表面测量即恢复了全传感器策略 $98.1\%$ 的减阻率！**
     - **对我们的关键留白**：`PLatent` 明确自陈（第 2.3 节）：*“At deployment, action selection requires only the context encoder and actor; neither rollout model is used for planning.”* 也就是说，`PLatent` 本质上仍是**固定奖励的反应式 SAC 策略（Reactive Policy）**，其潜空间既没有能量守恒/无源耗散（Port-Hamiltonian）或谱稳定性结构，也不能在测试时脱离预训练奖励函数做**零样本 MPC 想象规划**，更缺乏针对噪声与传感器失效的数据同化不确定性推理。

---

## 6. 支柱五：部分可观测性、数据同化（Data Assimilation）与反事实物理场推断

当传感器极度稀疏且带观测噪声时，如何把实时观测同化进世界模型潜状态，并回答反事实干预问题，是科学世界模型区别于通用视频世界模型的另一大高地：

- **同化与控制耦合**：`DA-MIRL`（2025 年 12 月）[`damirl2025`](references.bib) 在 Kuramoto-Sivashinsky（KS）混沌系统上将降阶模型、顺序数据同化（EnKF 风格）与 Off-policy Actor-Critic 结合，实现了部分可观测混沌抑制；`EnFF` [`transue2025enff`](references.bib) 提出免训练的局部流匹配集合滤波器加速高维非高斯同化；`Control-Augmented ARDM`（Srivastava, Pandey, Mandt 等，2025/2026，`arXiv:2510.06637`）[`srivastava2026ardmda`](references.bib) 从随机最优控制视角训练轻量级摊销控制器引导自回归扩散模型进行混沌 PDE 与 ERA5 气象同化，获得数量级加速；[`latentda2026`](references.bib)（2026 年 6 月）揭示了在 3D LDM 潜空间直接做集合平滑（ESMDA）会产生非线性失真与不确定性高估，需要更严谨的潜空间动力学与贝叶斯推断。
- **反事实物理场推断（Counterfactual PDEs）**：`Counterfactual PINNs` [`cfpinn2025`](references.bib) 将参数化 PDE 形式化为结构因果模型（SCM）并定义参数干预 $\gamma \mapsto \gamma'$ 下的反事实算子；[`latentcfem2026`](references.bib)（2026）在 3D 电磁场中构造了潜因果扩散反事实生成实验，但缺乏自回归时序动力学演化与封闭动作循环，且现有扩散方案难以通过**精确可逆 ODE 反演（Abduction）**严格保持同一噪声外源潜变量 $U$ 不变。

---

## 7. 支柱六：2024–2026 主流标准基准与工程生态横向评估

为确保 ICML 2027 审稿人认可且契合 `2026.12.10–12.17`（4–8× PRO 5000 72GB 突发期）与 `12.18–01.22`（2× 4090 24GB + 1× 5080 16GB 稳态期）的算力节奏，我们对当前社区最权威的 PDE 与控制基准做了系统筛选：

| 基准 / 平台 | 发表 / 来源 | 核心 PDE 与物理覆盖 | 动作 / 控制接口 | 稀疏观测支持 | 求解器特性与 PyTorch 原生性 | 43 天内对轻/中算力的友好度 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`FluidGym`** [`becktepe2026fluidgym`](references.bib) | **ICML 2026** | 2D/3D 不可压 NS（圆柱尾流、Fluidic Pinball、空气动力学、2D/3D 湍流、RBC 热对流） | **强支持**（主动流控制 AFC，含多智能体接口） | **支持**（壁面传感器、尾流传感器可配置） | **纯 PyTorch GPU 加速 PICT 求解器，全栈可微，无外部 CFD 依赖，原生 Gymnasium** | **极高（首选主基准）**。单卡 4090/5080 可高速并行 rollout 与计算可微梯度！ |
| **`ControlGym`** [`zhang2024controlgym`](references.bib) | **L4DC 2024** | 10 类无限维 PDE（Burgers、KS、对流扩散反应 CDR、Schrödinger、Wave 等）+ 36 个工业线性系统 | **强支持**（多执行器分布力/源项控制） | **原生支持**（可配传感器数 $n_y$ 与高斯观测噪声 $\Sigma_v$） | **纯 Python / NumPy / PyTorch，可任意调网格维度 $n_s \to \infty$，支持解析矩阵/LQR** | **极高（首选理论与消融基准）**。极适合验证可微控制、稀疏同化与高维标度律。 |
| **`PDE Control Gym`** [`bhan2024pdecontrolgym`](references.bib) | arXiv 2024 | 1D Transport、1D Reaction-Diffusion、2D Navier-Stokes **边界控制** | **强支持**（边界激励，非域内源项） | 可扩展边界/稀疏传感 | Python Gym 包装，内置 **PDE Backstepping** 与优化基线 | **高**。与域内控制的 `ControlGym` 互补，覆盖边界控制难点。 |
| **`DiffPhyCon / SafeDiffCon Suite`** [`wei2024diffphycon`](references.bib), [`hu2025safediffcon`](references.bib) | NeurIPS 2024 / ICML 2025 | 1D Burgers、2D 不可压烟雾（PhiFlow）、2D 水母游动、托卡马克控制 | **强支持**（全轨迹/闭环/安全约束） | 可选掩码扩展 | 基于 PyTorch / PhiFlow，官方开源数据集、检查点与全部强基线 | **高**。可直接在 PRO 5000 上复现并生成标准评估套件（注意 PhiFlow Python 版本隔离）。 |
| **`APEBench`** [`koehler2024apebench`](references.bib) | NeurIPS 2024 | 1D/2D/3D 伪谱统一套件（Burgers、KS、KdV、Advection、Gray-Scott、Fisher-KPP、NS 等） | 可扩展加外力项做反事实干预 | 需自建观测掩码 | **JAX 原生高速可微伪谱求解器**（`Exponax`） | **极高**。`PhysBiasBench` (`2605.29283`) 即基于其构建，极适合作离线反事实场生成。 |
| **`HydroGym`** [`lagemann2026hydrogym`](references.bib) | **Nature 2026** | 2D/3D 经典流体控制（圆柱、pinball、翼型、空腔） | **强支持** | 支持 | 混合后端（FEniCS / m-AIA / 仅部分 JAX 可微），部署依赖重 | **中低**（环境配置较重，43 天周期建议优先用 `FluidGym` 替代，仅作背景引用或局部验证）。 |
| **`The Well`** [`ohana2024thewell`](references.bib) | NeurIPS 2024 | 15 TB / 16 个高保真跨物理仿真（流体、声学、MHD、生物活性物质等） | **无动作控制**（纯被动演化） | 无 | 统一 PyTorch 接口，含部分轻量级 2D 子集（HuggingFace） | **中**。严禁全量下载；仅适合选取 1–2 个 2D 子集用于路线 C/D 的迁移或反事实测评。 |
| **`PDEGym / Poseidon`** [`herde2024poseidon`](references.bib) | NeurIPS 2024 | 6 个预训练家族 + 15 个下游 2D 算子任务（含开源权重 `Poseidon-T/B`） | **无动作控制**（可加边界掩码/条件） | 无 | PyTorch 原生，权重开箱即用 | **高（专用于路线 D）**。可直接加载官方权重做适配器实验，无需重头预训练。 |
| **`RealPDEBench`** [`realpdebench2026`](references.bib) | ICLR 2026 | 5 类真实物理实验系统与对应数值仿真配对 | 含部分实验测量 | 真实观测分布偏移 | 支持 Sim-to-Real 评估 | **中（加分项）**。可作为最终实验加分验证，不宜作为初期主开发环。 |

---

## 8. 截至 2026 年 12 月的五大核心科研空白（Research Gaps）与 ICML 2027 切入机会

综合支柱一至支柱六的前沿脉络，截至 **2026 年 12 月**，PDE 世界模型领域存在五个尚未被解决且审稿人高度买账的“高价值科研空白”：

| 编号 | 尚未解决的科研空白（Research Gap） | 已有最近邻工作及局限 | 对 ICML 2027 实验路线的直接映射 |
| :--- | :--- | :--- | :--- |
| **Gap 1** | **动作条件 PDE-JEPA 的“可规划性与频谱保真度”双重崩塌**：非重建 JEPA 潜空间缺乏动作敏感度保证与多尺度频谱结构，既可能像 `arXiv:2610.03137` 那样在局部控制下发生规划坍缩，也会因预测高精 $\neq$ 动作梯度正确（`arXiv:2611.13203`）而导致潜空间 MPC 失灵 | `PDE-JEPA` (2609.34715) 纯被动无动作；`LeWM` (2603.19312) 的各向同性 SIGReg 破坏 PDE 能谱并无动作雅可比对齐；`Audited Gradients` (2611.13203) 不是免解码测试时规划器 | **路线 A (`ActPDE-JEPA`)**：频谱分层 JEPA + 切空间动作敏感度对齐 + 零样本梯度混合潜空间 MPC |
| **Gap 2** | **无限维 PDE 场下稀疏观测与能量安全的统一世界模型缺失**：缺少一个兼具**严格离散无源能量结构（Discrete Passivity）**、**特权-稀疏神经贝叶斯同化**以及**测试时安全想象规划**的 PDE 世界模型 | `PH-Dreamer` (2605.18303) 仅限有限维机器人；`PLatent` (2612.02247) 仅做反应式稀疏策略，无物理能量结构且不支持规划与目标切换；`DA-MIRL` 无深层结构化潜表征 | **路线 B (`pH-PDE-WM`)**：无限维 Port-Hamiltonian 潜算子 + 辛/离散梯度保结构积分 + 特权蒸馏信念滤波 + 能量塑造安全 MPC |
| **Gap 3** | **潜空间生成式求解器缺乏闭环动作条件、反事实因果反演与实时安全约束**：现有高速潜流求解器只能被动预测，而扩散控制模型又在像素/小波空间采样过慢 | `LGS` (2602.11229) 纯被动无动作无反事实；`DiffPhyCon`/`CL-DiffPhyCon`/`SafeDiffCon` 在高维物理空间采样昂贵；现有反事实 PDE 工作无法依托可逆潜流 ODE 保持外源隐变量严格一致 | **路线 C (`CF-FlowWM`)**：动作条件异步潜流强迫模型 + 精确可逆 ODE Pearl 反事实推理 + 潜空间共形/障碍安全引导 |
| **Gap 4** | **预训练 PDE 基础模型如何无遗忘地升级为少样本可控世界模型**：现有基础模型无法直接响应动作/边界干预，且微调极易引发灾难性遗忘与长程放大失稳 | `Poseidon`/`Walrus` 等均为被动前向预测器；`2605.29283` 揭示放大率失稳；2026 年 11 月研究指出 LoRA 微调边界条件仍会严重遗忘预训练物理家族 | **路线 D (`WorldAdapter-PDE`)**：零初始化控制端口适配器（冻结主干零遗忘）+ 谱收缩双线性 Koopman 控制头 + 少样本跨 PDE MPC |
| **Gap 5** | **“为什么需要世界模型而非神经算子”缺少标准化可证伪的因果/规划基准协议**：多数工作仍在单方程 MSE 上比较，未突出反事实介入、多目标切换与稀疏传感下的闭环代价 | `FluidGym` / `ControlGym` 已就绪但缺针对测试时零样本新目标规划、物理反事实配对与动作梯度审计的统一世界模型评测面板 | **全路线共同交付**：建立统一的控制-规划-反事实-同化四维评测套件，提供决定性消融证据 |
