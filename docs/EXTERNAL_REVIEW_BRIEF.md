# PDE-WM 外部技术审查材料（ICML 2027 筹备）

本文件按外部审查要求整理，提供 **GitHub 完整代码与实验结果索引（途径 B）** 以及 **全部研究背景与实测数据（第 1–7 项）**，可直接用于方法审查、代码公平性/数据泄漏审计与投稿策略决策。

---

## 一、访问途径（选用 B：GitHub 仓库 `https://github.com/FuZhentao666/PDE-WM`）

已将完整源码、实验脚本、配置文件、分析报告以及 Wave-1/Wave-2/Wave-3 全部轻量级实验结果日志与汇总推送至公共仓库 `FuZhentao666/PDE-WM`（分支 `main`）；为安全与仓库体积起见，未推送 `.pt` 权重文件及任何服务器 SSH 登录信息。核心目录索引如下：

- **模型定义**：
  - Route A（`ActPDE-JEPA`）：`pde_wm/models/route_a_act_jepa.py`
  - Route B（`pH-PDE-WM` + `RK4` / 等参 `unconstrained_gru` / `platent_reactive`）：`pde_wm/models/route_b_ph_wm.py`
  - Neural Operator 基线（坐标增强 `ActionFNO`）：`pde_wm/models/fno_baseline.py`
- **损失函数与规划/审计**：
  - 谱带 `Band-Wise SIGReg`、$O(2)$ Rademacher 切空间敏感度对齐、IDM：`pde_wm/losses/`
  - 梯度混合潜空间 MPC 与动作梯度审计（Kong & Fresca 2026 风格有限差分真梯度 vs 模型反向梯度）：`pde_wm/planners/latent_mpc.py`
- **物理环境与外部适配**：
  - 可微伪谱控制 PDE 环境（`burgers1d` / `ks1d` / `ns2d_turb`）：`pde_wm/envs/spectral_control_envs.py`
  - 外部数据集与环境适配：`pde_wm/envs/external_wrappers.py`
- **数据生成、训练与多轴评测脚本**：
  - 同总预算数据集划分生成：`scripts/generate_datasets.py`
  - 统一训练与评测入口（含 warmup、best-val checkpoint、`drop50%` 插值对齐、6 组消融）：`scripts/run_experiment.py`
  - Wave-3 压力与超分测试：`scripts/run_wave3_stress_tests.py`
  - 外部 `ControlGym (allen_cahn)` 基准：`scripts/run_controlgym_benchmark.py`
  - 外部 `PDEBench (1D Burgers Nu=0.01)` 零样本评测：`scripts/run_pdebench_eval.py`
  - 集群调度入口与分析脚本：`scripts/run_pro5000_wave3.sh`、`scripts/analyze_wave3_results.py`、`scripts/analyze_wave_results.py`
- **完整实验结果与分析报告（JSON/JSONL/CSV/MD）**：
  - Wave-3 总结报告：`results/wave3_analysis_report.md`
  - Wave-2 收敛与六维公平性审计报告：`results/wave2_analysis_report.md`
  - 原始 `summary.json` 与逐 epoch `train_log.jsonl`：`results/wave1_runs/`（48 组）、`results/wave2_runs/`（72 组）、`results/wave3_main/`（72 组）、`results/wave3_ablations/`（36 组）、`results/wave3_stiff_train/`（4 组）、`results/wave3_stress/`、`results/wave3_controlgym/`（14 组）、`results/wave3_pdebench/`
- **调研与规划文档**：`docs/01_literature_survey.md`、`docs/02_experimental_routes_plan.md`、`docs/references.bib`

*(若后续仍需只读 SSH 登录 PRO5000 检查 `.pt` 权重或原始大文件，可另行离线协商临时只读账号。)*

---

## 二、研究背景（第 1–7 项完整说明）

### 1. 研究问题与核心主张

面向非线性/混沌偏微分方程（PDE）物理场的**稀疏感知与零样本闭环控制**，现有工作面临三重矛盾：① 全网格神经算子（如 FNO）在长时滚动中易能量发散、MPC 在线规划延迟随空间维度暴涨，且缺乏观测丢包时的在线同化能力；② 现有潜空间联合嵌入预测架构（JEPA / LeWM / PDE-JEPA）虽规划快、去解码器，却缺少动作敏感度对齐与频带保真约束，导致在二维强非线性湍流控制上动作梯度失真甚至失效；③ 常规物理先验潜在世界模型（如显式积分的 PH-Dreamer 或反应式 PLatent）在强迫外流下易欠拟合、大步长刚性条件下受制于稳定性步长极限，或无法零样本切换未见控制目标。

本项目在 ICML 2027 筹备期同步推进并验证了两条互补技术路线（后续将择一主攻或融合投稿），当前核心主张聚焦如下：

1. **Route A（`ActPDE-JEPA` — 面向全网格快速零样本潜空间控制的谱带动作对齐 JEPA）**：通过多频带 Sobolev SIGReg 正则（保持高/低波数表达不塌缩）联合**严格同总仿真步数预算**的 $O(2)$ Rademacher 切空间动作敏感度对齐（$\cos$ 几何与幅度同步监督）+ 逆动力学模型（IDM）+ 无奖励二次物理观测量读出头，使无解码器潜空间具备与物理场真梯度高度一致的在线规划能力（2D 湍流动作梯度余弦达 **0.852**，闭环控制增益 **+36.35%**，碾压退化为负增益的 `lewm_pde` **-18.68%** 与 `pdejepa_act` **-14.15%**，规划速度比 2D `FNO-MPC` 快 **9.4×**）。
2. **Route B（`pH-PDE-WM` — 面向稀疏带噪与高丢包物理场的耗散 Port-Hamiltonian 世界模型）**：构建带**有界环境供能端口 $F_{\text{env}}$** 的双端口耗散 Port-Hamiltonian 潜空间动力学 + **闭式预测-校正 Cayley 保结构积分**（每步严格满足离散功率平衡，残差仅 **$2.15\times 10^{-7}$–$1.26\times 10^{-6}$**）+ **特权全网格-稀疏传感器神经 Kalman 信念同化** + 哈密顿能量安全势垒 MPC。仅观测 **8–16 个含噪离散探针（2D `<0.4%` 像素，50% 运行时随机丢包）** 即可达到全场领先的闭环控制效果（50% 丢包下在 3 个 PDE 上分别为 **50.83% / 74.07% / 37.63%**，显著反超稀疏插值重建后的 `act_jepa` 与 `fno_mpc`），并在 500 步 2D 湍流开环滚动实现 **0.000** 爆炸率（4.2M 坐标增强 `fno_mpc` 为 **1.000** 全爆炸）及最优 PDEBench 稀疏同化谱误差（**1.260** vs `fno_mpc` **2.130**）。

---

### 2. 方法概要与现有方法的关键区别

| 方法家族 | 核心架构与训练目标 | 与现有代表工作（FNO / U-Net / DPOT / Transolver / 扩散 Surrogate / LeWM / PH-Dreamer / PLatent）的关键区别 |
| :--- | :--- | :--- |
| **`ActPDE-JEPA`（Route A）** | Conv/SpectralBandEncoder（Parseval LayerNorm，4 频带 × 32 维）+ 控制仿射半群预测器（JVP 线性化步进）+ IDM + 二次观测量读出头；训练损失含潜预测 MSE + Band-Wise SIGReg + $O(2)$ 切空间敏感度对齐 + IDM + 观测量读出 | 相比 **FNO / U-Net / DPOT / Transolver**：无需高维解码器做梯度反传，NS2D 规划仅 **74.8 ms/step**（比 2D `FNO-MPC` 的 **703.1 ms/step** 快 **9.4×**）且长时潜空间零爆炸；相比 **扩散类 Surrogate**：单步前向即可微优化 MPC，无需多步去噪采样；相比 **`LeWM` / `PDE-JEPA`**：加入分频带 SIGReg 与 $O(2)$ Rademacher 动作切空间对齐，解决 2D 控制失灵问题 |
| **`pH-PDE-WM`（Route B）** | 特权全网格编码器 + 频谱场解码器 + 低秩分解双端口耗散 pH 单元（$J = UV^T - VU^T, R = \alpha I + LL^T, F_{\text{env}} = m_{\text{env}}\tanh(\cdot)$）+ Cayley 闭式求解器 + 神经 Kalman 信念滤波器；联合训练场重构、1 步+多步潜/场展开、含 0–50% 丢包增强的特权-稀疏信念 NLL+MSE 与读出头 | 相比 **PH-Dreamer**：加入有界环境供能端口 $F_{\text{env}}$ 防止强迫耗散流欠拟合、引入预测-校正 Cayley 显/隐折中求解替代显式 RK4、以及特权-稀疏神经 Kalman 同化（无需测试时全网格）；相比 **PLatent**：将 BC 反应式策略升级为真正可微潜空间想象优化并对比揭示其无法零样本切换新目标的局限；相比 **`unconstrained_rssm`**：内置斜对称/半正定物理结构使动作梯度一致性达 **0.935–0.985**（vs RSSM `0.700–0.893`）与更高 2D/Burgers 控制精度 |
| **物理基线 `FNO-MPC`** | 1D/2D 4 层傅里叶神经算子，注入周期正余弦空间坐标 `coords`（1D `width=64, modes=20`；2D `width=32, modes=16`），以 `0.5*1步MSE + 0.5*多步rollout MSE` 训练，MPC 中直接用物理泛函评价预测场 | 作为严格公平的强物理算子对照；暴露出计算延迟高、无法原生同化稀疏传感、以及 2D 500 步长期开环 100% 数值发散的根本弱点 |

---

### 3. 数据与任务设置

1. **内部可控可微伪谱 PDE 矩阵（`data/generated_v2/*_dataset.pt`）**
   - `burgers1d`：1D 粘性 Burgers 方程（分辨率 `128`，4 个局部高斯执行器，8 个含噪传感器 $\sigma=0.02$，horizon `20`）；ID 粘性 $\nu=0.01$，OOD 迁移测试 $\nu=0.004$。
   - `ks1d`：1D 强迫混沌 Kuramoto–Sivashinsky 方程（分辨率 `128`，8 个执行器，8 个含噪传感器 $\sigma=0.02$，horizon `20`）；ID 强迫幅度 $\mu=0.225$，OOD 测试 $\mu=0.121$。
   - `ns2d_turb`：2D 不可压 Navier–Stokes 涡量场（训练分辨率 `64×64`，4 个余弦模态执行器，16 个稀疏传感器占像素 **<0.4%**，$\sigma=0.02$，horizon `16`）；ID 雷诺数 $Re=100$，OOD 测试 $Re=250$，并额外进行**零样本 `64×64 → 128×128` 分辨率迁移评测**。
   - **严格同总仿真预算划分**：1D 统一 `8,000` 步、2D 统一 `6,400` 步：所有基线与 Route B 使用 `train_100`（`400` 条轨迹）；`act_jepa` / `act_jepa_no_idm` / `act_jepa_no_bands` 使用 `train_95`（`380` 条轨迹）+ `pert_5`（1D `200` 对 / 2D `160` 对 $\epsilon=0.05$ 中心有限差分切向量，总物理步数与 `train_100` 严格相等）；`val_id` 用于每 5 个 epoch 选择最佳验证集 checkpoint 与闭环评测（16 条轨迹）；`val_ood` 与 `audit`（32 状态）独立生成。
2. **外部真实物理基准**
   - **`ControlGym allen_cahn`（`data/generated_v3/controlgym_allen_cahn.pt`）**：调用 `controlgym.make("allen_cahn")`（状态维度 `256`，控制维 `8`，固定观测矩阵 $C \in \mathbb{R}^{10\times 256}$，过程噪声为 `0` 传感器噪声 `0.25`），同样严格匹配预算生成 `240×20` 步（95% 轨迹 + 5% 有限差分对），独立验证集评测 16 条轨迹 × 20 步（2 seeds × 60 epochs）。
   - **`PDEBench 1D_Burgers_Sols_Nu0.01.hdf5`**：通过 HTTP 206 分块流式读取前 `32` 条真实 PDEBench 轨迹（原数据集 201 帧 $\Delta t=0.01$，按 `stride=5` 对齐物理步长 $\Delta t_{\text{eff}}=0.05$ 得 `(32, 41, 1, 128)`，空间线性重采样至 `128`），直接零样本测试 `burgers1d` 各模型（3 seeds）的 40 步开环展开与稀疏观测同化能力。

---

### 4. Baseline 与多轴评测体系

- **全部 8 个主对比方法（80 epochs, 5-epoch Linear Warmup + CosineLR, 3 seeds `[42, 43, 44]`）**：
  - Regime I（全场观测）：`act_jepa` (513K–1.12M)、`lewm_pde` (456K–952K)、`pdejepa_act` (546K–1.16M)、宽匹配坐标增强 `fno_mpc` (677K 1D / 4.20M 2D)
  - Regime II（稀疏观测）：`ph_wm_cayley` (687K–1.21M)、`ph_dreamer_rk4` (687K–1.21M)、等参残差 `unconstrained_rssm` (585K–1.11M)、潜空间想象策略 `platent_reactive` (594K–1.12M)
- **6 组组件消融（80 epochs, 2 seeds `[42, 43]`）**：
  - Route A 消融：`act_jepa_no_sens`（去切空间对齐，并回给 `train_100`）、`act_jepa_no_idm`、`act_jepa_no_bands`
  - Route B 消融：`ph_wm_no_fenv`（$m_{\text{env}}=0$）、`ph_wm_no_barrier`（关闭能量势垒）、`ph_wm_no_kalman`（关闭 Kalman 增益更新）
- **核心评测指标**：
  - 闭环控制增益 `paired_gain_pct`（相对同初值无控制 rollout 的代价下降百分比）：涵盖 **ID 能量稳定** `id_gain%`、**零样本目标能量跟踪** `zs_energy%`、**零样本目标场跟踪** `zs_goal%`、**50% 传感器运行丢包** `drop50%`（全场模型严格从丢包后稀疏探针经核高斯插值重建入模，确保跨范式公平）、**OOD 参数迁移** `ood_gain%`；全部规划方法共用相同 `GradientHybridLatentMPC`（`H=6, N=48, iters=2, grad_steps=4, bound=1.2`）。
  - **动作梯度审计**：`per_state_cosine` 与 `pooled_pearson`（对比模型计算出的动作梯度与高保真 PDE 求解器中心差分真梯度）。
  - **长时/刚性数值稳定性**：100 步与 **500 步**开环 rollout（Rel-L2、对数能谱误差 `spec_log_err`、发散率 `blowup_rate`、最大哈密顿能量 `max_H(z)`）；刚性步长扫描 `dt ∈ {0.2, 0.5, 1.0, 2.0, 4.0}`（100 步）及 **原生 `dt=2.0` 训练**（60 epochs, Seed 42）；单步规划耗时 `ms/step`。

---

### 5. Wave-3 实测结果摘要（均摘自 `results/wave3_analysis_report.md`）

#### (A) Wave-3 主表（3 seeds 均值 ± 标准差，80 epochs）

| env | method | params | id_gain% | zs_energy% | zs_goal% | drop50% | ood_gain% | grad_cos | ms/step |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| burgers1d | `act_jepa` | 512,908 | 55.48 ± 0.98 | 79.54 ± 0.38 | 15.32 ± 1.18 | 32.78 ± 4.16 | 50.97 ± 0.63 | 0.947 | 30.5 |
| burgers1d | `fno_mpc` | 676,737 | **57.39 ± 0.23** | **83.60 ± 0.29** | **23.84 ± 0.17** | 39.70 ± 1.36 | **54.03 ± 0.13** | **0.999** | 101.3 |
| burgers1d | `lewm_pde` | 456,009 | 34.40 ± 2.53 | 70.01 ± 4.84 | -6.46 ± 1.66 | 11.38 ± 8.56 | 32.83 ± 4.39 | 0.765 | 34.3 |
| burgers1d | `pdejepa_act` | 546,188 | 37.44 ± 10.39 | 29.44 ± 46.17 | -246.07 ± 139.15 | 28.12 ± 12.45 | 30.16 ± 9.23 | 0.672 | 38.3 |
| burgers1d | `ph_wm_cayley` | 686,852 | 55.63 ± 0.37 | 37.86 ± 63.34 | -0.18 ± 13.77 | **50.83 ± 3.19** | 52.28 ± 0.91 | 0.985 | 111.4 |
| burgers1d | `ph_dreamer_rk4` | 686,852 | 54.93 ± 1.16 | 35.28 ± 68.06 | 1.91 ± 13.59 | 50.13 ± 3.65 | 51.78 ± 0.86 | 0.984 | 114.3 |
| burgers1d | `unconstrained_rssm` | 585,164 | 43.31 ± 6.75 | -45.60 ± 10.67 | -8.77 ± 2.48 | 37.96 ± 7.74 | 37.62 ± 12.69 | 0.700 | 20.7 |
| burgers1d | `platent_reactive` | 594,000 | 48.72 ± 4.85 | -919.50 ± 63.06 | -483.26 ± 65.69 | 46.15 ± 2.65 | 44.98 ± 5.56 | 0.754 | 0.1 |
| ks1d | `act_jepa` | 645,008 | 92.63 ± 0.59 | 98.15 ± 0.07 | 68.50 ± 0.67 | 55.88 ± 3.97 | 87.82 ± 0.84 | 0.904 | 34.5 |
| ks1d | `fno_mpc` | 676,993 | **93.82 ± 0.45** | **98.82 ± 0.07** | **69.21 ± 1.08** | 59.43 ± 2.35 | **90.45 ± 0.69** | **0.985** | 153.0 |
| ks1d | `lewm_pde` | 588,109 | 85.56 ± 1.27 | 93.80 ± 1.38 | 61.49 ± 1.38 | 42.85 ± 6.60 | 82.96 ± 2.67 | 0.777 | 30.8 |
| ks1d | `pdejepa_act` | 678,288 | 56.79 ± 20.37 | 85.28 ± 3.35 | -2.95 ± 29.41 | 11.14 ± 38.21 | 40.53 ± 21.78 | 0.553 | 28.4 |
| ks1d | `ph_wm_cayley` | 720,388 | 86.52 ± 0.95 | 93.89 ± 2.84 | 57.01 ± 1.34 | 74.07 ± 4.82 | 80.16 ± 2.37 | 0.976 | 166.4 |
| ks1d | `ph_dreamer_rk4` | 720,388 | 86.69 ± 0.61 | 93.29 ± 2.25 | 57.13 ± 1.55 | 72.01 ± 7.70 | 79.85 ± 2.81 | 0.977 | 101.0 |
| ks1d | `unconstrained_rssm` | 588,500 | 86.15 ± 1.39 | 94.07 ± 0.91 | 62.42 ± 0.95 | **74.80 ± 0.65** | 77.94 ± 2.52 | 0.950 | 21.3 |
| ks1d | `platent_reactive` | 597,852 | 78.40 ± 11.49 | 66.14 ± 15.13 | -206.36 ± 24.03 | 66.44 ± 15.43 | 64.16 ± 20.03 | 0.948 | 0.1 |
| ns2d_turb | `act_jepa` | 1,124,236 | 36.35 ± 1.01 | 69.98 ± 1.05 | 12.24 ± 6.73 | 21.70 ± 3.93 | 38.18 ± 0.88 | 0.852 | 74.8 |
| ns2d_turb | `fno_mpc` | 4,199,937 | **38.54 ± 0.37** | **72.62 ± 0.48** | **25.34 ± 2.46** | 35.46 ± 2.21 | **39.78 ± 0.40** | **0.989** | 703.1 |
| ns2d_turb | `lewm_pde` | 952,265 | -18.68 ± 4.76 | -59.04 ± 15.69 | -97.07 ± 14.82 | 18.28 ± 1.78 | -15.51 ± 5.52 | 0.685 | 85.5 |
| ns2d_turb | `pdejepa_act` | 1,157,516 | -14.15 ± 12.33 | -46.73 ± 33.76 | -81.70 ± 27.31 | 8.40 ± 7.42 | -16.03 ± 15.46 | 0.759 | 74.2 |
| ns2d_turb | `ph_wm_cayley` | 1,207,908 | 37.73 ± 0.12 | 71.52 ± 0.08 | 19.02 ± 1.62 | **37.63 ± 0.07** | 38.22 ± 0.29 | 0.935 | 207.9 |
| ns2d_turb | `ph_dreamer_rk4` | 1,207,908 | 37.64 ± 0.30 | 71.49 ± 0.33 | 19.45 ± 1.02 | 37.51 ± 0.10 | 38.14 ± 0.44 | 0.931 | 273.6 |
| ns2d_turb | `unconstrained_rssm` | 1,106,220 | 34.04 ± 0.79 | 67.41 ± 1.05 | 15.41 ± 0.68 | 35.33 ± 0.47 | 35.10 ± 0.52 | 0.893 | 59.6 |
| ns2d_turb | `platent_reactive` | 1,115,056 | 11.92 ± 27.16 | 19.80 ± 64.77 | -215.28 ± 56.57 | 14.03 ± 27.81 | 11.63 ± 26.33 | 0.906 | 0.1 |

#### (B) 组件消融摘要（2 seeds vs 3 seeds 旗舰参考，完整表见报告第 3 节）

- **Route A 消融 (`burgers1d / ks1d / ns2d_turb`)**：
  - `act_jepa_no_idm`：ID Gain 分别跌 **-22.59 / -15.30 / -10.80 pts**（`zs_goal%` 全跌为 `-17.55 / -28.95 / -20.58`）；
  - `act_jepa_no_bands`：1D 微降（`-1.64 / -1.51`），2D `ns2d_turb` 暴跌 **-16.85 pts**（`36.35% → 19.50%`，`drop50%` 跌至 `9.58%`）；
  - `act_jepa_no_sens`：1D 持平（`+0.13 / +0.33`），2D `ns2d_turb` 大跌 **-10.89 pts**（`grad_cos 0.852 → 0.657`）。
- **Route B 消融 (`burgers1d / ks1d / ns2d_turb`)**：
  - `ph_wm_no_kalman`：ID 降 **`-0.81 / -3.29 / -5.64 pts`**，`ns2d_turb zs_goal%` 崩塌至 **-27.49%**（完整版为 **+19.02%**），`ks1d drop50%` 降 **-10.88 pts**；
  - `ph_wm_no_fenv`：`ks1d` ID 降 **`-4.63 pts`**、`drop50%` 降 **`-9.37 pts`**、`ood` 降 **`-10.55 pts`**（而在 `burgers1d` 上 `zs_energy%` 反而稳定升至 `75.75±1.80%`）；
  - `ph_wm_no_barrier`：常规 `dt=0.2` 工况与完整版差距极小（`+0.09 / -0.37 / +0.00 pts`）。

#### (C) 500 步开环、刚性步长、`64×64 → 128×128` 迁移与外部基准摘要

1. **500 步开环与原生 `dt=2.0` 刚性训练（3 seeds / 1 seed）**：
   - `ns2d_turb` 500 步开环：`fno_mpc` **`blowup_500 = 1.000`**（`SpecErr = 25.966`, `rel_l2 = 59,599.4`）；`ph_wm_cayley` **`blowup_500 = 0.000`**（`SpecErr = 2.023`, `rel_l2 = 2.150`）；`unconstrained_rssm` `SpecErr = 4.112`。
   - `dt ∈ [0.2, 4.0]`（基于 `dt=0.2` 模型扫描）：`ph_wm_cayley` 与 `ph_dreamer_rk4` `blowup_100` 均为 `0.000`；但在原生 **`dt=2.0` 训练**中，`ks1d` 上 `ph_wm_cayley` 的 `Max H(z)` 明显更紧（**55.49** vs RK4 **138.75**），`ns2d_turb` 上 `ph_wm_cayley` 领先 RK4（ID **37.25%** vs **35.91%**, `ood` **37.05%** vs **35.51%**, 延迟 **84.3 vs 119.0 ms**）。
2. **NS2D 零样本 `64×64 → 128×128` 分辨率迁移（3 seeds）**：
   - 闭环控制：`fno_mpc` `38.96±0.60%` / `drop50% 33.26%`；`ph_wm_cayley` **`38.10±0.28%` / `drop50% 38.08%`（全场最高）**；`act_jepa` `26.57±0.33%` / `drop50% 21.18%`；`unconstrained_rssm` `grad_cos` 跌至 `-0.160`。
   - 100 步开环稳定性：`act_jepa` / `fno_mpc` 为 `0.000` blowup，全部 Regime II 模型出现 `0.250` blowup。
3. **外部 `ControlGym allen_cahn`（2 seeds, 60 epochs）与 `PDEBench Burgers Nu=0.01`（3 seeds 零样本）**：
   - `ControlGym allen_cahn` ID / Drop50 / GradCos：`fno_mpc` **10.51±0.19% / 7.94% / 0.939** > `act_jepa` **4.51±0.70% / 2.31% / 0.384** > `ph_wm_cayley` **0.61±0.49% / 0.80% / 0.573** > `ph_dreamer_rk4` `-0.13±9.35%` > `unconstrained_rssm` `-1.07±7.98%`。
   - `PDEBench 1D Burgers`（32×40 步零样本）：`ph_wm_cayley` 取得最优开环 Rel-L2（**1.0949** vs `fno_mpc 1.1387` / `rssm 2.0764`）、最优稀疏同化谱误差（**1.260** vs `rssm 1.814` / `fno_mpc 2.130`）且 `blowup=0.000`（`fno_mpc` 为 `0.010`）。

---

### 6. 目标与约束

- **目标会议与时间表**：ICML 2027（摘要 **`2027-01-14 AoE`**，全文 **`2027-01-22 AoE`**，两阶段一审筛查 **`2027-02-23`**，正文 8 页限制）。
- **算力预算**：`2026-12-10 ~ 12-17` 拥有共享 4–8× RTX PRO 5000 (72 GB) 突发算力；`2026-12-18 ~ 2027-01-22` 为 2× RTX 4090 (24 GB) + 1× RTX 5080 (16 GB)。

---

### 7. 当前核心困惑（希望审查重点剖析）

1. **Route B 中 `Cayley` vs `RK4` 与安全势垒的区分度不足**：由于 `DissipativePortHamiltonianCell._operators` 里 `0.5/sqrt(rank) * tanh` 强限制了 `||J-R||` 谱半径，导致即便测到 `dt=4.0`，显式 `ph_dreamer_rk4` 也未出现数值爆炸，主指标与 `ph_wm_cayley` 高度接近；且 `ph_wm_no_barrier` 在常规工况差异极小。如何修改算子尺度/引入真正多尺度刚性 PDE，使 Cayley 积分的 A-stability 与能量势垒优势在理论和数值上拉开决定性差距？
2. **坐标增强 `FNO-MPC` 在干净短时全网格上略微领先**：Wave-3 修复周期坐标与宽度后，`fno_mpc` 在 3 个内部 PDE 干净短时 ID/OOD 上领先 `act_jepa` `1.2–2.2 pts`，在 `ControlGym allen_cahn` 上也拿了第一（10.51% vs `act_jepa` 4.51% / `ph_wm_cayley` 0.61%），尽管 `fno_mpc` 存在 **2D 500 步 100% 爆炸、延迟 703ms（慢 3.4×–9.4×）、`drop50%` 明显退化与参数 3.5× 膨胀** 等硬伤。从严格审稿人角度看，这种主表 Trade-off 是否仍有足够说服力？
3. **Route A 的 `no_sens` 在 1D 与全量持平，仅在 2D `ns2d_turb` 拉开 +10.89 pts**：在低维 1D 上 `act_jepa_no_sens`（`55.62% / 92.95%`）甚至与全量持平（`55.48% / 92.63%`），而在 2D 湍流上切空间对齐带来 `+10.89 pts` 巨大提升。这一维数依赖的现象应如何解释与验证？
4. **Route B 的三处局部短板排查**：
   - `burgers1d` 上 `ph_wm_cayley` 的 `zs_energy%` 为 `37.86±63.34%`（方差极大，但 `no_fenv` 却高达 `75.75±1.80%`），疑似自由供能端口干扰局部稳态目标切换；
   - `64×64 → 128×128` 的 100 步稀疏同化 rollout 全部 Regime II 模型出现 `0.250` blowup；
   - `ControlGym allen_cahn`（固定非均匀 10 传感 + 高传感器噪声 `0.25`）上 `ph_wm_cayley` 仅 `+0.61%`。
5. **最终投稿决策与代码合规审计**：在有限时间窗口内，是应当 ① **聚焦 Route B 单篇主投 ICML 2027**、② **将 Route A 与 Route B 融合为统一架构 `pH-ActJEPA`**、还是 ③ **双线补强拆成两篇**？同时请基于 GitHub 仓库源码重点审计：是否存在隐藏的**数据泄漏**、**评测公平性漏洞**（例如稀疏插值方式、验证集使用方式、跨范式可比性）或**超参偏差**。
