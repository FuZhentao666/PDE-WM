# PDE-WM: World Models for Partial Differential Equation Fields (ICML 2027)

> **当前状态（Wave-1 / Wave-2 / Wave-3 实验已完成并归档）**：已完成 **路线 A（`ActPDE-JEPA`）** 与 **路线 B（`pH-PDE-WM`）** 的三波次实验矩阵：Wave-3 主实验 `72` 组（3 PDE × 8 方法 × 3 seeds × 80 epochs + warmup + best-val ckpt）、组件消融 `36` 组、`dt=2.0` 刚性训练 `4` 组、`500` 步与 `dt ∈ [0.2, 4.0]` 压力测试 `188` 条、NS2D `64×64 → 128×128` 零样本超分 `24` 条，以及外部 `ControlGym (allen_cahn)` `14` 组与 `PDEBench (Burgers Nu=0.01)` `24` 组零样本评测。完整汇总见 [`results/wave3_analysis_report.md`](results/wave3_analysis_report.md) 与 [`docs/EXTERNAL_REVIEW_BRIEF.md`](docs/EXTERNAL_REVIEW_BRIEF.md)。

---

## 1. ICML 2027 投稿与审稿关键约束

- **投稿开放**：`2027-01-08`
- **摘要截稿（Abstract Deadline）**：**`2027-01-14 (AoE)`**
- **全文截稿（Full Paper Deadline）**：**`2027-01-22 (AoE)`**
- **两阶段审稿新政（Two-Stage Reviewing）**：一阶段由 AC 与 SAC 联合快速筛查，明显不达标稿件将于 **`2027-02-23`** 收到一阶段拒稿通知；通过初筛的稿件进入完整外部评审（最终决定 **`2027-05-03`**）。
- **篇幅与类型**：正文严格不超过 **8 页**（录用后 9 页），主选 Contribution Type **`General`**，并附带 Impact Statement。

---

## 2. 算力预算与两段式执行策略

| 阶段 | 时间窗口 | 可用硬件资源 | 核心任务分工 |
| :--- | :--- | :--- | :--- |
| **Phase 1 突发算力期** | `2026-12-10` – `2026-12-17` | **共享 4–8× RTX PRO 5000 (72 GB)** | 已完成 Wave-1 (48) + Wave-2 (72) + Wave-3 (112) 全套训练及 Stress / ControlGym / PDEBench 评测；后续支持 Wave-4 定点补强 |
| **Phase 2 稳态冲刺期** | `2026-12-18` – `2027-01-22` | **2× RTX 4090 (24 GB) + 1× RTX 5080 (16 GB)** | 确定最终论文主线（路线 B / 融合 / 双线补强）、追加多尺度刚性与高维控制实验、理论完备化与论文成稿 |

---

## 3. 并行路线 A & B 核心技术架构（含 Reviewer #2 加固）

| 并行路线 | 核心创新与加固机制 | 直接对标与避让的 2026 竞品 | 评测基准组合 |
| :--- | :--- | :--- | :--- |
| **路线 A：`ActPDE-JEPA`** | 分带 `Band-Wise SIGReg`（Sobolev 分辨率无关频谱保真）+ **$O(2)$ Rademacher 切空间敏感度对齐（同总仿真预算）** + IDM + 无奖励物理观测量读出头 + 梯度混合零样本 MPC | `PDE-JEPA`, `LeWM`, 坐标增强 `FNO-MPC` | 1D Burgers, 1D KS, 2D NS2D (`64→128`), `ControlGym allen_cahn`, `PDEBench Burgers` |
| **路线 B：`pH-PDE-WM`** | **双端口耗散吸引球** Port-Hamiltonian 潜算子（含供能端口 $F_{\text{env}}$）+ **闭式预测-校正 Cayley 保结构积分** + **特权-稀疏神经 Kalman 信念同化** + 能量安全势垒 MPC | `ph_dreamer_rk4`, 宽匹配残差 `unconstrained_rssm`, 潜空间想象 `platent_reactive`, 坐标增强 `FNO-MPC` | 8–16 稀疏探针 + 50% 丢包, 500 步/`dt∈[0.2,4.0]` 刚性压力测试, `64→128` 迁移, `ControlGym`, `PDEBench` |

*(其余两条已调研备选路线 C `CF-FlowWM` 与路线 D `WorldAdapter-PDE` 完整规划亦保留在 [`docs/02_experimental_routes_plan.md`](docs/02_experimental_routes_plan.md) 中。)*

---

## 4. 仓库结构

```text
PDE-WM/
├── docs/
│   ├── 01_literature_survey.md          # 2021–2026.12 前沿文献调研与科研空白
│   ├── 02_experimental_routes_plan.md   # 四路线设计 + 第 9 节审稿加固与并行执行规范
│   ├── EXTERNAL_REVIEW_BRIEF.md         # 面向外部审稿/独立审查的完整研究与结果摘要
│   └── references.bib                   # 73 条已核验 BibTeX 文献库
├── pde_wm/
│   ├── envs/                            # 可微谱 PDE 环境 (Burgers/KS/2D-NS) 与 ControlGym/PDEBench 适配器
│   ├── losses/                          # Band-Wise SIGReg, Rademacher JVP 切空间对齐, IDM
│   ├── models/                          # ActPDEJEPA, PortHamiltonianPDEWorldModel (Cayley/RK4/GRU), 坐标增强 ActionFNO
│   ├── planners/                        # 梯度混合潜空间 MPC + 动作梯度审计 (cos theta / Pearson / sign)
│   └── utils/                           # 显存限额安全控制、随机种子、能谱 E(k) 与日志
├── results/
│   ├── wave3_analysis_report.md         # Wave-3 全面分析报告（主表/消融/刚性/超分/ControlGym/PDEBench）
│   ├── wave2_analysis_report.md         # Wave-2 收敛与六维审稿公平性审计报告
│   └── wave{1,2,3}_*/                   # 全部轻量 JSON/JSONL/CSV/MD 原始实验汇总（不含 .pt 权重）
├── scripts/
│   ├── remote/                          # ssh_connect.py (环境变量注入连接), gpu_scheduler.py, setup_pro5000_env.sh
│   ├── generate_datasets.py             # 严格同总预算离线/扰动/特权-稀疏数据集生成
│   ├── run_experiment.py                # 统一训练、评测、消融与审计主入口
│   ├── run_wave3_stress_tests.py        # 500 步 / 刚性 dt / 64->128 NS2D 超分压力评测
│   ├── run_controlgym_benchmark.py      # ControlGym allen_cahn 外部闭环控制评测
│   ├── run_pdebench_eval.py             # PDEBench 1D Burgers HTTP-Range 零样本稀疏同化评测
│   ├── analyze_wave3_results.py         # Wave-3 报告自动生成脚本
│   └── run_pro5000_wave{1,2,3}.sh       # pro5000 一键波次调度脚本
└── tests/
    └── test_local_sanity.py             # 本地零依赖单元测试（编译/调度器安全/密钥规范化）
```
