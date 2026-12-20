# PDE-WM: World Models for Partial Differential Equation Fields (ICML 2027)

## Wave-10｜部分观测下的长期控制

[中文研究报告](results/wave10_analysis_report.md) · [逐项证据](docs/WAVE10_CLAIM_MAP.md) · [外部复审入口](docs/EXTERNAL_REVIEW_BRIEF.md) · [统计与模拟复现](docs/WAVE10_REPRODUCTION.md)

相同状态下选出的动作能否节省整条轨迹的代价？在 Turb 的 32 个独立拟合块中，31 个块内多数初态的累计局部节省为正，500 期总代价却高于零控制。比较其他学习控制器时，高胜率仍可能伴随这种失效。KS 和 Jets 的原始对照没有复现该事件。

![三个任务的主比较与独立复核](results/wave10_figures/confirmation.png)

- 从[十二个主比较](docs/WAVE10_INTERNAL_RESULTS.md)读起。Turb 两组各一条异常，均值如实留空。[缺失值分析](docs/WAVE10_COMPLETION.md)只约束固定记录上的可能范围。
- [逐期否决实验](docs/WAVE10_VETO_RESULTS.md)在每步用真实模拟器重算控制和零动作。即使这一步绝不多花，Turb 的 C 策略仍有 1,089/2,048 个起点在三种离散化下都亏损。换成真实全场后只剩 5 个。两种方案均需额外信息。
- [窗口理论](docs/WAVE10_CRITICAL_WINDOW.md)说明逐期检验和整体规划的区别。[仿射情形](docs/WAVE10_AFFINE_LIMIT.md)给出线性自由转移加共同外力时更小的最坏系数。实际切换流场违反全局非扩张假设。
- [修订的 Wave-9 统计](results/wave9_corrected_analysis_report.md)与[旧协议核对](results/wave9_protocol_audit.md)列清哪些历史结论需要撤回。旧归档保留。
- [多跳变 Jets 的 320 块重训](docs/WAVE10_JETS_PRECISION_RESULTS.md)在 81,920 个 H500 起点上未见五策略联合失败。允许块内任意依赖、假设块间独立，单侧 95% 风险上界为 **0.9318%**。这只涵盖指定策略和标称时步。[依赖性分析](docs/WAVE10_RISK_SENSITIVITY.md)给出上界可超过 1% 的情形。
- [用 CPU 重跑反馈](docs/WAVE10_HOST_RESULTS.md)时，15 项比较各自的总票数相同，Turb 的 10 个逐块判定改变。[单块重训](docs/WAVE10_JETS_PRECISION_RESULTS.md#what-an-anonymous-cpu-reconstruction-reproduced)还改变了 Jets 上 S 与 D 的收益排序，固定权重只换同机策略分组则没有发现记录值差异。
- [ControlGym 训练轮次更正](docs/WAVE10_CG_EPOCHS.md)保留了 17 项通过结论，但 KS 个别拟合对训练顺序敏感。[后续诊断的初态审计](docs/WAVE10_CG_VETO_INPUT_AUDIT.md)披露了两处跨块单精度重复。
- [外部计费对照](docs/WAVE10_CG_VETO_RESULTS.md)发现 ControlGym KS 的 FIR 有 4,109/8,192 个起点在两种局部检查后都亏损。共同反转率区间为 47.51%–52.76%。其中 3,426 个起点两种计价下都多付超过 1%。Burgers 与 Allen–Cahn 的六类提案上均为零次反转。
- [独立复核包](paper/wave10/review/AUDIT.md)可以从公开端点重算统计。完整实验按[执行计划](docs/WAVE10_EXECUTION_PLAN.md)区分开发、预先锁定和事后诊断。
- 论文当前优先评估系统性负结果与机制解释。下文是 Wave-6 时的历史计划，保留当时的投稿判断、设备假设与实验数字，当前裁决见上方报告。

---

## 历史记录 · Wave-1 至 Wave-6

> **Wave-1 至 Wave-6 实验已完成并归档**：围绕 2026-12-11 外部技术审查建议完成全面整改并推进至 **Wave-6**——新增**必须反馈的 2D 环境 `ns2d_phase` 与 8 喷流多尺度环境 `ns2d_jets`（`1000` 轨 / 36 探针）**、**Route B v3（物理核心 vs 稀疏同化严格梯度隔离 + Huber 新息 + 全轨迹 `obs_encoder` + 稳健 Softplus/SmoothL1 读出头 + Woodbury `r=8`）**、**6 维统一深度诊断 `D1–D6`**（含冻结向量场刚性 `rk4` 100% 爆炸 vs `cayley` 0% 爆炸、同步 `batch=1` Pareto、CFL-clean `128x128` 迁移），以及 `ControlGym allen_cahn (noise=0.05/0.5)` 与统一协议 `PDEBench Burgers1D` 评测。最新总览见 [`results/wave6_analysis_report.md`](results/wave6_analysis_report.md) 与 [`docs/EXTERNAL_REVIEW_BRIEF.md`](docs/EXTERNAL_REVIEW_BRIEF.md)。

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
| **Phase 1 突发算力期** | `2026-12-10` – `2026-12-17` | **共享 4–8× RTX PRO 5000 (72 GB)** | 已完成 Wave-1 ~ Wave-6 全套训练、反馈必选环境（`ns2d_phase` / `ns2d_jets`）、Route B v2/v3 迭代、`D1–D6` 诊断、ControlGym 与 PDEBench 评测 |
| **Phase 2 稳态冲刺期** | `2026-12-18` – `2027-01-22` | **2× RTX 4090 (24 GB) + 1× RTX 5080 (16 GB)** | 依据外部审查裁决聚焦 ICML 2027 主线（Route B v3 主线与/或 Route A 多尺度防过拟合补强）、理论完备化与论文成稿 |

---

## 3. 并行路线 A & B 核心技术架构（含 Wave-4/5/6 审稿加固）

| 并行路线 | 核心创新与 Wave-4/5/6 加固机制 | 直接对标与消融基线 | 评测基准与诊断矩阵 |
| :--- | :--- | :--- | :--- |
| **路线 A：`ActPDE-JEPA`** | 修正对称 dyadic 4 频带 `Band-Wise SIGReg` + **同仿真步数同端点 $O(2)$ Rademacher JVP 切空间对齐** + IDM + 无奖励物理观测量读出头 + 梯度混合潜空间 MPC | `act_jepa_endpoints_only`, `act_jepa_no_bands`, `act_jepa_no_idm`, `lewm_pde`, `pdejepa_act`, `fno_mpc`, `fno_hist_mpc` | `burgers1d`, `ks1d`, **`ns2d_phase` (5 seeds)**, **`ns2d_jets` (1000 trajs)**, `ControlGym`, `D1–D6` |
| **路线 B：`pH-PDE-WM` (v3)** | 双端口耗散 pH 单元（$J, R, F_{\text{env}}$）+ **Woodbury (`r=8`) Cayley 保结构积分** + **物理核心（`priv_encoder/decoder/dynamics/readout_head`）与稀疏滤波同化器（Huber 新息 `filter_v2` + 全轨迹 `obs_encoder`）严格梯度隔离** + 校准能量势垒 | `ph_dreamer_rk4`, `ph_wm_fixed_gain`, `ph_wm_no_history`, `unconstrained_rssm`, `fno_mpc`, `fno_hist_mpc` | 8–36 稀疏探针 + 50% 丢包 + 历史打乱、`D2` 500 步物理滚动、`D3` 冻结场刚性缩放、`D4` 同权势垒开关、`D6` `128×128` 超分、`ControlGym` & `PDEBench` |

*(其余备选路线 C `CF-FlowWM` 与路线 D `WorldAdapter-PDE` 规划保留于 [`docs/02_experimental_routes_plan.md`](docs/02_experimental_routes_plan.md)。)*

---

## 4. 仓库结构

```text
PDE-WM/
├── docs/
│   ├── 01_literature_survey.md          # 2021–2026.12 前沿文献调研与科研空白
│   ├── 02_experimental_routes_plan.md   # 四路线设计 + 第 9 节审稿加固与并行执行规范
│   ├── EXTERNAL_REVIEW_BRIEF.md         # 面向外部审查者的最新整改对照与 Waves 4-6 报告摘要
│   └── references.bib                   # 73 条已核验 BibTeX 文献库
├── pde_wm/
│   ├── envs/                            # 可微谱 PDE 环境 (burgers1d / ks1d / ns2d_phase / ns2d_jets / ns2d_turb) 与外部适配
│   ├── losses/                          # 对称 4 频带 SIGReg, Rademacher JVP 切空间对齐, IDM
│   ├── models/                          # ActPDEJEPA, PortHamiltonianPDEWorldModel (v1/v2/v3, Woodbury Cayley/RK4/GRU), ActionFNO (hist 1/2)
│   ├── planners/                        # 梯度混合潜空间 MPC + 多步/部署动作梯度审计
│   └── utils/                           # 显存限额、随机种子、能谱 E(k) 与运行时日志
├── results/
│   ├── wave6_analysis_report.md         # Wave-6 最终报告（Route B v3 1D/外部/1000-traj ns2d_jets + D1–D6 + 坦诚局限）
│   ├── wave5_analysis_report.md         # Wave-5 报告（ns2d_phase 5-seed + ns2d_jets 首次实验 + Wave-6 诊断目标）
│   ├── wave4_analysis_report.md         # Wave-4 报告（反馈必选 ns2d_phase + D1–D6 诊断基线 + ControlGym/PDEBench）
│   ├── wave{4,5,6}_archive/             # Wave-4/5/6 全部轻量汇总表格、D1–D6 JSON/MD 与逐种子 summary（不含 .pt）
│   └── wave{1,2,3}_*/                   # Wave-1/2/3 历史原始汇总与报告（保留不变）
├── scripts/
│   ├── remote/                          # ssh_connect.py (环境变量注入), gpu_scheduler.py (动态共享/独占避让), setup_pro5000_env.sh
│   ├── generate_datasets.py             # 严格划分 train / pert / val_id（仅选模）/ test_id / test_ood
│   ├── run_experiment.py                # 统一训练、闭环/丢包/打乱评测、filter_field_audit 与梯度审计
│   ├── run_wave4_diagnostics.py         # D1–D6 统一深度诊断套件
│   ├── run_wave3_stress_tests.py        # 历史 Wave-3 压力与超分评测
│   ├── run_controlgym_benchmark.py      # ControlGym allen_cahn 外部基准（对齐 C 矩阵 + 实时训练噪声采样）
│   ├── run_pdebench_eval.py             # PDEBench 1D Burgers 统一协议零样本评测
│   ├── summarize_results.py             # 多波次汇总表与统计脚本
│   └── run_pro5000_wave{1..6}.sh        # pro5000 各波次一键并行调度脚本
└── tests/
    ├── test_local_sanity.py             # 本地编译、SSH 密钥规范化与调度器安全单元测试
    └── test_wave{4,5,6}_sanity.py       # Wave-4/5/6 模型 API 契约、AST 与脚本语法测试
```
