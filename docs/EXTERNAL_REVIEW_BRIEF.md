# PDE-WM 外部技术审查材料｜Wave-10

[中文主报告](../results/wave10_analysis_report.md) · [证据索引](WAVE10_CLAIM_MAP.md) · [原始清单](../results/wave10_manifest.json) · [复现命令](WAVE10_REPRODUCTION.md)

## 本轮确认结果与反方审读

[八项登记结果](WAVE10_RISK_CONFIRMATION.md) · [2,048 对独立数值核算](WAVE10_RISK_CONFIRMATION_RK.md) · [反方模拟评审](WAVE10_FINAL_REVIEW.md)

八卡 1,536 项计分已整体结束。物理驱动干预和真场联合规划各通过 32/32 个新拟合块，五项预测均未通过。请重点核对第 3 项中真场权限、首动作方向和实际努力的共同变化，第 5 项按条件组平均的基线规则，以及第 8 项在相同初态下的标签换号。对筛选历史的预报使用已经受模拟器影响的动作，纯传感器路径单列。旧五家族的 191 项和本次八项各自解释。另行归档的补充训练没有评价结果。

## 请先检查三个可能推翻主张的地方

1. **基线能否解释改善。** 比较 C 与 S 的损失干预，再看直接反馈 D、线性历史 FIR 和解析控制。KS 和 Jets 虽然比零控制好，但 C 相对 D 的合格胜出只有 9/32 与 20/32。检查[部署的信息和监督预算](WAVE10_METHOD_DESIGN.md)，尤其注意扩展模拟、已知物理和未来扰动之间的差别。
2. **比值失效是否影响方向。** Turb 交叉组有一个非有限分子，独立组有一个非有限共用分母。检查[原始口径](WAVE10_INTERNAL_RESULTS.md)、[前缀和成对上界](WAVE10_COMPLETION.md)及[外部任务原生代价](WAVE10_CG_RESULTS.md)。任何删失均值或替换时钟都可能夸大结论。
3. **单步比较究竟约束了什么。** [撤控记录](../results/wave10_archive/replication/withdrawal_blocks.csv)的局部节省之和为正，允许一些时期动作变差。[逐步非劣](WAVE10_STAGE_BOUND.md)、[逐步真最优](WAVE10_GREEDY.md)与[有界输入和外部驱动](WAVE10_FORCED.md)采用不同假设。请分别核对量词、边界、反例、与瞬时流体控制和经典策略改进的关系。

另请核查[提前一期获得信号的界](WAVE10_EARLIER.md)。相同初态源、正确后验、当期最优是核心假设。先看式 (3) 对非高斯历史是否成立，再区分信息交错和一般嵌套两种顺序。两测点剪切流反例涉及期望代价之比。请检查全程最优策略可忽略信号的理由为何不能直接用于固定的单步规则。

## 容易混淆的实验量

| 证据 | 干预 | 不能由此推断 |
| --- | --- | --- |
| [31/32 个 Turb 块出现局部节省与全程亏损并存](WAVE10_MAJORITY.md) | 在每个实际到达的状态比较零动作和当前动作。累加结果，在块内检查是否有过半起点反转 | 不能推断每个动作都合格 |
| [1,089/2,048 个 Turb 起点在三种设置上均反转](WAVE10_VETO_RESULTS.md) | 每步以真实模拟器拒绝即时不节省的提案，并把实际动作送回估计器。同一读出改用真实场后有 5 个共同反转 | 不能把特权模拟、真值和稀疏观测当成同一信息预算 |
| [ControlGym KS 上 FIR 在 4,109/8,192 个起点共同反转](WAVE10_CG_VETO_RESULTS.md) | 在实际受控轨迹上分开切换反馈和计价。项目轨迹换算后 70 个盈亏标签改变，在固定项目计价下替换轨迹后改变 804 个 | 两个规则各有 26 个拟合块反转过半，交集只有 14 块过半。该部分复用拟合且有两处单精度历史重复 |
| [1,375/1,413 个首次超支被消去](WAVE10_CROSSING_RESULTS.md) | 只在最细设置上 C 的反转起点，固定已经到达的状态，在首次超支的这一期同时去掉外力并重做选择 | 不能推断从头删除外力就能挽救这些轨迹。固定第 50 期时还会出现新超支 |

请再核对两组边界。第一，[累计检查](WAVE10_CRITICAL_WINDOW.md)和[逐项检查](WAVE10_SEPARATE_LIMIT.md)都只预见一次动作的后续影响。第二，[仿射系统的过渡尺度](WAVE10_AFFINE_LIMIT.md)和[固定系统的长期界](WAVE10_FIXED_DRIVE.md)改变了不同的量词。[切换流反例](WAVE10_EXPANSION.md)说明不能用这些系数直接预测实验的 H500 代价。

## 统计和执行细节

请分别核对以下证据。

- **风险上限。** 在独立重训的 32 块上，KS 和 Jets 每个主策略都没有记录到失败。各块的 256 个起点共用同一个拟合。对允许块内相关的[边际风险](WAVE10_BLOCK_RISK.md)，即使 32 块全为零，单项 95% 上界仍有 8.94%。[后续 320 块](WAVE10_JETS_PRECISION_RESULTS.md)在多跳变 Jets 上使用五策略联合事件，0/81,920 对应单侧 95% 上界 0.9318%。请检查[只允许一对分块相关的反例](WAVE10_RISK_SENSITIVITY.md)。若边际风险也可不同，上界可达 1.0295%。不应把 256 条共享拟合的记录看成 256 个独立重训。
- **不同研究的多重比较。** [6,112 次判定复算](../paper/wave10/review/MULTIPLICITY.md)覆盖 191 个预定方向。分别按各自检验族校正时有 83 项通过，事后合并校正后为 79 项。请查[逐项变化](../results/wave10_archive/all_families/sensitivity.csv)，并注意统一校正无法消除看过早期结果后设计后续问题的影响。
- **随机性复用。** [ControlGym 轮次更正](WAVE10_CG_EPOCHS.md)复算了全部 96 个受影响拟合和 120 个评测，投票有十次变化，54 项检验的通过名单不变。KS 某一块的 pH 代价却从 204.54 升至 514.18。各拟合用相同数据和同样的验证准则，不保证训练次序的变化无害。
- **初态重合。** [额外 ControlGym 诊断](WAVE10_CG_VETO_INPUT_AUDIT.md)中，KS 有两个起点单精度舍入后分别与另一块的训练场和测试场相同。原生双精度下可区分，两个都保留。请检查是否仍有对这批数据的完全独立声明。
- **可复现范围。** Linux 重建了[首批 111 个评测输入集](WAVE10_INPUT_REPLAY.md)和[追加的 320 个输入集](../results/wave10_archive/evidence/refit_inputs.json)。在 Windows 上，主研究第一例有测量噪声末位差异。请区分在新平台上重算端点、重放动作、重新闭环和从头重训。核对[技术作业清单](WAVE10_TECHNICAL_INDEX.md)是否避免重复计数。
- **数值差异。** [CPU 闭环](WAVE10_HOST_RESULTS.md)的 15 项总票数全都不变，但 480 个逐块判定有 10 个改变。[指定 Jets 重训](WAVE10_JETS_PRECISION_RESULTS.md#what-an-anonymous-cpu-reconstruction-reproduced)中 S 与 D 的均值顺序反转。[改变分组](WAVE10_PANEL_WIDTH.md)的 25,600 对记录摘要均一致。请指出每项比较还同时改变了哪些因素。

## 建议复核顺序

先从[Wave-9 原始审计](../results/wave9_protocol_audit.md)和[修正报告](../results/wave9_corrected_analysis_report.md)检查基准。按[内部预设](WAVE10_INTERNAL_PREREGISTRATION.md)和[外部预设](WAVE10_CG_BLOCKS_PREREGISTRATION.md)核对所有指定方向，尤其是未通过的方向。随后检查[失效定位](WAVE10_FAILURE_DIAGNOSIS.md)、[动作回放](WAVE10_SIGNED_REPLAY_RESULTS.md)、[频带和步长](WAVE10_RESOLUTION_RESULTS.md)与[持续强迫](WAVE10_PERSISTENCE_RESULTS.md)。旧训练标签上的新路径不等于新的独立重训。

[主比较复算程序](../paper/wave10/review/README.md)和[干预复算程序](../paper/wave10/review/PATHS.md)只需 NumPy 即可读取打包端点。它们无法验证上游模拟代码是否正确。完整训练和模拟需要按[历史版本清单](WAVE10_SIMULATION_REPLAY.md)另行执行。检查[相关工作](WAVE10_RELATED_WORK.md)与[创新性审计](WAVE10_NOVELTY_AUDIT.md)时，请指出可能已经包含同一判据的已有研究。

此文件用于具名技术复审。公开链接可识别项目身份。匿名送审时需要单独检查正文、附件和元数据。

---

## 历史材料 · Wave-4/5/6

本文件按外部技术审查要求整理，提供 **GitHub 完整代码与实验结果索引（途径 B）**、**针对 2026-12-11 Wave-3 审查结论的逐条闭环整改对照**，以及 **Wave-4/5/6 全部实测结果、架构演进与公开局限（供裁决 ICML 2027 主线投稿决策）**。

---

## 一、访问途径（途径 B：GitHub 仓库 `https://github.com/FuZhentao666/PDE-WM`）

已将最新源码、单元测试、实验脚本、分析报告以及 **Wave-1 至 Wave-6 全部轻量级实验汇总与逐种子 JSON（不含 `.pt` 权重及原始大轨迹张量）** 推送至公共仓库 `FuZhentao666/PDE-WM`（分支 `main`）；仓库已扫描确认无任何 IP、用户名、密钥或私钥路径。核心目录索引如下：

- **核心模型与架构演进**：
  - **Route A（`ActPDE-JEPA`）**：`pde_wm/models/route_a_act_jepa.py`（Wave-4 修复 1D 4 个对称 dyadic Fourier 频带划分；Wave-4/5/6 完成多维度消融与 5 种子验证）
  - **Route B（`pH-PDE-WM` v1 / v2 / v3 + `ph_dreamer_rk4` / `unconstrained_rssm`）**：`pde_wm/models/route_b_ph_wm.py`
    - **Wave-5（`filter_v2`）**：引入 `obs_pred_head` 新息残差同化（`y_curr - h_obs(mu_prior)`）与低秩 Woodbury（`3r x 3r`, `r=8`）Cayley 求解；
    - **Wave-6（`route_b_v3`）**：**物理核心 vs 稀疏同化严格梯度隔离**（`detach_dynamics_params=True`、`z_priv_all.detach()` 输入 `obs_pred_head`、`readout_head` 仅监督纯特权状态 `ro_priv`）、Huber 截断新息、全轨迹 `obs_encoder` 监督、以及 `softplus + SmoothL1 + z^2/(1+0.1z^2)` 稳健读出头；通过 `"route_b_version"` 保持对 Wave-4/5 权重 `strict=True` 兼容。
  - **神经算子基线（`ActionFNO` / `ActionFNO(history_len=2)`）**：`pde_wm/models/fno_baseline.py`
- **物理环境与外部基准适配**：
  - `pde_wm/envs/spectral_control_envs.py`：`burgers1d`、`ks1d`、反馈必须的 `ns2d_phase`（每回合随机强迫相位），以及 Wave-5/6 新增的多尺度 2D 涡流喷流 **`ns2d_jets`**（8 个跨全部 4 个 dyadic 频带的正交高斯涡旋喷流执行器 + 36 个均匀稀疏探针，零动作/常动作均无法控制）。
  - `scripts/run_controlgym_benchmark.py`：提取官方 `env.C` 坐标 `[0, 25, ..., 225]` 与真实噪声量纲，Wave-6 起每训练 batch 实时重采样传感器噪声；保留 `val_id`（24 轨仅选模）与 `test_id`（32 轨汇报）严格隔离，默认同时评测官方 `noise_std=0.5`（`cov=0.25`）与 `0.05`。
  - `scripts/run_pdebench_eval.py`：统一 32 轨 × 40 步 × 8 传感器（`noise_std=0.02`）匹配协议评测开环 + 稀疏同化物理误差与能谱误差。
- **统一诊断、评测与汇总脚本**：
  - `scripts/generate_datasets.py`：严格分离 `train_100` / `train_95 + pert_5`（同总物理步预算）、`val_id`（选模专用）与独立 `test_id`（64 轨）/ `test_ood`（64 轨）。
  - `scripts/run_experiment.py`：闭环评测、全网格稀疏插值对齐基线、历史打乱（`shuffled_history_control`）、滤波更新前后物理场审计（`filter_field_audit`）、多步与部署状态动作梯度审计（`h1/h3/h6` heldout + deployed）。
  - `scripts/run_wave4_diagnostics.py`：统一 6 维深度诊断套件 `D1`（解析反馈证明）/`D2`（500 步物理场展开）/`D3`（冻结权重刚性步长缩放）/`D4`（同权重安全势垒开关）/`D5`（同步 `batch=1` 时延–代价 Pareto）/`D6`（零样本 `64x64 -> 128x128` CFL-clean 超分迁移）。
- **Wave-1 ~ Wave-6 轻量归档与报告**：
  - Wave-6 总结报告：**`results/wave6_analysis_report.md`**（含归档 **`results/wave6_archive/`**，内含 `route_b_1d_summary.{csv,md}`、`ns2d_jets_summary.{csv,md}`、`controlgym_{n005,n050}_summary.{json,md}`、`pdebench_matched_summary.{json,md}`、`diagnostics_{jets,1d}.{json,md}` 与 69 组逐种子明细 `wave6_per_seed_summary.json`）
  - Wave-5 总结与归档：`results/wave5_analysis_report.md`、`results/wave5_archive/`
  - Wave-4 总结与归档：`results/wave4_analysis_report.md`、`results/wave4_archive/`
  - Wave-1/2/3 历史归档：`results/wave{1,2,3}_*/`、`results/wave{2,3}_analysis_report.md`

---

## 二、对 2026-12-11 Wave-3 外部审查意见的逐条整改核验

| Dec 11 审查意见 | 整改措施与代码位置 | Wave-4/5/6 实测验证结果 |
| :--- | :--- | :--- |
| **1. `ns2d_turb` 常动作 `-1` 可拿 39–40% 增益，无法证明反馈控制** | 引入相位随机外力 **`ns2d_phase`** 与多尺度 **`ns2d_jets`**（`pde_wm/envs/spectral_control_envs.py`）；所有环境均执行 `D1` 解析基线复算（`run_wave4_diagnostics.py`） | **`D1` 全环境 64 轨配对复算**：`zero_action = 0.00%`、`best_constant_action = 0.00%`（所有环境），而 `proportional_modal_feedback` 在 `burgers1d / ks1d / ns2d_phase / ns2d_jets` 上分别达 **`35.18% / 82.31% / 28.53% / 19.25%`** |
| **2. 选模与测试复用 `val_id`、审计状态与动作脱离实际部署** | `generate_datasets.py` 严格划分独立 `val_id`（选模）vs `test_id/test_ood`（64 轨汇报）；`run_experiment.py` 新增多步 `h1/h3/h6` 及 `action_gradient_audit_deployed` | Wave-4/5/6 所有主表严格汇报独立 `test_id/test_ood` 64 轨配对均值；同时公开每组 `h1/h3/h6` heldout 与 deployed 梯度余弦 |
| **3. Route A：1D 四频带模式数不均、需同端点加/不加切向对比、测 `batch=1` 端到端 Pareto** | 修复 1D 4 个对称 dyadic 频带；加入 **`act_jepa_endpoints_only`**（完全同 `train_95 + pert_5` 端点）与 `bno/idm` 消融及 `fno_hist_mpc`；`D5` 测 GPU 预热+同步 `batch=1` p50/p95 | **`ns2d_phase` 5 种子（[42–46]）**：`act_jepa` ID **`39.31±0.80%`**, ZSG **`17.40±0.48%`** vs `endpoints_only` `36.27±3.60%` / `10.75±3.48%`（方差缩小 **4.5–7.6×**，`ZSG +6.65 pp`）；**`D5`**：`act_jepa` `24.9 ms (+41.3%)` 全面支配 `fno_mpc` `119.5 ms (-32.6%)` |
| **4. Route B：对照同历史有记忆基线、仅当前帧、打乱历史、汇报更新前后物理场误差** | 新增同稀疏流对照 **`ph_wm_fixed_gain`、`ph_wm_no_history`**、`unconstrained_rssm`，以及 **`shuffled_history_control`** 与 **`filter_field_audit`**（prior vs post vs shuffled） | **`ns2d_jets` (W6)**：`ph_wm_cayley` ID `+5.21%` / ZSG `+1.39%` / D50 `+6.35%` 显著胜过 `no_history` (`-21.17% / -92.43% / -8.91%`) 与 `shuf_ctrl` (`-9.15%`)；物理场误差 `post` 稳步低于 `prior` 且远低于 `shuf`（`ks1d` D50: `0.261 < 0.286 << 0.550`；`ns2d_jets` clean: `0.443 < 0.453 << 0.909`） |
| **5. 外部基准协议对齐与噪声修复** | `run_controlgym_benchmark.py` 提取官方 `C` 与 `[0,25,...,225]` 坐标并测 `noise=0.05` & `0.50`；`run_pdebench_eval.py` 统一全部模型 32×40×8 协议 | **Wave-6 Route B v3**：`PDEBench sparse8` 从 Wave-4 `1.003` -> Wave-5 `0.823` -> Wave-6 **`0.577`**；`ControlGym n=0.5` 从 Wave-4/5 `8.57% / 6.38%` -> Wave-6 **`9.18%`**（`Drop50 9.61%`，反超 `fno_mpc` `8.86% / 6.88%`） |
| **6. 统一长时物理误差、独立冻结场检验 Cayley vs RK4、同 ckpt 势垒开关、查 `128²` 发散真因** | `D2` 500 步物理场评估；`D3` 严格冻结同一训练权重缩放刚度 `s∈{1..16}, dt∈[0.05,2.0]`；`D4` 同 ckpt 势垒开关；`128²` 修正子步 CFL 并重测 | **`D3`（`s=16, dt=2.0`）**：`rk4_frozen` 在 `ks1d` / `ns2d_jets` 均 **`100%` 爆炸**（`maxH=6.14e6 / 8.86e10`），**`cayley_frozen` `0.0%` 爆炸**；**`D6` `128²`**：参考解 **`0.0%`** 爆炸，`ph_wm_cayley` 取得最高增益（`ns2d_jets` **`+13.79%`**） |

---

## 三、研究背景（第 1–7 项 · 最新状态）

### 1. 研究问题与两条并行路线的当前定位

1. **Route A（`ActPDE-JEPA` — 无解码器频带+动作切向对齐潜空间控制）**：
   - 在必须依赖实时状态反馈、且强迫跨低/中波数的 2D 湍流任务（`ns2d_phase` 5 种子：`39.31±0.80%` ID、`72.91±1.07%` ZS-Energy、`17.40±0.48%` ZS-Goal、`0.0%` 500 步发散、`24.9 ms` `batch=1` p50 时延）中，验证了 **Parseval 分带 SIGReg + 同端点 JVP 切空间对齐 + IDM** 相比 `LeWM`、`PDE-JEPA` 与 `FNO-MPC` 的决定性收益。
   - 但在更高控制自由度与跨全频带激发的 8 执行器 **`ns2d_jets`**（400–1000 轨预算）上，`act_jepa` 仍在 `epoch 5–10` 早停，导致 3 种子方差较大（`4.80 ± 7.36%` ID、`8.92 ± 8.26%` OOD）。
2. **Route B（`pH-PDE-WM` v3 — 特权-稀疏梯度隔离同化 + 保结构 Port-Hamiltonian 世界模型）**：
   - **Wave-6 (`route_b_v3`) 关键机理突破**：通过跨模型权重差异诊断（发现 `0.5 * ro_filt` 导致 `readout_head` 漂移 `48.6%` 并拉低动作梯度余弦 `0.9238 -> 0.8559`），最终确立 **物理核心（`priv_encoder`, `decoder`, `dynamics`, `readout_head`）与稀疏同化器（`belief_filter`, `obs_pred_head`）的严格梯度单向隔离**，配合 Huber 截断新息、全轨迹 `obs_encoder` 监督及 bounded Softplus-SmoothL1 读出头。
   - **Wave-6 全盘验证**：在 `burgers1d`（`53.15±0.18%`）、强混沌 `ks1d`（`87.40%` ID / `83.07%` D50，`+25.0 pp` 胜 `no_history`）、`ns2d_jets` 36 探针稀疏感知（`+5.21%` ID / `+6.35%` D50 / `+8.12%` OOD，超 `no_history` `+26.4 pp` ID 与 `+93.8 pp` ZSG；`128×128` 超分 **`+13.79%` 全场第一**）、`PDEBench` 零样本（稀疏 `0.577` / 开环 `1.101`）与 `ControlGym`（`9.18%–10.35%`）均建立了完整且自洽的证据链。

---

### 2–4. 核心基准实测数据总览（Waves 4–6 独立测试集 `test_id` / `test_ood`）

#### (A) 2D 反馈必选基准 `ns2d_phase` 5 种子与消融（Waves 4–5，`D1` 恒定动作 = `0.00%`）

| method | 环境与种子 | params | id_gain% | zs_energy% | zs_goal% | drop50% | ood_gain% | blowup_500 | D5 p50 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `act_jepa` | `ns2d_phase` (5 seeds `[42–46]`) | 1,124,236 | **39.31 ± 0.80** | **72.91 ± 1.07** | **17.40 ± 0.48** | -10.46 | **38.86 ± 0.66** | **0.000** | **24.9** |
| `act_jepa_endpoints_only` | `ns2d_phase` (5 seeds `[42–46]`) | 1,124,236 | 36.27 ± 3.60 | 67.12 ± 8.21 | 10.75 ± 3.48 | -7.90 | 34.83 ± 3.03 | 0.000 | — |
| `act_jepa_no_bands` | `ns2d_phase` (3 seeds `[42–44]`) | 952,265 | 28.49 ± 7.26 | 50.08 ± 17.21 | -2.26 ± 6.59 | -43.51 | 33.66 ± 2.80 | 0.000 | — |
| `act_jepa_no_idm` | `ns2d_phase` (3 seeds `[42–44]`) | 1,124,236 | 36.76 ± 0.61 | 69.83 ± 1.04 | 14.30 ± 1.56 | -7.92 | 33.78 ± 1.79 | 0.000 | — |
| `ph_wm_cayley` (W4 v1) | `ns2d_phase` (3 seeds `[42–44]`) | 1,207,908 | 11.85 ± 1.85 | 25.19 ± 2.54 | -3.85 ± 2.81 | **6.70** | 9.68 ± 2.05 | **0.000** | 79.1 |
| `fno_mpc` | `ns2d_phase` (3 seeds `[42–44]`) | 4,199,937 | -50.69 ± 10.20 | -236.46 ± 45.58 | -70.59 ± 11.57 | -15.23 | -52.64 ± 13.32 | 1.000 | 119.5 |
| `fno_hist_mpc` (`hist=2`) | `ns2d_phase` (3 seeds `[42–44]`) | 4,200,097 | -53.96 ± 5.53 | -277.17 ± 13.92 | -82.20 ± 21.99 | -15.56 | -52.02 ± 11.31 | 1.000 | — |

*(注：3 种子 Wave-4 `ns2d_phase` 192 轨严格配对差：`act_jepa - endpoints_only` 在 ID `+2.80 pp`、ZS-Energy `+3.82 pp`、ZS-Goal **`+8.11 pp`（胜率 `79.7%`）**、OOD `+4.35 pp`；`128x128` 迁移 `act_jepa +36.46%` vs `ph_wm_cayley +18.33%` vs `fno_mpc -53.22%`。）*

#### (B) Wave-6 Route B v3 1D（`burgers1d` / `ks1d`，8 探针 + 50% 丢包，3 seeds）与外部基准

| benchmark | `ph_wm_cayley` (v3) | `ph_dreamer_rk4` (v3) | `ph_wm_fixed_gain` | `ph_wm_no_history` | `unconstrained_rssm` | `fno_mpc` | `act_jepa` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `burgers1d` ID / D50 / OOD (%) | **53.15 / 50.84 / 54.19** | 53.18 / 50.84 / 54.20 | 53.27 / 48.56 / 54.29 | 52.28 / 46.39 / 53.45 | 48.70 / 46.83 / 49.90 | *(W4: 54.57/38.03)* | *(W4: 51.86/35.20)* |
| `burgers1d` D50 Field L2 (`post/shuf`) | **`0.316 / 0.362`** | `0.315 / 0.362` | `0.376 / 0.408` | `0.589 / 0.593` | `0.360 / 0.391` | — | — |
| `ks1d` ID / D50 / OOD (%) | **87.40 / 83.07 / 77.27** | 87.61 / 83.19 / 77.63 | 86.80 / 79.09 / 75.32 | 84.57 / 58.06 / 70.60 | 80.88 / 77.45 / 66.52 | *(W4: 93.52/54.49)* | *(W4: 92.09/50.76)* |
| `ks1d` D50 Field L2 (`post/shuf`) | **`0.261 / 0.550`** | `0.261 / 0.548` | `0.332 / 0.496` | `0.625 / 0.775` | `0.319 / 0.632` | — | — |
| `ControlGym n=0.05` ID / D50 (%) | **10.35 / 10.21** | 10.40 / 10.20 | 10.59 / 10.34 | **10.66 / 10.78** | 0.58 / 1.26 | 10.32 / 8.89 | 3.05 / 3.11 |
| `ControlGym n=0.50` ID / D50 (%) | **9.18 / 9.61** | 9.17 / 9.63 | 9.86 / 9.75 | **10.42 / 10.38** | 1.91 / 2.00 | 8.86 / 6.88 | 3.57 / 2.18 |
| `PDEBench Burgers` (`sparse8 / openloop`) | **0.577 / 1.101** | **0.574 / 1.102** | 0.689 / 1.097 | 0.753 / 1.102 | **0.470** / 1.719 | *(W4: 0.249 / 1.139)* | — |

#### (C) Wave-6 多尺度 2D `ns2d_jets`（1000 轨、8 喷流、36 探针，`D1` 恒定 = `0.00%`）

- **Route B 同化与结构对照**：`ph_wm_cayley` 取得 **ID `+5.21±1.36%`、ZS-Goal `+1.39%`、D50 `+6.35±0.83%`、OOD `+8.12±1.66%`、128×128 `+13.79%`（#1）**，相对 `ph_wm_no_history`（`-21.17% / -92.43% / -8.91% / -19.00%`）与打乱历史（`-9.15%`）形成压倒性优势，滤波更新后物理场误差在 clean（`0.453 -> 0.443`, shuf `0.909`）与 drop50（`0.585 -> 0.566`, shuf `0.918`）均严格改善。
- **Route A 消融序列**：`act_jepa` (`+4.80±7.36%` ID, `+8.92%` OOD) > `endpoints_only` (`-5.41%`) > `no_bands` (`-9.18%`) > `no_idm` (`-33.37%`) > `fno_mpc` (`-67.07%`, `100%` 500 步爆炸) > `lewm_pde` (`-101.91%`) > `pdejepa_act` (`-138.76%`)。
- **`D3` 冻结向量场刚性证伪（`s=16, dt=1.0/2.0`）**：`rk4_frozen` **`100%` 爆炸**（`maxH` 高达 `3.89e11`），**`cayley_frozen` `0.0%` 爆炸**（`maxH <= 614` on `ns2d_jets`, `<= 1034` on `ks1d`）。

---

### 5–6. 目标会议、剩余算力与时间窗口

- **ICML 2027 截稿**：摘要 `2027-01-14 (AoE)`，全文 `2027-01-22 (AoE)`，8 页正文限制。
- **阶段算力**：Phase 1（PRO 5000 集群）已完成 Wave-1~6 全量训练与评测；Phase 2（`2026-12-18 ~ 2027-01-22`）本地 `2× RTX 4090 + 1× RTX 5080` 用于按审查结论做定向补证与论文成稿。

---

### 7. 请外部审查者重点裁决的核心问题

1. **投稿策略抉择（Route B 单篇主投 vs. Route A 补强后再拆两篇）**：
   - 从当前证据强度看，**Route B（`pH-PDE-WM v3`）** 已在 1D Burgers/KS、2D `ns2d_jets`、`128²` 零样本超分、冻结向量场刚性 `D3`、500 步物理稳定 `D2`、`PDEBench` 与 `ControlGym` 上形成较完整闭环；而 **Route A（`ActPDE-JEPA`）** 在 `ns2d_phase` 5 种子（`39.31±0.80%`）极强，但在 8 维 `ns2d_jets` 上仍存在早期过拟合方差（`best_ep=5–10`）。是否建议 **ICML 2027 主线收敛并优先聚焦一篇（Route B 为主，或基于 Phase 2 定向压低 `ns2d_jets` 过拟合后单推 Route A / 留作后续论文）**？
2. **`unconstrained_rssm` 在 `ns2d_jets` 的 ID 微弱反超（`+6.34%` vs `+5.21%`）**：
   - 在 `1000` 轨 `ns2d_jets` 上，`unconstrained_rssm` ID/OOD 稳定收益略高于 `ph_wm_cayley`，但在物理场误差（`0.557 vs 0.443`）、`zs_goal`（`-20.91% vs +1.39%`）、`grad_cos`（`0.618 vs 0.852` / deployed `0.136 vs 0.593`）、`128²`（`+7.80% vs +13.79%`）、`ControlGym`（`1.91% vs 9.18%`）和 `PDEBench` 开环（`1.719 vs 1.101`）明显全面落后。审稿人会认为这种多维优势已足够支撑 Port-Hamiltonian 结构贡献，还是需要在 `ns2d_jets` 正向稳态控制上也实现反超？
3. **`ControlGym` 高噪 (`n=0.5`) 场景 `ph_wm_cayley (9.18%)` vs `ph_wm_no_history (10.42%)`**：
   - 我们应如何清晰界定：**平滑强耗散 1D 方程（10 传感近瞬时可观测）下无记忆编码已近理论上限，时序状态同化的核心增量主要体现在混沌 `ks1d`（+25 pp D50）、极端稀疏 2D `ns2d_jets`（+26 pp ID / +94 pp ZSG）与 `PDEBench`（0.577 vs 0.753）**，还是值得在 Phase 2 为平滑强噪场进一步优化融合/门控策略？
4. **代码与公平性复核**：基于最新 `main`（含 `Wave-4/5/6` 脚本、`route_b_ph_wm.py` 与 `results/wave6_archive/`），是否还存在任何遗漏的评价漏洞、消融缺口或过度主张风险？
