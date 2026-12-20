# Wave 10｜从论断到原始记录

从[研究报告](../results/wave10_analysis_report.md)进入。下表将方向、估计对象和可能推翻结论的证据放在一起。所有“独立块”均把训练、数据及块内共享初态视为一个整体。沿用旧拟合的补充诊断不增加原检验的样本量。

## 这一轮的独立分配

| 可核对的论断 | 原始入口 | 限定 |
|---|---|---|
| 两个流场的长期反转 | [原协议](WAVE10_RISK_PREREGISTRATION.md)、[八项](../results/wave10_risk/confirmation/decisions.csv)、[逐块](../results/wave10_risk/confirmation/physics_blocks.csv) | 不同条件分别用自己的零轨迹 |
| 真场与规划 | [方法](../results/wave10_risk/confirmation/methods.csv)、[成对](../results/wave10_risk/confirmation/pairs.csv)、[时延](../results/wave10_risk/confirmation/costs.csv) | 每块前 64 个起点，方向与控制努力同时变化 |
| 预报失败 | [单项](../results/wave10_risk/confirmation/forecasts.csv)、[预测差](../results/wave10_risk/confirmation/forecast_pairs.csv)、[脉冲](../results/wave10_risk/confirmation/grid_pulses.csv) | 组内平均与逐起点排序分开 |
| 首跳方向 | [独立计算](WAVE10_RISK_CONFIRMATION_RK.md)、[延长](../results/wave10_risk/confirmation/rk/transfer.csv) | 只从指定来场开始，整周期以后有错号 |
| 复核范围 | [封存与复算](WAVE10_RISK_CONFIRMATION.md)、[模拟审查](WAVE10_FINAL_REVIEW.md) | 另有补充训练，未计分 |

## 确认实验

| 问题与范围 | 可重算的证据 | 判读限制 |
| --- | --- | --- |
| 早期开发策略是否受训练随机数复用影响 | [两种修正](WAVE10_STREAM_REPAIR.md) · [全部收益](../results/wave10_archive/dev_streams/endpoints.csv) · [配对差](../results/wave10_archive/dev_streams/changes.csv) | 三套训练安排在 H20 与 H500 都有符号反转。每个配置只有一次拟合，换批次的效应与随机数复用的效应不可分离 |
| 每次训练与评测的输入能否从种子复原 | [核对范围](WAVE10_INPUT_REPLAY.md) · [111 项指纹](../results/wave10_archive/evidence/input_digests.csv) · [跨平台偏差](../results/wave10_archive/evidence/input_precision.json) | 主比较的 37 组输入在每个环境内核对。共同代码缺陷、结果驱动的研究决策和随机流相关性须另查 |
| 同一起点上固定回放报警能否预测反馈收益 | [交叉研究的 270 次重算](WAVE10_HOST_RESULTS.md) · [逐起点配对计数](../results/wave10_archive/feedback_pair/transitions.csv) · [配对区间](../results/wave10_archive/feedback_pair/differences.csv) | Turb 的 C 有 795 条固定回放报警，在线为 0，负收益或未定义增加 571 条。事后按报警分层只作计数。每任务仍是原来的 1,280 个起点 |
| CPU 闭环是否复现原判断 | [平台复核](WAVE10_HOST_RESULTS.md) · [全部块](../results/wave10_archive/host_feedback/blocks.csv) · [符号与缺失](../results/wave10_archive/host_feedback/paired.csv) | 15 组总票数不变，480 个分块判断中有 10 个改变。Turb 有 993 个起点的 C 收益符号改变，原来 1 个与新增 2 个未定义参考不重合 |
| 默认阵列能否长期节省代价 | [锁定方案](WAVE10_INTERNAL_PREREGISTRATION.md) · [十二项主比较](../results/wave10_archive/internal/primary.csv) · [逐训练标签](../results/wave10_archive/internal/by_seed.csv) · [逐数据集](../results/wave10_archive/internal/by_dataset.csv) | H500 为主。每任务每个随机策略有 1,280 个不同起点。八次训练共享这些起点。FIR 只拟合五次 |
| 模型训练是否遵守各自的数据预算 | [训练处置](WAVE10_METHOD_DESIGN.md) · [有效监督行数](../results/wave10_archive/evidence/teacher_counts.csv) · [759 个模型](../results/wave10_archive/evidence/primary_fits.csv) | 8 个分片共用训练起点池，屏蔽仅在训练失效后生效。与只用短轨迹的控制器不能作等数据量比较 |
| C 额外强调控制方向是否有益 | [独立配对](../results/wave10_archive/replication/comparison_blocks.csv) · [完整块判决](../results/wave10_archive/replication/batch_events.csv) · [53 项检验](../results/wave10_archive/replication/sign_tests.csv) | 只有 C 与 S 隔离训练损失。胜率门槛针对每块 256 个起点的合格事件。C 对 D 三项都不通过 |
| 把各组方向检验一起校正会改变结论吗 | [逐项门槛](../results/wave10_archive/all_families/sensitivity.csv) · [块判定变化](../results/wave10_archive/all_families/vote_changes.csv) · [独立复算](../paper/wave10/review/MULTIPLICITY.md) | 总共 191 项，分别校正通过 83 项，统一校正通过 79 项。此敏感性分析不能覆盖后续选题，更不能把共享块视作独立抽样 |
| 重新拟合后的 Jets 联合失败率是否低于 1% | [追加研究与全部期限](WAVE10_JETS_PRECISION_RESULTS.md) · [锁定方案](WAVE10_JETS_PRECISION.md) · [整数复核](../paper/wave10/review/refits.py) | 五策略在 81,920 个共同起点为 0 次失败。假设 320 块独立，单侧 95% 上界 0.9318%。仅限标称时钟、多跳变负载和指定策略。C 仍有三个起点亏损 |
| 匿名代码从头训练能否得到同一结果 | [重建范围](WAVE10_REFIT_REHEARSAL.md) · [30 个对照](../results/wave10_archive/rehearsal/comparison.csv) | 预选 Jets 第 0 块的联合失败保持 0/256，S 与 D 在 H500 互换排序。额外软件检查不进入 320 块推断 |
| 同一设备环境内改变并行策略数量和次序 | [分组方案](WAVE10_PANEL_WIDTH.md) · [逐项比较](../results/wave10_archive/panel_width/trace.csv) · [失败核对](../results/wave10_archive/panel_width/risk.csv) | Jets 的 320 块使用原权重和起点，五组信号共 25,600 个张量对的指纹完全一致。没有检查每个未记录的网格值，不增加独立块数 |
| C 相对直接反馈 D 的改善有多大 | [所有配对](../results/wave10_archive/jets_precision/paired.csv) · [逐块记录](../results/wave10_archive/jets_precision/paired_blocks.csv) | 新 Jets 组 C 在 H500 平均多节省 0.251 个百分点。两策略各自最差十分之一之差区间跨零。按起点计算 C 减 D 的最差十分之一为 −7.518 个百分点。未增设检验 |
| 假设 320 块均无失败，容许一对区块相关会怎样 | [最小有效上界与反例](WAVE10_RISK_SENSITIVITY.md) · [设计核算](../results/wave10_archive/evidence/risk_design.json) | 仍按原始 320 块等权。允许风险不同时，单侧 95% 上界由 0.932% 上升到 1.029%。没有使用控制观测，也不推断实际的块间依赖 |
| 最初 32 块 Jets 的零失败能否证明 1% 风险目标 | [整块风险界](WAVE10_BLOCK_RISK.md) · [15 个策略任务组合](../results/wave10_archive/evidence/block_risk.csv) | 重新拟合后按整块平均风险计算，允许块内同时失败。零次失败的单项 95% 上界仍为 8.94% |
| Turb 的均值缺失来自何处 | [首次异常与计数](WAVE10_INTERNAL_RESULTS.md) · [逐臂](../results/wave10_archive/replication/per_arm.csv) · [扩展监测](../results/wave10_archive/integration/exposure.csv) | 一个分子和另一组的一个共用分母分别失效。原始 H500 均值保持缺失。半步积分单独报告 |
| 长期损失是否与局部节省并存 | [局部和累计损失门槛](WAVE10_MAJORITY.md) · [撤控分块](../results/wave10_archive/replication/withdrawal_blocks.csv) · [重采样](../results/wave10_archive/replication/withdrawal_effects.csv) · [独立复核代码](../paper/wave10/review/paths.py) | 统计的是同态零动作与本期动作的差。加总为正允许个别动作有害。撤控比较改变了后续状态 |
| 控制目标与状态重建是否同向 | [KS 方案](WAVE10_KS_BLOCKS_PREREGISTRATION.md) · [分块效应](../results/wave10_archive/ks_blocks/paired_blocks.csv) · [检验](../results/wave10_archive/ks_blocks/sign_tests.csv) · [解析控制](WAVE10_KS_ANALYTIC.md) | pH 和 C 的特定补空间修改在原家族通过、在更宽的敏感性家族未通过。共同首帧与各自历史分别报告 |
| 训练批次的种子重叠会改变结论吗 | [锁定修正及结果](WAVE10_CG_EPOCHS.md) · [逐块差值](../results/wave10_archive/cg_epochs/by_block.csv) · [通过名单](../results/wave10_archive/cg_epochs/decisions.csv) | 54 项判定不变，10 个逐块判定改变。KS 个别拟合长期代价变化很大。重排也会引起普通训练波动，不能把全部差值归给依赖性 |
| 真场反转是否对网格稳定 | [事后选例预案](WAVE10_FIELD_CASE_PROTOCOL.md) · [十项复核](WAVE10_FIELD_CASE_RESULTS.md) | 同一例在 128 网格、80 子步亏损约 3.17%，192 和 256 网格的四种设置全部获益。最细设置亏损来自另一位置，不能声称原反例收敛 |
| 外部任务逐步节省后还会输吗 | [外部检查](WAVE10_CG_VETO_RESULTS.md) · [重合核验](WAVE10_CG_VETO_INPUT_AUDIT.md) · [相同起点](../results/wave10_archive/cg_veto/matching.csv) | 原生 KS 的 FIR 从 −6.26% 改善至 −0.41%。项目与原生两种规则在 4,109/8,192 个相同起点都反转，交集区间含一半，14/32 块有共同多数。另两任务为零。复用拟合，有两处历史单精度重合，限 H100，无新增方向检验 |
| 换外部系统能否保持优势 | [第一轮](WAVE10_EXTERNAL_CONFIRM_PREREGISTRATION.md) · [独立方案](WAVE10_CG_BLOCKS_PREREGISTRATION.md) · [54 项检验](../results/wave10_archive/cg_blocks/sign_tests.csv) · [分块配对](../results/wave10_archive/cg_blocks/paired_blocks.csv) | 各任务使用原生代价和新训练。相同任务中的强线性基线与零控制可能给出不同结论 |
| 同一组固定命令反号后能否仍有利 | [锁定方案](WAVE10_SIGNED_REPLAY_PREREGISTRATION.md) · [四项检验](../results/wave10_archive/signed_replay/sign_tests.csv) · [联合事件](../results/wave10_archive/signed_replay/events.csv) | 固定动作序列按原顺序重放。命令取反后不再反馈。两点及中点只约束这一条线段 |

## 解释机制及反证

| 干预或检查 | 证据入口 | 能排除或不能排除的解释 |
| --- | --- | --- |
| 外力开关能否同时决定四种方程的代价高低 | [事后的逐起点分析](WAVE10_DRIVE_SWITCHES.md) · [256 种符号组合](../results/wave10_archive/crossing/patterns.csv) | Turb、C 的 1,413 个严格反转中，1,166 个在全部四对方程下同向切换。中间强度的精确推导只适用于无平流的单期方程 |
| 首次超支与固定期有何不同 | [单期干预](WAVE10_CROSSING_RESULTS.md) · [完整八种动力学](../results/wave10_archive/crossing/interventions.csv) · [独立求解](../paper/wave10/review/CROSSING.md) | Turb、C 在细步长下有 1,413 个严格反转。仅在首次超支期去驱动使其中 1,375 个超支消失。固定第 50 期有 70 个消失、15 个新增，不能外推至改变整段驱动的效果 |
| 逐期零动作否决仍可输掉全程 | [三种离散化的共同起点](WAVE10_VETO_RESULTS.md) · [预定设计](WAVE10_VETO_PROTOCOL.md) · [做功分解](../results/wave10_archive/veto/work.csv) | Turb 的 C 有 1,089/2,048 个共同反转，Jets 为零。全场与否决均需特权，收支项的符号不能隔离干预效应 |
| 稀疏历史能否重建执行动作 | [原平台审计](WAVE10_ACTUATION_AUDIT.md) · [逐策略结果](../results/wave10_archive/actuation/commands.csv) · [跨平台记录](../results/wave10_archive/actuation/platform.csv) | 759 个动作数组在原硬件逐一复现，保留 115 个含 NaN 的向量。固定执行原动作不能直接评估异平台闭环 |
| 扣除上一动作时的自反馈会改变数值有效性 | [锁定方案](WAVE10_RETURN_PREREGISTRATION.md) · [独立结果](WAVE10_RETURN_RESULTS.md) · [配对差](../results/wave10_archive/return/effects.csv) | 定位的是回馈增益和主方向。单位根值不保证闭环安全。W 在两任务都有正收益，未能胜过全部负载估计参照 |
| 短期逐次检查能否排除长期损失 | [两期恒等式](WAVE10_WINDOW_DIAGNOSTIC.md) · [配对记录](../results/wave10_archive/margin/window_joint.csv) · [预定动作约束](WAVE10_MARGIN_PROTOCOL.md) | Turb 中有 270/512 个起点在三种计算下均见反转。原选择器只约束累计值，事后要求每项都不差时交集为零 |
| 重建 Wave-9 | [统计整改](../results/wave9_corrected_analysis_report.md) · [历史协议](../results/wave9_protocol_audit.md) · [E4 轨迹](../results/wave10_archive/evidence/legacy.csv) · [E9](../results/wave10_archive/evidence/e9.csv) | 重训练不等于找回原权重。分别训练的滤波器不能隔离状态同化 |
| 自由演化的距离增长能否预示长期亏损 | [逐期核算](WAVE10_SEPARATION_RESULTS.md) · [发生次序](../results/wave10_archive/separation/order_blocks.csv) · [配对区间](../results/wave10_archive/separation/paired.csv) | 24,576 条记录都有超出积分余项的增长，Jets 在这批特权干预中期末无亏损。首次增长的先后不能确定因果，也不能给出在线保证 |
| 首次失效、积分与动作回放 | [诊断](WAVE10_FAILURE_DIAGNOSIS.md) · [逐轨增长](../results/wave10_archive/failure/growth_paths.csv) · [步长干预](../results/wave10_archive/failure/step_intervals.csv) · [功率预算](WAVE10_FLUX.md) | 固定前缀、开环重放和重新规划改变的因素不同。有限阈值报警可能早于首个非有限值 |
| 冻结预测器和规划器干预 | [冻结组](../results/wave10_archive/evidence/frozen.csv) · [同态候选](../results/wave10_archive/decision/per_seed.csv) · [动作预算](../results/wave10_archive/planners/budget_paths.csv) · [交互效应](../results/wave10_archive/planners/interactions.csv) | 统一了候选和时点。全池存在无效值时，子集遗憾不能代替全池最优差距 |
| 缺失轨迹 | [推导](WAVE10_COMPLETION.md) · [全臂界](../results/wave10_archive/evidence/completion.csv) · [配对界](../results/wave10_archive/evidence/completion_pairs.csv) | 事后固定其余路径。保留 H200 后，C 对 D 在两组都无法仅靠补齐异常实现正优势。该界不覆盖全体重算 |
| 读出、传感器几何与强迫 | [平移干预](WAVE10_PHASE_RESULTS.md) · [负载假设](WAVE10_LOAD_FILTER.md) · [持续性](WAVE10_PERSISTENCE_RESULTS.md) · [四种负载](../results/wave10_archive/persistence/intervention_blocks.csv) | 改变相位时序会改变收益符号。平移阵列后重新辨识的结果不能替换默认布局 |
| 数值解的一致性 | [另一种求解器](WAVE10_RESOLUTION_RESULTS.md) · [事件迁移](../results/wave10_archive/resolution/changes_blocks.csv) · [起点交集](../results/wave10_archive/resolution/agreement_blocks.csv) | 先固定命令再改带宽及时间步。聚合率相近不能保证具体起点的事件一致 |

## 理论边界

| 命题 | 推导与独立检查 | 必要限定 |
| --- | --- | --- |
| 逐项筛选能预测真实执行的结果吗 | [改成在线决策](WAVE10_CHARGE_RESULTS.md) · [每个起点的两种规则](../results/wave10_archive/charge/matching.csv) · [独立复算](../paper/wave10/review/charges.py) | Turb 的 C 在新 512 起点上累计两期、四期各有 268、258 个三种离散化共同反转，事后逐项检查为 0。实际按逐项条件决策两种长度各有 253 个共同反转，其中 196 个相同。Jets 为 0。两者都使用未来驱动 |
| 当期和停控的下一期都最优 | [两期上界和构造](WAVE10_TWO_STEP.md) · [有理数校验](../paper/wave10/review/two_step.py) · [五档执行结果](../results/wave10_archive/theory/two_step.json) | 同一动作只执行一次再停控。三维线性系统可以全线最优，带额外数值门槛的平面例子只在指定动作段上最优。代价比的有限区间依赖具体期限、价格和收缩上界 |
| 潜空间传播能量 | [锚点和中点](WAVE10_THEORY.md) · [两模阈值](WAVE10_THRESHOLD.md) | 传播与同化分开。有限期估计不能替代物理闭环稳定性 |
| 每期均不劣的所有策略 | [脉冲条件](WAVE10_STAGE_BOUND.md) · [次序诊断](WAVE10_STAGE_ORDER.md) | 线性仿射系统、可达集合与选定的二次代价。须区分对所有动作和只对唯一最优动作的保证 |
| 固定无外力、逐期真最优 | [谱条件](WAVE10_GREEDY.md) · [固定系统的逐期结论](WAVE10_HORIZONS.md) · [单文件核算](../paper/wave10/review/check_shear.py) | 正自伴收缩、单输入、无约束。两个和三个衰减率的反例分别说明暂时退化与每个有限期都可能退化 |
| 在同一外力下允许任意平移 | [精确最坏界](WAVE10_DRIVEN_BOUND.md) · [整数复核](../paper/wave10/review/driven.py) · [实现轨迹](../results/wave10_archive/theory/driven.csv) | 针对两条轨迹的自由演化距离有界。最坏构造用一次四分之一转向，使用当期外力。弱阈值最坏控制不必单步最优 |
| 每步真最优后，逐期检查与累计检查有何区别 | [联合条件与精确门槛](WAVE10_JOINT_BOUND.md) · [逐长度区间](../results/wave10_archive/theory/joint_bound.csv) · [整数复核](../paper/wave10/review/joint.py) | H500、给定价格与收缩界下，保证代价至多两倍分别需要 444 和 445 期。构造允许输运与驱动随时间变化。非扩张类逐项检查的过渡尺度最优常数未定 |
| 检查长度约为期限平方根时，累计检查最多允许多少损失 | [过渡尺度定理](WAVE10_CRITICAL_WINDOW.md) · [48 组整数界](../results/wave10_archive/theory/critical.csv) · [逐步计算](../results/wave10_archive/theory/critical_direct.csv) | 平面非线性零动作映射达到渐近系数。构造允许单期变差。长度 32 的短例违反 183 个累计检查，不能用作达到下界的例子 |
| 同时检查完整窗口的末期能否收紧渐近系数 | [末期比较证明](WAVE10_CRITICAL_WINDOW.md#separate-charges-give-strictly-better-asymptotic-protection) · [有理数下界](../paper/wave10/review/critical.py) | 在非扩张假设和正的当期裕量下严格收紧。零价格、完整裕量、归一化长度 1 时上界小于 9/16。一般的末期检查能否达到这个界尚未确定 |
| 若窗口内每个时点都不增费，最坏渐近系数是多少 | [极限变分问题](WAVE10_SEPARATE_LIMIT.md) · [六组双侧界](../paper/wave10/review/critical.py) · [构造测试](../tests/test_wave10_critical.py) | 维数可变，零输入映射非扩张。在完整裕量、零价格、归一化长度 1 下，系数严格介于 0.53735 与 0.56188 之间。作为有限期限上界或实际湍流风险均无依据 |
| 过渡尺度的最坏损失是否必须依赖非线性 | [仿射系统的严格分离](WAVE10_AFFINE_LIMIT.md) · [有理数证书](../paper/wave10/review/critical.py) · [直接回放](../tests/test_wave10_affine_limit.py) | 在每个固定的正有限尺度上，无论逐期还是累计核验，仿射系统的最坏首项系数都严格小于一般非扩张类的相应系数。[进一步的比较](WAVE10_CRITICAL_ORDER.md)表明一般非扩张系统逐期检查的系数也低于仿射系统累计检查的系数。证书中的 3.10 和 3.12 是局部目标的界 |
| 给定收缩率、恒定驱动，一步真最优的长期损失能多大 | [一致锐界](WAVE10_FIXED_DRIVE.md) · [五组整数证书](../results/wave10_archive/theory/fixed_drive.json) · [独立积分](../scripts/check_wave10_contraction.py) | 同一强迫剪切流可趋近上界。特定初态下逐项通过 267 期，累计通过 483 期，反复控制第 710 期首次转亏。这个锐界不能直接用于实验流场 |
| 黏性涡量方程的一期零动作演化是否全局非扩张 | [解析反例](WAVE10_EXPANSION.md) · [有理数余项](../paper/wave10/review/expansion.py) · [独立数值结果](../results/wave10_archive/theory/expansion.csv) | 对任意固定相位均有光滑初态反例。它不决定已访问状态之间的距离变化，也不等于数值稳定或反馈收益的判断 |
| 通过多个长度的局部核算后最多亏多少 | [精确窗口上界](WAVE10_WINDOW_BOUND.md) · [整数消元](../paper/wave10/review/windows.py) · [643 组界](../results/wave10_archive/theory/window_bound.csv) | 在共同外力下自由演化满足给定的 Lipschitz 条件。每个较短长度累计非负即可。反射紧例的动作费趋零。全裕量另有达到量级的下界 |
| 逐次只试一个动作，之后都置零 | [任意次线性比较长度的反例](WAVE10_ROLLOUT.md) · [独立整数复核](../paper/wave10/review/rollout.py) · [逐长度节省与差额](../results/wave10_archive/theory/rollout_windows.csv) | 允许系统随总期限变化。强制单步裕量后贪心在每次短比较中仍最优。比较到终点则恢复策略改进保证。与同时优化多期动作有别 |
| 固定预测长度何时不够 | [受迫剪切流与预测期极限](WAVE10_PREVIEW.md) · [整数与区间核算](../paper/wave10/review/preview.py) · [全部 500 种长度](../results/wave10_archive/theory/preview.csv) | 受力恒定，系统参数随计分期限变化。长预测给定真状态。有限算例的单位动作限制不活跃。没有证明湍流中的通用预测长度 |
| 局部余量和非线性会怎样改变界 | [一般推导](WAVE10_LOCAL_MARGIN.md) · [精确分数](../paper/wave10/review/margins.py) · [实验方案](WAVE10_MARGIN_PROTOCOL.md) | 要求实际后继满足条件。限制范数、限制任意两条轨迹的距离和线性是不同要求。受驱基准仅检验局部规则 |
| 逐期获利且过半起点获利时，平均收益能否为负 | [随机相位构造](WAVE10_PHASE_FLIPS.md) · [完整枚举](../results/wave10_archive/theory/flips.json) · [独立读取](../paper/wave10/review/flips.py) | 等概率的 32,768 条有限外力路径，严格局部改进。其尾界针对指定分布下的重新抽样 |
| 首次观测更准确是否必然有利 | [提前一期的精确上界](WAVE10_EARLIER.md) · [逐期成本](../results/wave10_archive/theory/earlier.csv) · [整数区间核验](../paper/wave10/review/earlier.py) | 正确条件分布与精确当期最优，无外力。分母是晚一期收到观测的期望成本。两个测点同样精确可以产生相反价值 |
| 引入输运后上限怎样变化 | [固定期限紧界与剪切构造](WAVE10_TRANSPORT_BOUND.md) · [有理数证明核对](../paper/wave10/review/transport.py) · [代价曲线](../results/wave10_archive/theory/transport.csv) | 无外力非扩张线性转移，允许动作限幅。逐期最优比值上确界 (H+1)²/(4H)。专用传感器和高频输入，不能解释湍流中的发生率 |
| 局部优化的最坏亏损有多大 | [统一常数](WAVE10_RATIO.md) · [精确边界](../results/wave10_archive/theory/ratio.json) · [有限轨迹](../results/wave10_archive/theory/ratio.csv) | 自伴非扩张、无外力、逐期无约束真最优。与零控制比较。上确界跨系统和期限，不能约束一般受迫系统 |
| 受迫、有界输入 | [多步判据](WAVE10_FORCED.md) · [旋转实验方案](WAVE10_SHEAR_PROTOCOL.md) · [三求解器与去平流结果](WAVE10_SHEAR_RESULTS.md) | 单模剪切流的阈值、噪声界和连续增益比较均有指定信息集。非线性横向背景会破坏该不变子空间 |

## 复核顺序

先检查[原始记录清单](../results/wave10_manifest.json)，再用[最小读者程序](../paper/wave10/review/README.md)从 H500 端点重算主表，最后按[全量复现说明](WAVE10_REPRODUCTION.md)复核依赖、统计汇总和额外干预。脚本退出成功不意味着每条轨迹数值有效。所有数值失败均保留在对应分母与结果中。
