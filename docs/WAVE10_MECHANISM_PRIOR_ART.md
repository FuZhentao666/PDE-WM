# Wave 10 机制复查 · 两种零动作参照为何给出相反判断

2026-12-18　[开发集及逐轨迹统计](../results/wave10_archive/work/README.md) · [执行器理论](WAVE10_ACTUATOR_THEORY.md) · [前次新颖性审计](WAVE10_NOVELTY_AUDIT.md) · [本页 20 条 BibTeX](wave10_mechanism.bib)

**建议把贡献放在可重复的比较实验上。** 二维湍流中沿外力反方向约束策略已有直接先例。以控制目标选传感器、只估计控制所需方向、从部分流场恢复外力都有成熟前例。本次核读的论文中，未找到同时报告下述两项并统计逐轨迹反转的流体实验。这是有限检索结果，不能据此声称首创。

## 1　什么证据才与 Turb 的反转相同

固定一条初场、外力和随机数路径。令 $x_k$ 为策略实际访问的场，$v_k=F_k(x_k,0)$，$w_k=F_k(x_k,a_k)$。另从同一初场全程施加零动作，得到 $x^0_k$。按[仓库计分](../pde_wm/wave10/bank.py)，二维的 $q(x)=\tfrac12\operatorname{mean}(x^2)$ 是涡量平方代价，$r(a)=0.01\operatorname{mean}(a^2)$。以下量都按每个控制周期计分。

$$
\delta_k=q(v_k)-q(w_k)-r(a_k),\quad
\Delta=\frac1K\sum_{k=0}^{K-1}\delta_k,\quad
G=\frac{J^0-J^\pi}{K},\quad
G-\Delta=\frac1K\sum_{k=0}^{K-1}[q(x^0_{k+1})-q(v_k)].
$$

精确前例须在**同一代价、同一受控策略、同一时域**下，同时比较受控状态上分支的一步和共同初值下独立演化的全程，检验 $\Delta>0$ 且 $G<0$。动作成本在两个量中各计一次，在差项中相消。$\delta_k$ 衡量两次真实积分后的代价差，不能称为瞬时机械负功。

[多次跳变开发集](../results/wave10_archive/work/README.md)中，Contrast 的增益为 0.25，$K=500$。384 个训练种子与场景组合的 $\Delta$ 均为正，344 个组合的 $G$ 为负。128 个不同场景中有 104 个在三个训练种子下都反转。组合均值为 $\Delta=+0.01814$、$G=-1.7475$。这里的正号属于轨迹平均，逐时刻可以为负。H50 到 H100 的累计增益变号是另一项观察。相同控制律在 KS 和 Jets 的 Contrast 面板中均为 0/384 反转。以上数据只支持开发集结论。

### 最接近的流体实验

| 论文与定位 | 已有证据 | 与本次比较的差别 |
|---|---|---|
| **Kong 与 Fresca**，[Audited Gradients, Anchored Policies，§4.3](https://arxiv.org/pdf/2611.13203v2#page=17)、[附录 H、I](https://arxiv.org/pdf/2611.13203v2#page=43)，2026-12-17 更新的 v2 预印本 | 在二维周期湍流中对比能抵消固定驱动力的四模态与不能抵消它的 32 个局部执行器。后者的速度反向反馈、平均梯度恒动作与异初场开环重放均使涡量平方增加 | **最高风险。** 论文区分了外力减弱与依赖状态的反馈。局部审计比较零动作附近固定动作序列的梯度，部署评价取同初值轨迹末段，未见受控轨迹上的 $\Delta$ |
| Frohnapfel、Hasegawa 与 Kasagi，[近壁单分量反馈，式 1 与表 1](https://publikationen.bibliothek.kit.edu/1000029093/2321073)，[Springer，2010](https://doi.org/10.1007/978-3-642-14139-3_15) | 通道流中体力反向阻尼流向速度脉动，摩阻反增。改变阻尼分量可使摩阻下降 | 对某速度分量抽取能量和最终摩阻分属不同量。反向反馈本身不保证全局受益 |
| Kumar 与 Nair，[选择性调节能量和涡量平方，式 9、图 2](https://arxiv.org/html/2212.12479v2)，[Physics of Fluids 35，125107，2023](https://doi.org/10.1063/5.0180551) | 强迫二维 Kolmogorov 流中，分别调节两个无黏不变量可使一个量下降、另一个上升，外加控制可导向定常态 | 以全场构造附加源项。跨物理量的变化与同一代价在两种历史下的反转有别 |
| Wang 与 Chu，[JFM 1011，A1，2025，图 4](https://doi.org/10.1017/jfm.2025.304) | 自动微分优化可压缩通道流。短窗口终端摩阻目标先减阻，后期效果回落并出现波动 | 说明预测窗口和终端目标会影响时间演化。曲线回落既不等于全程输给零控制，也未逐步重置零动作参照 |
| Cavallazzi 等，[Reward hacking in physical reinforcement learning，表 1](https://arxiv.org/html/2606.06227v3)，2026 预印本，[训练损失](https://github.com/gmcavallazzi/CaNS_GRU-MARL/blob/main/drl/models_gru.py#L38-L40) | 通道吹吸中，某些控制器的减阻率为正，计入壁面功后总耗散上升。论文把真实功率与动作幅度代理分开 | 这是漏计物理成本造成的指标分歧。Wave 10 的动作罚是统一的评价约定，不能解释为实际泵功或净节能率 |

**最接近的前例还有多近？** v2 的表 9 以 64 个新初场测试 32 个横向高斯执行器。它们在涡量方程中的流向平均为零，不能直接抵消只随横向坐标变化的驱动。各控制器运行 100 个控制周期，取末 50 步评分。反向反馈的减幅为 −143.95%，平均方向恒动作为 −71.17%，求解器梯度拟合律闭环为 +6.10%，把该律在另一初场产生的整串动作拿来重放为 −45.34%。代理梯度拟合律与锚定神经策略分别为 +6.64% 和 +6.73%，差异区间包含零。反向律对抗的是局部横向速度，评分量是涡量平方。八周期梯度审计也没有给出该反向律在实际访问状态上相对零动作的真实一步代价差。

**代码复查限于四模态分支。** [Kong 与 Fresca 的作者归档](https://anonymous.4open.science/r/joint_mbrl-D1EC/)中，[策略](https://anonymous.4open.science/api/repo/joint_mbrl-D1EC/file/joint_mbrl/experiments/core/train_kolmogorov_repaired_pathwise.py)的 `ConeResidualActor` 将第一分量固定为负值，[梯度审计](https://anonymous.4open.science/api/repo/joint_mbrl-D1EC/file/joint_mbrl/experiments/core/paired_kolmogorov_action_gradient_dns.py)在指定时域重复同一动作并比较中心差分。[确认脚本](https://anonymous.4open.science/api/repo/joint_mbrl-D1EC/file/joint_mbrl/evaluation/evaluate_kolmogorov_cone_confirmation.py)分别演化 100 步，取最后 10 步涡量平方均值，以相同种子的自由轨迹作分母。此支的主结果来自恒动作，神经残差属于诊断。未在所查公开目录中定位到 v2 的 32 执行器评测脚本，故该支数据仅按原文引用。两支均采用固定外力。Wave 10 则须从点观测历史中预测相位跳变下的负荷，且只能抵消部分名义强迫场。


## 2　从性能差引理到可测的延续代价

Ross 与 Bagnell 的[有限时域性能差引理 4.3 及证明](https://arxiv.org/pdf/1406.5979#page=10)（2014 预印本）已经给出“前 $t$ 步用策略，其后用参照策略”的望远镜求和。Cayci 与 Eryilmaz 在 [TMLR 2025](https://openreview.net/forum?id=6G01e0vgIf) 的[引理 E.4](https://arxiv.org/pdf/2405.18221#page=32)给出以历史为条件的 POMDP 版本，题为 pathwise 的等式仍对折扣和取期望。这里的有限样本核验只需冻结外部输入并对同一模拟器重放，不能主张新的性能差定理。

记 $J^{(b)}$ 为执行策略前 $b$ 个动作、余下至第 500 步全为零的**累计**代价。令 $V^0_{k+1}(z)$ 为固定未来外力、从场 $z$ 继续执行零动作至终点的代价，已计入 $\delta_k$ 的那一步不再计入。两个相邻切点对应的轨迹在分支前完全相同，故对任意整数 $a<b$ 有

$$
\begin{aligned}
J^{(a)}-J^{(b)}
 &= \sum_{k=a}^{b-1}\left[J^{(k)}-J^{(k+1)}\right]\\
 &= \sum_{k=a}^{b-1}\delta_k+
 \sum_{k=a}^{b-1}\left[V^0_{k+1}(v_k)-V^0_{k+1}(w_k)\right].
\end{aligned}
$$

[切换脚本](../pde_wm/wave10/switching.py)的切点为 0、10、50、100、250、500。用每对相邻切点的**全程**代价差减去同区间的 `immediate` 累计值，就能恢复该段延续项之和，五段合计应为 $500(G-\Delta)$。核验时保留未除时域的数值、配对标识、零尾、原策略前缀一致性与浮点残差。未来外力只用于事后评估。这里给出计算口径，未声称已经得到分段结果。

- 区间延续项依赖先后顺序与零动作尾段。它描述延长策略执行至下一切点的后果，不能解释为在完整策略中删掉一个动作的独立效果。
- 第 1 节的逐时刻历史场差与此处的延续差只有**全程求和后**才保证相等。运行至 H50 就结束与运行 50 步后撤控到 H500 也给出不同的量。
- $\Delta$ 缺少参照策略的未来价值。其正号不满足策略改进所需的优势条件，反转与性能差引理相容。

## 3　哪些已有方法直接覆盖了观察器与布局

| 先例 | 已经覆盖的内容及本项目的边界 |
|---|---|
| Attia、Alexanderian 与 Saibaba，[Inverse Problems 34，095009，2018](https://doi.org/10.1088/1361-6420/aad210)，[A-GOODE](https://arxiv.org/pdf/1802.06517#page=6) | 对目标泛函的后验协方差取迹，在输运反演中选观测。把全状态换成一个线性目标已有直接原型 |
| Madhavan 等，[SIAM/ASA JUQ 14，711–741，2026](https://doi.org/10.1137/25M1733537)，[式 4.3、算法 5.1](https://arxiv.org/pdf/2502.15062#page=13) | 对含未知参数的 PDE 控制问题构造控制目标并贪心选点，含热方程实例。不能称首次按 PDE 控制需求选传感器 |
| Tzoumas 等，[IEEE TAC 66，1468–1483，2021](https://doi.org/10.1109/TAC.2020.2997661)，[式 14](https://arxiv.org/pdf/1802.08376#page=4) | LQG 协同设计用依赖反馈增益的矩阵加权估计协方差。反馈核空间中的误差可以不计入当期附加代价 |
| Freire、Cavalieri 与 Silvestre，[ICAS 2018，论文 0438，式 13–14、§5.3](https://www.icas.org/icas_archive/ICAS2018/data/papers/ICAS2018_0438_paper.pdf) | 对流不稳定性控制中用反馈增益加权估计误差，讨论传感器与执行器位置。流动控制中已有控制相关方向的直接例证 |
| Goldgraber Casspi 等，[LQGNet，ICASSP 2023](https://doi.org/10.1109/ICASSP49357.2023.10095181)，[图 2](https://arxiv.org/pdf/2210.12803#page=4) | 模型失配下可以用更高状态误差换取更低控制代价。[损失函数](https://github.com/KalmanNet/LGQNet_ICASSP23/blob/master/Pipeline_EKF.py#L177-L178)混合 MSE 与 LQR，[示例](https://github.com/KalmanNet/LGQNet_ICASSP23/blob/master/main_toy.py#L218)只用后者 |

本项目的 [`task_grid`](../pde_wm/wave10/design.py) 取 $H=LL^\top$，以 $z=L^\top p(x)$ 为目标。对已选集合 $S$，在训练快照估计的线性最小均方误差模型下，节点 $i$ 的迹降幅为 $\|\operatorname{Cov}_S(x_i,z)\|^2/(\operatorname{Var}_S(x_i)+\sigma^2)$。[`subspace`](../pde_wm/wave10/filters.py) 用伪逆纠正指定方向。[Contrast](../pde_wm/wave10/observer.py) 优化执行器加权误差及重建项。三者分别涉及静态设计、滤波更新、观察器训练，均无非线性长程最优保证。尤其应保留 Direct，开发集上 Contrast 相对 Direct 的三项长期增益差区间都包含零。

## 4　未知外力、可抵消分量与不可预见跳变

| 先例 | 对本项目的约束 |
|---|---|
| Gillijns 与 De Moor，[Automatica 43，111–116，2007](https://doi.org/10.1016/j.automatica.2006.08.002)，[§3](https://ftp.esat.kuleuven.be/pub/SISTA/gillijns/reports/TR-05-228.pdf) | 线性系统没有未知输入到观测的直通项时，利用当前新息最小二乘估计上一转移的未知输入。即使上一输入能精确恢复，当前的独立跳变量仍未到达测量端 |
| Martinez，[Proc. R. Soc. Edinburgh A 155，2171–2194，2025](https://doi.org/10.1017/prm.2024.31)，[定理 4.1](https://arxiv.org/pdf/2208.00541#page=6) | 二维周期 NS 的时变驱动恢复已有理论，需驱动受限于观测的低模态等条件。足够多的低频速度模态与有限带噪涡量点观测不能互换 |
| Farhat 等，[Phys. Rev. Fluids 9，054602，2024](https://doi.org/10.1103/PhysRevFluids.9.054602)，[图 2](https://arxiv.org/pdf/2302.04701#page=10) | 对二维 NS 定常体力反演，数值比较观测包含与遗漏驱动模态的情况。不能由此推出任意点布局下当前跳变可恢复或永远不可恢复 |
| Sasaki 等，[Theor. Comput. Fluid Dyn. 32，593–616，2018](https://doi.org/10.1007/s00162-018-0469-x) | 边界层控制中已有上游感知、下游消波的传递函数逆设计及与 LQG 的比较。波传播提供提前量，当前独立外力跳变缺乏同样的预告 |

**区分三个数字。** 记 $B$ 的四行是乘以控制周期的名义强迫涡量基，已含横向分量的 0.5 系数。$U$ 的八行是周期执行器场。[名义读出](../pde_wm/wave10/physical.py)为 $p(x)=Q^\top x$，[外力读出](../pde_wm/wave10/forcing.py)为 $p^F_k=M^\top b_k$，其中 $M=BQ$，$b_k=A_k(\cos\phi_y,\sin\phi_y,\cos\phi_x,\sin\phi_x)^\top$。$M$ 在相对阈值 $10^{-5}$ 下的数值秩为 2。把当前场读出投到该二维子空间并不会给出外力的系数。

1. **41.65% 是场空间投影的比例。** 两初相位独立均匀且振幅独立，无限幅、无动作罚、忽略周期内非线性响应时，最小二乘可抵消的名义强迫场平方范数期望除以总平方范数期望为 $\operatorname{tr}(B U^\dagger U B^\top)/\operatorname{tr}(B B^\top)$。用两种 $64^2$ 环境实际张量在 CPU 双精度重算均为约 0.41649。分母不含观测噪声。这一几何比例不衡量传感器能恢复多少信息，也不界定逐相位或闭环减幅。
2. **43.78% 是已知本次跳变时的单步预测风险比。** 即使额外知道上一段真参数及此刻发生跳变，仍看不到新随机量。按[生成分布](../pde_wm/envs/spectral_control_envs.py)，相位增量的余弦均值 $\chi=-\sin(0.4\pi)/(0.4\pi)$，新振幅均值 1.05。最优预测是 $1.05\chi\,p^F_{k-1}/A_{k-1}$。在旧相位上也取平均，均方风险除以同条件恒零预测风险为 $1-1.05^2\chi^2/(1.05^2+0.5^2/12)=0.4378362$。分母为正的固定半正定权重均可用。
3. **19.55% 是另一信息集上的 H500 全期风险下界比。** [完整推导](WAVE10_LOAD_FILTER.md)向预测器透露历史外力与段龄，隐去当前跳变标记，计入首帧、持续期及是否跳变的不确定性。它是理想多次跳变分布上累计期望平方误差相对恒零预测的比值，不能用 43.78% 直接替代或仅乘跳变频率。两个风险比均不构成控制遗憾下界。

## 5　部分观测 PDE 的直接实证竞争

| 论文与作者代码 | 已验证的研究对象 | 对写作的影响 |
|---|---|---|
| Bieker 等，[Deep model predictive flow control with limited sensor data and online learning，2020](https://doi.org/10.1007/s00162-020-00520-4) | 圆柱及多圆柱流，从有限力系数观测历史学习循环预测模型，在线更新并作 MPC | “有限传感器历史、学习动力学、闭环流控”的组合已有直接前例 |
| **Marra 等**，[Proc. R. Soc. A 482，20251027，2026](https://doi.org/10.1098/rspa.2025.1027)，[原稿](https://arxiv.org/pdf/2511.19056)，[一维](https://github.com/Lmarra1/Latent-space-non-linear-model-predictive-control-for-partially-observable-systems/blob/main/_KS/5_nmpc_latent_UKF.py)与[二维代码](https://github.com/Lmarra1/Latent-space-non-linear-model-predictive-control-for-partially-observable-systems/blob/main/_KS2D/5_nmpc_latent_UKF.py) | KS 上以稀疏带噪观测、POD、算子推断、无迹卡尔曼滤波及非线性 MPC 闭环评估 | 与潜空间滤波规划路线高度重合，属于非神经的强基线 |
| Ozan 等，[Proc. R. Soc. A 481，20250476，2025](https://doi.org/10.1098/rspa.2025.0476)，[原稿](https://arxiv.org/pdf/2506.01755v3)，[EnKF、ESN 与 DDPG](https://github.com/MagriLab/DA-RL/blob/main/ddpg_with_enkf_esn.py) | KS 上通过低阶模型或回声状态网络与集合滤波同化部分噪声观测，结合在线强化学习 | 能对照动力学先验与滤波。在线交互预算须与离线训练分列 |
| Zhao 等，[PINO 预测控制，2025 预印本](https://arxiv.org/pdf/2510.03360)，[观察器](https://github.com/neuraloperator/pde-policylearning/blob/main/run_pde_observers.py#L105-L126)与[控制代码](https://github.com/neuraloperator/pde-policylearning/blob/main/run_control.py) | 湍流通道中从壁压恢复流动特征，用物理约束神经算子训练控制策略 | 神经观察器加策略的流体实证已有先例。壁压减阻与内部点测涡量不同，不能跨系统比较增益百分数 |

## 6　最少需要哪些补充证据

1. **只主张出现反转。** 冻结控制器、增益和场景生成器，在独立场景重测 $\Delta,G$ 的联合符号、配对区间及失败数。按场景聚类，保留训练种子的交叉结构。报告 State、Direct、Contrast 和零控制，保留 Jets 与 KS 作为未普遍反转的实例。不能将开发集 384 个组合数当成 384 个独立场景。
2. **进一步主张反转形成的时间段。** 按第 2 节实施零尾切换。再用同场景真场读出与真实一步梯度对照拆开观测误差和目标短视。若只在学习观察器中反转，不能归因于一步目标本身。若真场控制仍反转，尚不足以指认某个流体结构。
3. **若主张外力方向解释收益。** 对同一提议比较负荷子空间、正交补、五个同秩随机空间和等范数原方向。`matched_norm` 只对同一提议匹配幅值。不同闭环仍须报告各自的累计动作罚。布局按相同点数、噪声和训练预算比较默认、随机、状态及任务选点。按跳变后步数比较[六转移线性预测](../pde_wm/wave10/load_filter.py)与同标签递归预测，滞后一拍和当期真负荷两项仅作特权对照。若声称反馈不可替代，再加同外力、异初场的动作重放，以免把外力错配误读为反馈价值。

**检索边界。** 本页按可复核的具体比较选取 20 篇，含预印本。代码链接为作者公开实现的静态核读，未执行第三方实验。未列代码的条目按论文核验，不能据此判断作者是否开源。针对原有模型结果、十类方法及重复性风险，另见[相关工作](WAVE10_RELATED_WORK.md)和[新颖性审计](WAVE10_NOVELTY_AUDIT.md)。

## 附录　ICML 2027 主会投稿核对

截至 2026-12-18，[官方日期](https://icml.cc/Conferences/2027/Dates)与[征稿通知](https://icml.cc/Conferences/2027/CallForPapers)中的摘要、全文日期与项目安排一致。**1 月 8 日是本项目方法冻结日，也是投稿入口开放日。** 会议未要求当日冻结方法。

| 日期 | 应办事项 |
|---|---|
| 2026-12-31 AoE | 官网建议此前创建所有作者的 OpenReview 账户，留足激活时间 |
| 2027-01-14 23:59 AoE，即北京时间 1 月 15 日 19:59 | 提交正式题名、完整摘要和全部作者。此后可调顺序，不能增删作者。同步核对[互审资格和投稿限额](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas)，有合资格作者时须指定互审人。全体不合资格的稿件可获互审豁免，受单篇限额约束 |
| 2027-01-22 23:59 AoE，即北京时间 1 月 23 日 19:59 | 提交匿名全文及补充材料。按[作者说明](https://icml.cc/Conferences/2027/AuthorInstructions)，LaTeX 模板、正文至多 8 页、正文与参考文献及附录合成一个至多 50 MB 的 PDF。匿名代码仓库须锁定提交后不再修改的分支，仓库链接放在补充 ZIP 中的单独文本文件 |
| 2027-01-28 AoE | 标准费用每稿 20 美元，须按官方期限缴费或获准豁免，另有折扣政策 |
| 2027-02-23、05-03 | 分别为第一阶段拒稿通知和最终决定 |

[贡献类型](https://icml.cc/Conferences/2027/ContributionTypes)须选一项。若核心是能改变评价结论的协议、数据和跨任务对照，可选 **Datasets, Evaluations, and Benchmarks**。若考虑 **Negative Results**，须解释何种已有判断被推翻、适用条件及其重要性。单个内部环境上某控制器输给零动作不足以支撑后者。

主会常规稿在参考文献前分设无编号的 Impact Statement 和 AI Disclosure Statement，二者不计入正文页数。按[生成式 AI 使用政策](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)，据实列出实质性辅助，包括涉及的文献筛选、理论、代码或实验设计及实际完成的核验。不要把工具复核记作人工复现。
