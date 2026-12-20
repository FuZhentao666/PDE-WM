# Wave 10 相关工作与可比实验

首轮检索日期为 2026-12-17，按新增问题补查至 2026-12-20。代码基准为 [27ae684](https://github.com/FuZhentao666/PDE-WM/tree/27ae684fb0f7dcd098eb767501f75c7b51cc9fff)。本页记录文献证据和适合对照的问题，[新颖性审计](WAVE10_NOVELTY_AUDIT.md)列出能推翻候选解释的实验。[执行计划](WAVE10_EXECUTION_PLAN.md)规定数据用途。文献中的性能均未计入本项目实验。

**最值得追问的是同化改变了哪一次决策。** [LQGNet](https://arxiv.org/pdf/2210.12803) 已展示不够精确的状态估计有时可以补偿控制器失配。[DA-MIRL](https://arxiv.org/abs/2506.01755) 已在部分观测的 KS 方程中结合滤波与控制。[NAPI-MPC](https://proceedings.mlr.press/v283/li25d.html) 已将端口哈密顿模型用于 PDE 预测控制。[Kong 与 Fresca](https://arxiv.org/abs/2611.13203) 已验证流动控制中预测、动作梯度和实际效果可能分离。Wave 10 可检验的增量在于固定动力学、观测历史和候选动作，分开测量初始同化、后续校正、规划预算和求解器误差对长时控制的影响。

## 从同化诊断到真实动作比较

单步最优性对长期能保证什么，可以分别与[闭环瞬时流体控制](https://doi.org/10.1137/S036301290241246X)、[动态规划的后续策略评价](https://doi.org/10.3166/ejc.11.310-334)和[参考指令调节](https://doi.org/10.1016/S0005-1098%2802%2900135-8)比较。每个时刻拒绝即时吃亏的方案与检查全期后续价值有不同的保证。满足动作或状态限制也不能单独解决累计费用问题。文末将策略展开、最坏情形和信息到达时点的工作分开列出。

2026-12-20 补核了[文献库](../paper/wave10/references.bib)中的书目信息。补入 [KalmanNet](https://doi.org/10.1109/TSP.2022.3158588)、[非线性 MPC 的稳定性分析](https://doi.org/10.1109/TAC.2023.3235244)和[反馈滤波](https://doi.org/10.23919/ACC.2004.1383925)的页码。扰动 LQR 的题名以[预印本第二版](https://arxiv.org/abs/2610.29910v2)为准。书目信息一致只能说明所引版本可以定位。论断是否由原文支持需要结合各篇假设和比较对象审查。

## 检索与证据口径

以论文标题、摘要、原文中的算法与实验章节交叉核查，另查作者代码和会议目录。对 2026 年工作，检索到 arXiv 并不能确定录用。表中“预印本”表示本次核实的版本，未断言没有其他发表版本。“会议目录”表示标题已匹配[官方 NeurIPS 2026 名单](https://neurips.cc/Downloads/2026)，技术细节来自链接原文。代码链接表示已查到相关实现，未验证其在本仓库的运行结果。非穷尽检索不支持优先权声明。

| 优先追踪的问题 | 英文检索词组合 | 判断可比性的关键 |
|---|---|---|
| 同化是否改善决策 | task-driven estimation, Kalman gain, LQG control loss, differentiable filter, posterior, latent linear filtering | 估计损失、下游控制损失、推理特权信息、固定控制器 |
| 候选排序、梯度与优化 | decision-focused learning, value-aware model learning, same-state candidate regret, model exploitation, CEM depth, differentiable MPC | 同一状态与候选集、执行代价、重新规划和真实交互预算 |
| 耗散与长时数值性质 | port-Hamiltonian neural networks, discrete passivity, dissipative world models, operator inference, symplectic neural operator | 连续或离散、外部输入、同化次数、潜空间或物理量 |
| PDE 与部署 | partially observed PDE control, sparse sensing, data assimilation, Kuramoto–Sivashinsky, forced turbulence, robust output feedback, Controlgym | 边界与执行器、测量和噪声、重拟合、评价时域 |

## 1. 端口哈密顿神经网络与离散功率平衡

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Desai 等，[pHNN](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.104.034312)，Physical Review E 2021，[原文](https://arxiv.org/abs/2107.08024) | 将储能、耗散与外加时变驱动分开学习，含受迫 Duffing 系统 | 显式表示外力和耗散已有先例，需测受控、观测更新后的误差 |
| Neary 与 Topcu，[Compositional Learning](https://proceedings.mlr.press/v211/neary23a.html)，L4DC 2023 | 通过物理互联组合 pH 神经 ODE，测试有控制输入和非线性阻尼的弹簧质量系统 | 物理端口含义需要单独验证，潜空间分解不自动识别真实互联 |
| Roth 等，[Stable Port-Hamiltonian Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48cf746df45ef6f74f53805136b4b348-Abstract-Conference.html)，NeurIPS 2025，[定理 3.1](https://papers.neurips.cc/paper_files/paper/2025/file/48cf746df45ef6f74f53805136b4b348-Paper-Conference.pdf) | 约束储能函数以保证无输入系统的 Lyapunov 稳定性，测试旋转刚体、串联水箱及多物理场仿真 | 该定理不覆盖有输入、含同化跳变的 PDE 闭环 |
| Geng 等，[pH 算子推断](https://doi.org/10.1016/j.cma.2025.118042)，CMAME 2025，[原文](https://kramer.ucsd.edu/img/pubs/J44_data-driven-ROMs-portHamiltonian-OPINF-2025.pdf) | 已知 Hamiltonian 函数形式，由状态与输出快照推断保结构降阶算子，测试弹簧阻尼与 Toda 晶格 | 低维结构辨识本身缺少新意。应比较匹配的自由残差、零残差和线性锚点 |
| Celledoni 与 Høiseth，[离散无源性](https://arxiv.org/abs/1706.08621)，2017 预印本 | 离散梯度与分裂法满足离散无源性，数值例含受控单摆 | 二次储能的中点恒等式有数值分析前史。需给出代码实际使用的算子求值点及外部供能 |

## 2. 结构化、耗散世界模型

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Luan 与 Shi，[PH-Dreamer](https://arxiv.org/abs/2605.18303)，2026 预印本 | 结构化递归状态的投影动力学，估计能量与功率并用于 actor–critic。视觉控制含 DeepMind Control Suite 的 Cheetah、Reacher 与 Walker | 已有 pH 世界模型。仓库中的同名变体需要逐项列出与原文训练和策略的差异 |
| Li 等，[CIPHER](https://arxiv.org/abs/2605.16682v2)，2026 预印本 | 观测历史对比学习教师，再以可逆变换实现潜 pH 动力学，预测任务含摆与三质量系统 | 承认部分观测下的潜 pH 实现已有研究。区分预测可辨识性与稀疏反馈控制收益 |
| Tang 等，[HaM-World](https://arxiv.org/abs/2605.05951v3)，2026 预印本 | 记忆条件化的 Hamiltonian 子空间、非保守上下文和残差，配合 CEM。六个 DeepMind Control Suite 任务 | 需要历史消融、固定规划器和固定输入预算，才能区分记忆效果与几何结构 |
| Zoabi 等，[Hamiltonian JEPA](https://arxiv.org/abs/2609.33497)，2026 预印本 | 选择正交控制子空间，耗散 pH 潜转移配合输入端口方向上的动作恢复，含 PushT、Reacher 和 OGB-Cube | 输入方向重加权已有直接先例。仅作相关工作，Route A 保持冻结 |
| Rajkumar 等，[K-PWM](https://arxiv.org/abs/2611.11521)，NeurIPS 2026 会议目录 | Koopman 双线性转移、非线性观测、扩展 Kalman 滤波与平滑、不确定性 MPPI，测试部分观测 Gymnasium MuJoCo 与 Menagerie 机器人 | 与结构化转移、观测同化、规划三部分均重合。应区分双线性模型的高斯预测与线性锚点传播的协方差近似 |

## 3. 决策导向的模型学习与可微 MPC

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Amos 等，[Differentiable MPC](https://proceedings.neurips.cc/paper/2018/hash/ba6d843eb4251a4526ce65d1807a9309-Abstract.html)，NeurIPS 2018，[代码](https://github.com/locuslab/mpc.pytorch) | 在求解器固定点对局部凸近似的 KKT 系统求导，以模仿学习拟合目标或动力学，测试单摆与 CartPole | 对候选动作求梯度、对有限步优化过程反传、对收敛解隐式微分是三种不同计算 |
| Mandi 等，[决策学习与排序](https://proceedings.mlr.press/v162/mandi22a.html)，ICML 2022，[代码](https://github.com/JayMan91/ltr-predopt) | 对可行解子集构造逐点、成对和列表排序损失，含最短路、能源调度和匹配 | 把候选动作按代价排序已有一般形式。需要说明候选分布、真实监督成本与在线使用方式 |
| Hansen 等，[TD-MPC](https://proceedings.mlr.press/v162/hansen22a.html)，ICML 2022，[代码](https://github.com/nicklashansen/tdmpc) | 任务相关潜动力学结合短时优化与学习的终端价值，测试 DMControl 和 Meta-World | 长时收益受终端价值和数据采集影响。若比较，分列离线模型与额外在线交互 |
| Tian 等，[LQG 中的直接潜模型学习](https://proceedings.mlr.press/v211/tian23a.html)，L4DC 2023 | 面向多步代价学习部分观测 LQG 的潜表征，给出特定假设下的有限样本保证 | 这是理论参照。不能将线性高斯结论外推到非线性 PDE 与有界动作优化 |
| Liu 等，[Decision-focused HVAC MPC](https://doi.org/10.1016/j.energy.2026.142041)，Energy 2026 | 在 BOPTEST 热泵系统中比较凸 MPC 的隐式微分和神经 MPC 展开训练，评价能耗与舒适度 | 下游代价微调已有工业应用。Wave 10 应保持评价函数不变 |
| Węgrzynowski 等，[Learning What Matters](https://openreview.net/pdf?id=QhrxhlTuPt)，OpenReview 稿件，录用状态未核实 | 用可微 MPC 的任务敏感度加权多步预测误差，MuJoCo 中测试不同负载的 Franka Panda 轨迹跟踪 | 与“控制相关状态误差”直接相邻。需区分调动力学和调同化器，报告约束激活情形 |

## 4. 价值感知模型学习

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Farahmand 等，[VAML](https://proceedings.mlr.press/v54/farahmand17a.html)，AISTATS 2017 | 按价值函数类约束转移模型误差，在有限随机游走 MDP 中与极大似然对照 | 价值感知误差有明确函数类。短视候选代价差不等于价值函数一致性 |
| Voelcker 等，[VaGraM](https://cvoelcker.de/assets/pdf/paper_vagram.pdf)，ICLR 2022，[代码](https://github.com/pairlab/vagram) | 依据价值梯度加权预测误差，在 Pendulum 和添加干扰维度的 Hopper 评估 | 若采用梯度加权，需比较全场误差、固定方向、任务方向和等秩随机方向 |
| Nikishin 等，[Control-Oriented MBRL](https://cdn.aaai.org/ojs/20758/20758-13-24771-1-2-20220628.pdf)，AAAI 2022 | 对模型诱导的 Bellman 最优条件隐式微分，直接优化回报，测试 CartPole 和 HalfCheetah | 模型失配下的直接回报优化已有工作。固定世界模型只调滤波器可缩小解释范围 |
| Lee 等，[PEAR](https://arxiv.org/abs/2605.01361v2)，2026 预印本 | 在局部活跃约束稳定等条件下，利用切空间和曲率计算 regret 梯度，测试线性与二次规划 | 动作饱和时区分可行方向与原始梯度。局部灵敏度不可跨越活跃集切换直接使用 |

## 5. 任务导向估计与控制相关子空间

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Rowley，[Balanced POD](https://cwrowley.princeton.edu/papers/bt_ijbc3.pdf)，International Journal of Bifurcation and Chaos 2005 | 用可控性与可观性信息近似平衡截断，在平面通道线性化流动中对比 POD/Galerkin | POD 的高能模态与输入输出重要模态可以不同。保留同基比较，再检验动作敏感方向 |
| Pacelli 与 Majumdar，[Task-Driven Estimation and Control](https://doi.org/10.1109/ICRA.2019.8794213)，ICRA 2019，[原文](https://par.nsf.gov/servlets/purl/10096273) | 以信息瓶颈合成任务表示和策略，在线过滤相关变量。试验包含 Lava 离散任务和弹簧负载倒立摆 | 任务相关估计的思想已有明确来源。要解释的是有限传感、失配和规划预算的交互 |
| Tzoumas 等，[LQG Control and Sensing Co-Design](https://doi.org/10.1109/TAC.2020.2997661)，IEEE TAC 2021，[原文第 III 节](https://arxiv.org/pdf/1802.08376) | 控制律诱导的矩阵加权估计协方差进入传感器选择，例子为编队控制和机器人导航 | 低全场误差与高控制收益并非等价目标。在线性高斯最优滤波设定，不能用这个事实推断次优增益更好 |
| Casspi 等，[LQGNet](https://doi.org/10.1109/ICASSP49357.2023.10095181)，ICASSP 2023，[原文图 2 和算法 1](https://arxiv.org/pdf/2210.12803)，[代码](https://github.com/KalmanNet/LGQNet_ICASSP23) | 固定 LQR 结构，以闭环二次代价训练估计器增益。在二维系统上旋转真实演化矩阵或观测矩阵制造失配，比较估计 MSE 和控制代价 | **B3 的直接先例**。检验控制器失配补偿能否解释表面反转，尤其看更换规划器后效果是否保留 |
| Kayalıbay 等，[Filter-Aware MPC](https://proceedings.mlr.press/v211/kayalibay23a.html)，L4DC 2023 | 估计未来可跟踪性，在规划时惩罚预计的跟踪误差，含视觉导航和双连杆机械臂 | 在 MPC 内改变信息偏好与在固定 MPC 前改变估计器有不同因果位置，应各自消融 |

## 6. 可微滤波、缺测与稳健更新

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Sinopoli 等，[间歇观测下的 Kalman 滤波](https://eceweb.ucsd.edu/~massimo/Papers_files/Kalman.pdf)，IEEE TAC 2004 | 研究随机到达观测时的误差协方差，给出标量及不稳定模态示例 | 固定长度 blackout 和随机独立丢包应分别报告。该线性理论不能给本项目直接指定丢包阈值 |
| de Ruiter，[瞬态与稳态增益](https://sdac.blog.torontomu.ca/files/2016/02/JAERO1199_paper.pdf)，J. Aerospace Engineering 2012，[作者书目](https://sdac.blog.torontomu.ca/publications/journal-articles/) | 卫星姿态估计中近似 Kalman 增益的瞬态部分，再切换到常增益 | 初始增益与后续递推的拆分有历史依据。需实测首次更新对闭环反转的解释比例 |
| Haarnoja 等，[Backprop KF](https://proceedings.neurips.cc/paper/2016/hash/697e382cfd25b07a3e62275d3ee132b3-Abstract.html)，NeurIPS 2016 | 将递归概率滤波写成可反传计算图，实验包括合成跟踪和 KITTI 视觉里程计 | 可微同化已有成熟做法。训练目标和梯度路径必须具体说明 |
| Fang 等，[创新饱和 EKF](https://doi.org/10.1109/TCST.2021.3077535)，IEEE TCST 30(2)，2022 年卷期，[原文](https://arxiv.org/abs/1904.00335) | 饱和测量新息抑制异常值，案例为 GPS 移动机器人定位 | 截断新息是稳健滤波对照。物理强迫切换产生的大新息可能携带有用信号 |
| Revach 等，[KalmanNet](https://doi.org/10.1109/TSP.2022.3158588)，IEEE TSP 2022，[原文](https://research.tue.nl/files/201346390/KalmanNet_Neural_Network_Aided_Kalman_Filtering_for_Partially_Known_Dynamics.pdf)，[代码](https://github.com/KalmanNet/KalmanNet_TSP) | 在部分已知状态空间模型中以 RNN 学增益，含 Lorenz 吸引子与失配实验 | 解析增益的标量插值和完整增益网络有不同容量，训练监督和标定成本都需列出 |
| Mejari 等，[潜线性模型与可微 KF](https://arxiv.org/abs/2607.14273)，作者标注 CDC 2026 接收 | 联合训练自动编码器、潜线性转移和滤波，利用稀疏温度测量重建热扩散场 | 适合作为过滤误差导向的概念对照。控制目标若有效，应超过等预算重建损失 |
| Yang 等，[PolicyKF](https://arxiv.org/abs/2612.20605)，2026-12-13 预印本 | 用无量纲新息统计驱动小型递归策略，对解析滤波器施加有界调节，用参考状态训练。含四维系统的多噪声族测试 | **B3 的直接先例**。仅凭新息、方差与有界门控无法主张原创。需要控制目标自身的增量证据 |

## 7. 模型误差、候选分布与规划器过度优化

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Lambert 等，[Objective Mismatch](https://proceedings.mlr.press/v120/lambert20a.html)，L4DC 2020 | 在 CartPole 和 HalfCheetah 中分析一步对数似然与下游回报的脱节 | 单个相关性反转不足以构成机制。需要受控干预和可靠负例 |
| Bhamidipaty 等，[Imperfect World Models are Exploitable](https://arxiv.org/abs/2605.15960v3)，NeurIPS 2026 会议目录 | 从真实与近似转移下的策略价值排序反转定义可利用性，给出策略集与有限时域理论 | 共同状态下的有限计划对反转可作局部证据。它不直接等同于该文整个策略集上的命题 |
| Wang 等，[Decision-Metric Alignment](https://arxiv.org/abs/2608.18746)，2026 预印本 | 区分随机候选和 CEM 各轮的真实排序一致性，含 PushT、Reacher、Cube | 全池 Spearman 需搭配优化后期局部 regret，保留并列值和无定义的相关系数 |
| Qiu 等，[AD-WM](https://arxiv.org/abs/2609.30264v2)，2026 预印本 | 对预测器施加动作恢复正则，比较全候选池和 CEM 精英集合的表现，含 OGBench-Cube | 已有动作可辨识训练和精英 regret。应检验同一动力学下滤波变化对局部候选的效应 |
| Zhang 与 Li，[Do Latent World Models Really Select the Right Actions?](https://arxiv.org/abs/2609.05461v2)，2026 预印本，11 月修订 | 在 PointMaze、Wall、Push-T 与 Meta-World 回放候选，区分搜索覆盖、打分和重规划 | 分别报告候选池最优代价、打分选择损失和真实重规划收益。勿沿用早期版本的定性判断 |
| Zhang 等，[Knowing When to Stop Thinking](https://arxiv.org/html/2610.28011v2)，2026 预印本，12 月修订 | 表 9 在 PushT 和 Wall 中执行不同深度的计划，展示平台期与预测继续改善但真实效果回落两类情形 | **C2 的直接先例**。固定 PDE 状态与扰动，再比较梯度规划路径和反馈结果。需有不发生反转的反例 |
| Lu 等，[Decision-Aligned Selection](https://arxiv.org/abs/2611.28919)，2026 预印本 | 在冻结候选池上分离能改变排序的误差，聚合多个检查点的标准化分数。含 PushT、Wall、Reacher | 相对于零动作的成本差可去掉共同偏差，但不消除尺度误差。要独立报告排序与绝对代价 |
| Shimada 与 Nozaki，[MRAS-WM](https://arxiv.org/abs/2612.22378)，2026-12-14 预印本 | 从已执行片段适配冻结世界模型的候选预测，在模拟推物任务中考察摩擦和质量分布变化 | 纠正预测器和调整后验是不同干预。若线上更新参数，单列测试时适配协议 |

## 8. 鲁棒性与不确定性规划

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Mayne 等，[鲁棒输出反馈 MPC](https://doi.org/10.1016/j.automatica.2006.03.005)，Automatica 2006 | 对受约束离散线性系统和有界扰动，结合稳定观测器、估计误差不变集与管状 MPC | 这是有条件的约束满足理论。软惩罚、动作限幅和回退均不能自动继承保证 |
| Chua 等，[PETS](https://papers.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html)，NeurIPS 2018，[代码](https://github.com/kchua/handful-of-trials) | 概率动力学集成与轨迹采样传播不确定性，含 CartPole、Pusher、Reacher 和 HalfCheetah | 单模型滤波协方差不能代替动力学集成分歧。集成需要匹配额外训练和推理预算 |
| Yu 与 Rosendo，[RAMCO](https://doi.org/10.3389/frobt.2021.617839)，Frontiers in Robotics and AI 2021 | 用预采数据训练贝叶斯动力学，按 CVaR 规划，包含合成 Eidos 环境 | 规划器内部风险和跨真实轨迹报告的 CVaR 是不同对象。必须标注分布和坏尾方向 |
| Li 等，[NAPI-MPC](https://proceedings.mlr.press/v283/li25d.html)，L4DC 2025，[原文](https://raw.githubusercontent.com/mlresearch/v283/main/assets/li25d/li25d.pdf) | 分布式 pH 系统中用高斯过程学储能，场景 MPC 生成监督，神经控制器快速执行。测试非线性弦的端点控制 | **结构化 PDE 预测控制的直接先例**。物理结构先验、离线蒸馏和稀疏观测下在线规划的预算需分别比较 |

## 9. 部分观测 PDE 控制、系统辨识与基准

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Proctor 等，[DMDc](https://doi.org/10.1137/15M1013857)，SIAM J. Applied Dynamical Systems 2016 | 用受控快照分离自主动力学和执行器影响，含反馈下的不稳定线性系统 | 线性辨识本身可能很强。分别给出项目的 DMDc-KF-LQR 和共用滤波与规划器的线性模型 |
| Hwang 等，[算子学习求解 PDE 约束控制](https://cdn.aaai.org/ojs/20373/20373-13-24386-1-2-20220628.pdf)，AAAI 2022 | 先训练正则化解算子，再推断最优控制，含 Poisson 源项控制和 Burgers 方程 | 控制反演与持续接收稀疏测量的反馈任务需分表 |
| Mowlavi 与 Benosman，[RL-ROE](https://doi.org/10.1038/s41598-024-72055-1)，Scientific Reports 2024，[预印本](https://arxiv.org/abs/2302.01189) | 以策略学习低阶模型的观测校正，在 Burgers 和 Navier–Stokes 中测试少传感器估计 | 新增益若只改善状态估计，应按估计贡献评价。区分学习校正项的奖励与施加于 PDE 的物理控制收益 |
| Zhang 等，[Controlgym](https://proceedings.mlr.press/v242/zhang24b.html)，L4DC 2024，[代码](https://github.com/xiangyuan-zhang/controlgym) | 36 个工业环境和 10 个 PDE 环境，支持调整空间离散规模。本项目关心 Burgers、Allen–Cahn 和 KS | 记录上游版本、变化后的动作界、观测布局、噪声、时间步与代价。改造协议下的结果需明确标注 |
| Ozan 等，[DA-MIRL](https://arxiv.org/abs/2506.01755v3)，[Proc. R. Soc. A 481, 20250476，2025](https://andreanovoa.github.io/publications/ozan-damirl/)，[代码](https://github.com/MagriLab/DA-RL) | 以粗粒度模型或受控回声状态网络预测，用 EnKF 同化，DDPG 基于估计控制部分观测、含噪的 KS | **KS 上更直接的同化基线**。复用前应匹配初态、观测、执行器、动作频率和训练期真实交互 |
| Gallagher 与 Guglielmi，[目标无关 PDE 预测控制](https://arxiv.org/abs/2607.21644v2)，2026 预印本 | 冻结二维 Navier–Stokes 的动作条件 JEPA，比较潜空间距离和动能探针 MPPI，考察噪声与缺失像素 | 冻结模型后调整目标已有先例。动能追踪与本项目涡量平方的目标不同，收益数值不可直接对齐 |
| Kong 与 Fresca，[Audited Gradients, Anchored Policies](https://arxiv.org/abs/2611.13203)，2026 预印本，[原文](https://arxiv.org/pdf/2611.13203) | 在圆柱尾流、三圆柱、二维强迫湍流和参数 KS 上，以求解器中心差分审计代理梯度，采用低维反馈锚点及策略偏移惩罚 | **跨 A/B/C 的直接先例**。在当前规划动作附近复查梯度。线性代价混合、约束动作改变量、向反馈策略施加惩罚必须分开 |
| Zhang、Page 与 Rigas，[PLatent](https://arxiv.org/abs/2612.02247)，2026-12-01 预印本 | 训练期联合全场和稀疏信息，部署只使用稀疏测量，含二维和三维尾流、部分可见运动控制 | 训练用全场、上线用传感器的设定已有直接工作。额外全场监督需按方法一致计费 |

## 10. 保结构神经算子与长时间数值性质

| 论文与状态 | 机制与实验 | 对 Wave 10 的约束 |
|---|---|---|
| Humphries 与 Stuart，[Runge–Kutta Methods for Dissipative and Gradient Dynamical Systems](https://www.math.mcgill.ca/humphries/research/papers/0731075.pdf)，SIAM J. Numerical Analysis 1994 | 对满足文中耗散条件的 ODE，分析代数稳定 Runge–Kutta 方法的吸收集和小步长下的离散吸引子 | 本项目用显式预测点确定算子，再作用于实际中点。直接套用全隐式阶段结论缺少依据 |
| Li 等，[Learning Chaotic Dynamics in Dissipative Systems](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6ad68277e27b42c60ac228c9859fc1a2-Abstract-Conference.html)，NeurIPS 2022，[原文](https://arxiv.org/abs/2106.06898) | Markov 神经算子使用耗散正则或后处理，测量短期预测和 Kolmogorov 湍流长期统计 | 准确复现不变测度、稳定数值滚动和受控逐轨代价是不同结论 |
| Zhou 与 Barati Farimani，[Hamiltonian Neural PDE Solvers](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2cb47172fab526fddec0cb12155cb2b1-Abstract-Conference.html)，NeurIPS 2025，[代码](https://github.com/anthonyzhou-1/hamiltonian_pdes) | 用核积分表示 Hamiltonian 泛函并自动求泛函导数，含一维平流和 KdV | 泛函守恒与有限维投影储能的受迫平衡需要分别证明 |
| Makara 等，[Symplectic Neural Operators](https://arxiv.org/abs/2605.15881)，NeurIPS 2026 会议目录，[实验](https://arxiv.org/html/2605.15881v1) | 对无限维 Hamiltonian 系统保辛，长时论证同时依赖结构与逼近精度，含波动、Schrödinger 和非线性 Klein–Gordon 方程 | 保辛与耗散的目标不同。能量行为的实验和控制增益的实验需独立报告 |

## 比较顺序与文献边界

1. **先隔离已有方法之间的差异。** 先比较相同动力学、相同观测下的固定与时变增益，再把有效规划修改同时用于 Linear、Free、pH、GRU。传感布局或先验改变后重新辨识的结果单列。
2. **若宣称新同化算法，优先比较同预算控制损失。** 在相同输入与参数预算下，比较重建训练、控制训练、固定增益与可调增益。若只实现 LQGNet 思路的缩小版本，应称“控制损失训练的增益基线”，避免将它写成官方实现复现。
3. **若宣称优于外部方法，先对齐交互。** DA-MIRL 需要策略训练，PETS 需要概率集成，NAPI-MPC 使用已知结构和离线场景优化。只有在预算、任务和信息一致时才能做性能排名。文献中的其他任务只支持机制对照。
4. **评价型论文需展示可复查的边界。** 公开共同状态和动作生成规则、数值收敛对照、首次失效记录及未支持原假设的环境。不把新探索直接用于已封存的确认集。

## 11. 只估计控制所需量及线性辨识正则化

12 月 18 日补查了 KS 同读出干预最接近的几类工作。[书目信息](wave10_ks.bib)按期刊记录列出。这里分别问三个问题。

1. **哪些量需要估计？** [Montanari 等，PNAS 2022](https://doi.org/10.1073/pnas.2113750119)研究线性网络的函数可观测性、传感器选择与目标估计，[代码](https://github.com/montanariarthur/FunctionalObservability)提供网络实例。只恢复目标线性函数已有理论。部分观测的非线性 KS 上，约束两个估计具有相同的瞬时致动器读出，仍容许不同的有限时域动作梯度。即使两种估计在给定历史上相同，执行不同动作后也应分别记录其新历史。
2. **能量大和控制价值大是否一致？** [Rowley 与 Dawson，Annual Review of Fluid Mechanics 2017](https://doi.org/10.1146/annurev-fluid-010816-060042)讨论了流动降阶中 POD 最优性的适用指标及控制所需输入输出特性。[Kalur 与 Hemati，AIAA Journal 2020](https://arxiv.org/abs/1907.01664)把输出投影与平衡截断用于剪切流瞬态能量控制。这里固定 POD 空间，改变观测器在读出核空间中的取值。须用物理求解器与实际估计误差检验敏感度。一个低能模态也可能承载有效的物理响应。
3. **能否用更好的线性模型解释控制改进？** [Proctor 等，2016](https://doi.org/10.1137/15M1013857)给出受控动力学辨识基础。[Vega-Zambrano 等，Digital Chemical Engineering 2026](https://doi.org/10.1016/j.dche.2026.100315)已将 Tikhonov 正则化的 DMDc 与 MPC 用于连续制药设备控制。后者核对了期刊摘要与元数据，未取得全文实现细节。我们固定训练样本、时钟和代价，对比只换规划矩阵与连同滤波器一起重拟合。正则化辨识和相连的 MPC 均有先例，任务不同，不能直接比较成绩。

据此，KS 的可检验贡献限于同一批历史上的[补空间干预](WAVE10_KS_COMPLEMENT.md)和[线性重拟合对照](WAVE10_KS_REGULARIZATION.md)怎样共同影响物理反馈。开发集的关联与完整闭环干预应分开报告。

## 2026-12-19 补核｜计划误差与有符号重放

| 原文与状态 | 相关结论 | 本文可主张的差异 |
|---|---|---|
| You 等，[预印本，定理 1 式 (3)](https://arxiv.org/pdf/2607.10362#page=3) | 对同一可选计划集合，按预测目标精确取最小值时，真实次优性由全体候选上的代价误差上确界的两倍控制。分布平均误差没有给出该上界 | [第 6.2 节](WAVE10_THEORY.md)保留有限优化误差、附加规划代价与平移不变的误差极差。这是同一比较原理。更有区分度的是用实际重放的三项代价给出**反向**约束，见[带符号的代价分解](WAVE10_SIGNED_COSTS.md) |
| Lambert 等，[L4DC 2020](https://proceedings.mlr.press/v120/lambert20a.html) 和 Farahmand 等，[AISTATS 2017](https://proceedings.mlr.press/v54/farahmand17a.html) | 讨论动力学拟合与控制目标失配，以及用下游价值评价模型 | 这里配对相同状态、历史测量和候选，区分条件动作选择与真实重规划后的轨迹。没有提出通用价值损失 |
| Zamorano，[预印本，第 3 节](https://arxiv.org/pdf/1601.04984#page=7) 和 Pighin，[预印本](https://arxiv.org/abs/2002.04485) | 非线性 PDE 的跟踪目标可以非凸。半线性最优控制也存在多个极小解 | 三个固定输入上的中点违背只否定一类评分函数。它既不证明存在多个极小解，也不证明求解器已找到物理最优动作。这里报告有噪声稀疏观测产生的真实动作序列、换供体和跨数值方案的逐初态发生频率 |
| Owen 与 Eckles，[Annals of Applied Statistics，2012](https://doi.org/10.1214/12-AOAS547) | 交叉随机因子下，独立的单元重采样会遗漏依赖。因子重采样的性质依赖设计 | 这里数据与标签交叉，初态嵌套在数据中。五个数据集的区间不享有精确有限样本覆盖保证。另用独立批次的二元成功事件估计另一个量 |

可选计划上的上确界不可换成只在选中动作上测量的误差。例如真实成本为 (1, 0)，预测成本为 (1, 2)。选择首项时预测完全准确，真实遗憾仍为 1。这个例子解释了为何要保存未选动作，并核实它们的真实代价。它不反驳 You 等式 (3) 的原始量词。

## 2026-12-19 补核｜有界输入下的两模态反例

[Simo 与 Armero（CMAME，1994）](https://doi.org/10.1016/0045-7825%2894%2990042-6)已经把无外力下的能量稳定性与长时间耗散性质分开讨论。[Humphries 与 Stuart（SIAM J. Numer. Anal.，1994），定理 3.8](https://www.math.mcgill.ca/humphries/research/papers/0731075.pdf#page=14)针对满足相应条件的代数稳定 Runge–Kutta 方法证明吸收集性质。项目实现分别在预测锚点和求解中点计算两个因子，不能直接套用全隐中点法的结论。[两模态判据](WAVE10_THRESHOLD.md)给出该特定参数族中存在无界轨道的充要条件、临界二周期和无界轨道的渐近能量斜率。对任意学习型控制器的稳定性没有此类结论。

## 2026-12-19 补核｜逐期检查与整段策略改进

[Bewley、Moin 与 Temam，JFM 2001](https://doi.org/10.1017/S0022112001005821)以平面槽道和壁面吹吸研究预测控制时域。较长时域控制与极短时域优化的表现差异早有实证。本文的周期涡量系统、体力执行器与目标均不同。不能把“预见未来可能有用”单独列为新发现。

[Bertsekas，European Journal of Control 2005，第 4 节](https://www.mit.edu/~dimitrib/ADP-MPC.pdf#page=11)给出从基础策略的后续代价构造 rollout 改进的条件。[Fazel 等，ICML 2018，补充材料引理 10](https://proceedings.mlr.press/v80/fazel18a/fazel18a-supp.pdf#page=2)给出线性二次控制器之间的代价差分解。本文把逐步局部检查和含基础策略后续代价的比较分开。前缀代价相减再求和是已有原理。局部检查失败无法反驳完整的策略改进定理。

两个二次不等式之间的蕴含关系也可以通过 [Pólik 与 Terlaky，SIAM Review 2007](https://doi.org/10.1137/S003614450444614X)综述的 S 引理研究，应用时需要处理严格可行性。本文[逐期保证的精确范围](WAVE10_STAGE_BOUND.md)直接在动作像空间上证明充要条件，给出有界后继场和固定节省裕量下可以达到的损失上界，并将其化为二维剪切流的共频条件。这个形式可用于检验“每一步都更便宜”的论断。不能据一次定向检索声称该判据首创。

## 2026-12-19 补核｜单步反馈和评测时域

[Hinze，SIAM J. Control Optim. 44，564–583，2005](https://doi.org/10.1137/S036301290241246X)已研究非定常 Navier–Stokes 的瞬时闭环控制及其稳定化作用。[Köhler、Zeilinger 和 Grüne，IEEE TAC 68(10)，2023](https://arxiv.org/abs/2110.11021)在可检测和指数可镇定等条件下分析较长预测时域带来的稳定与相对无限时域最优代价的性能保证。[本项目的计算](WAVE10_GREEDY.md)始终使用一步预测。改变的是同一策略运行后的计分期限。对照为不施加控制，且无外力的自由演化本来就严格收缩。瞬时控制、完成平方、热半群与 Lyapunov 级数均是已有工具，不能用作首创主张。

## 2026-12-19 补核｜约束、可行性和比较基线

[Gilbert 与 Kolmanovsky，Automatica 38，2002](https://www2.et.byu.edu/~beard/papers/library/gilbertKolmanovsky02.pdf)研究带状态和控制约束的非线性跟踪参考调节器。[Wabersich 与 Zeilinger，Automatica，2021](https://www.sciencedirect.com/science/article/pii/S0005109821001175)的[开放版本](https://arxiv.org/abs/1812.05506)研究受约束非线性动力学中学习控制器的预测安全过滤。[Zhang、Mattsson 与 Zachariah，IEEE CDC 2024](https://arxiv.org/abs/2409.16041)以模型不确定性下的基线遗憾为出发点，用有限脉冲响应辨识和情景优化改进输出反馈。[Sabag 等](https://arxiv.org/abs/2105.01244)比较因果控制器和预知扰动的无限时域 LQR 最优控制器。

保持未来可行、比较指定基线、用误差半径收紧不等式，均有既有研究。[这里的判据](WAVE10_FORCED.md)固定逐期最小化的规则，比较同一驱动下的零控制轨迹，要求任意加性输入都满足累计二次代价保证。动作像封闭、二次差矩阵半正定以及抵消历史偏离的命令始终可行，合起来是该保证的充要条件。修改可行域得到的充分保证只控制累计代价。参考调节器和安全过滤器还关心状态限制，不能将两种目标等同。未据此主张优先权。

## 2026-12-19 补核｜固定阶矩阵单调性与有限期控制

[Osaka、Silvestrov 与 Tomiyama，Math. Scand. 100，2007](https://doi.org/10.7146/math.scand.a-15019)研究相邻维数的矩阵单调函数类之差，以截断矩问题构造多项式。[Heinävaara，2019 预印本](https://arxiv.org/abs/1906.06155)通过秩一差矩阵的预解式把固定阶单调性联系到多项式与差商。[第 5–6 页的引理 3.3 与推论 3.6](https://arxiv.org/pdf/1906.06155#page=5)直接涉及这里用到的多项式表示。基础的行列式恒等式可对照 [Tamvakis 的 Schur 多项式综述，式 (2)](https://www.math.umd.edu/~harryt/papers/schurrev.pdf#page=1)。

[本项目的有限期推导](WAVE10_HORIZONS.md)将指定贪心控制代价化成奇次幂之和，对每个给定的正严格收缩矩阵和它的有效控制方向分析二次型的正负惯性。函数不属于某一阶矩阵单调类只说明某些矩阵对发生反转，不能直接推出所有满足条件的固定系统均会发生。这里使用现有秩一表示，对特定的有限期函数族求出所有奇数阶首主子式的符号，并解释对部分观测单通道剪切流的意义。矩阵单调性、行列式公式和笛卡尔符号法则本身均有先例。

## 2026-12-19 补核｜控制代价比与比较对象

[Yu、Shi、Chung、Yue 与 Wierman，NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/155fa09596c7e18e50b58eb7e0c6ccb4-Paper.pdf)针对有扰动的在线 LQR 研究预测信息与最优累计代价、动态遗憾的关系。[Shi、Tsiamis 与 De Schutter](https://arxiv.org/abs/2301.07876)分析建模误差、终端价值误差和预测时域对滚动时域二次控制性能的影响。相关理论使用了多种参照策略，分母决定了能否比较常数。

[无控制参照下的紧界](WAVE10_RATIO.md)固定预测步数为一，假定真实投影精确已知，允许没有外力的自伴转移、正定动作代价和多个执行器。它同时改变初态、系统与计分期限求上确界，比较对象是同起点的不施加控制策略。分母不是最优累计代价。证明使用经典贴现二次型和谱分解，另以两个热衰减率逼近所得常数。所核对的文献没有直接给出这个相同比值和极端构造。该检索不排除其他领域或表述下已有等价结果。

### 受迫平衡点、经济型 MPC 与预测期

[Grüne，Automatica 2013](https://doi.org/10.1016/j.automatica.2012.12.003)在经济型 MPC 中研究了没有终端约束的性能保证。[Faulwasser 与 Zanon，IFAC-PapersOnLine 2018](https://doi.org/10.1016/j.ifacol.2018.11.009)分析了线性终端罚项和伴随变量在稳定性中的作用。[Zanon 与 Grüne，Automatica 2026](https://doi.org/10.1016/j.automatica.2026.112871)讨论了线性二次问题的终端代价设计。因此不能把末端补偿或短视规划可能次优作为新发现。[这里的构造](WAVE10_PREVIEW.md)提供了可复算的定量分界。在给定的一族恒定受驱剪切流中，改变旋转、黏性和计分期限，固定长度的滚动预测产生阶为 H 的相对代价。预测长度按 √H 放大时有显式的极限函数。定理使用真动力学、无额外末端项和不随剩余计分期缩短的精确滚动优化。H500 上对全部有限规划另行验证了单位动作约束不活跃。该规律不能移作湍流环境的调参公式。

### 共同驱动下的有限期增益

[Davies 与 Simon，2006，定理 2](https://arxiv.org/pdf/math/0603098)已给出相应上三角矩阵的余切范数。[Shi 与 Chen，Automatica 2013](https://doi.org/10.1016/j.automatica.2013.04.042)研究了有限期切换系统的诱导范数并限制最坏切换序列集合。[Goel 与 Hassibi 的竞争控制](https://arxiv.org/abs/2107.13657)与知晓未来的最优策略比较。[本研究的分母](WAVE10_DRIVEN_BOUND.md)是同一原始初态、同一输入历史下零控制的累计代价。这里应审查从轨迹上的局部条件到只转向一次的极值系统的归约，以及单频剪切流上的可实现性。不能宣称在一般切换系统上都只需一次切换。

### 从基础策略试一个动作到每次重选

[Bertsekas 2020 专著](https://web.mit.edu/dimitrib/www/Rollout_Complete%20Book.pdf#page=129)讨论有限长度模拟、截断后的终端近似、基础策略的后续代价和策略改进。把终端近似取为零并试一个动作，就是这里使用的截断比较。试一个动作和同时优化接下来 m 个动作应分开。[本项目的构造](WAVE10_ROLLOUT.md)在相同的恒定外力下令每个被检查的时间点都偏好真单步最优动作。即使检查长度为任意次线性函数，重复决策的相对代价仍可发散。完整尾代价的改进结论保持成立。该例不改变已知的策略改进条件。

### 截断比较能把代价比限制到多少

[Bhattacharya 等，CoRL 2020](https://proceedings.mlr.press/v155/bhattacharya21a.html)在有限状态、部分观测、无限期折扣的多智能体系统中组合多步搜索、基础策略的截断模拟和终端近似。[Hansson 与 Wahlberg 的 2026 年预印本 v2](https://arxiv.org/abs/2605.22965)研究有吸收终点的随机最短路，利用到达终点前的预期访问次数对误差加权。比较对象和代价结构与这里有区别。[Goel 与 Hassibi](https://arxiv.org/abs/2107.13657)的竞争控制基准是离线可知扰动的最优策略。本文用同一外力下从初态开始的零控制作分母，无折扣，逐路径比较。给定自由后继的 Lipschitz 常数和所有较短长度的累计比较，在允许非线性的类别中求精确的有限期最坏因子。

[三角矩阵的范数](https://arxiv.org/pdf/math/0603098)本身是已知结果。新增推导把任意长度检查化成较低维带权移位矩阵，处理不整除的尾段和允许正负差额的逐路径界，并用标量反射达到等号。加上全部当期裕量后，恒定受力的有界单频剪切实现了最坏增长量级。检索未足以排除与其他表述下的矩阵不等式或滚动策略性能界存在等价关系。

### 同一外力下的成本加权与逐轨百分比

[Brown 2011](https://researchonline.jcu.edu.au/53020/)直接讨论了先平均再相除和先相除再平均的区别。平均比值可能改变结论属于已有统计问题。这里把成本当作分母，构造了一类带限幅和动作费的真实单步最优控制，在同一组相位序列上精确计算三种指标及一个测试块的概率上界。[Goel 等的在线控制比较](https://proceedings.mlr.press/v211/goel23a.html)讨论与离线最优代价及策略遗憾的关系。我们比较的是同一外力下从初态开始的零输入，按给定的符号分布取平均。

[Whitt 2007，第 2.1 定理](https://arxiv.org/pdf/0712.1929)给出了多维鞅函数中心极限定理。推导中每个符号乘以常数、正弦和余弦三种权重，非共振条件使三组和的协方差趋于对角形。[Dankel 1991](https://doi.org/10.1137/0151029)研究了 Ornstein–Uhlenbeck 过程平方积分的分布。本文按自己的阻尼和起点重推了变换。[完整推导](WAVE10_PHASE_FLIPS.md)还需控制零输入累计成本的小值概率，才能从弱收敛得到平均比值收敛。检索没有证明该剪切例或极限的排他优先权。

### 满足当期裕量的重复决策

- [Kopecká 与 Paszkiewicz，Israel Journal of Mathematics 219, 271–286 (2017)](https://doi.org/10.1007/s11856-017-1480-4) 研究希尔伯特空间中重复投影的收敛问题。[原文第 4–5 页](https://arxiv.org/pdf/1508.05029#page=4)先使用平面内多次小角度投影，以很小的范数代价完成转向。本文不主张这种几何技巧的新颖性。我们的长窗口证明给出有动作费时由真最优控制实现每次转向的二次方程，还需要把转向安排在每段共同驱动的开头，保证之后每期的单动作检验仍然成立。
- [Grüne、Pannek、Seehafer 与 Worthmann](https://arxiv.org/pdf/1203.6783)在离散时间非线性系统的可控性条件下讨论无终端约束的 MPC 与变化的执行期限。我们的比较对象始终是从同一初态零控制的有限成本，比较动作之后试验双方都停控。多步最优化与重新选择一个局部可接受的动作有不同假设。
- 计算核查借鉴了[算子分裂的性能估计](https://doi.org/10.1137/19M1304854)和[线性算子插值](https://arxiv.org/abs/2302.08781)。小规模半定规划用于探索可疑等号情形。最终的有限不等式使用按时刻消去单动作比较、截断轨迹的能量约束和显式反例，有理数读者程序无需优化器。探索数值本身不作为最优性证书。

### 固定驱动和收缩系数

- [Yu 与 Bertsekas，Mathematics of Operations Research 35(2), 306–329 (2010)](https://doi.org/10.1287/moor.1100.0441) 研究投影线性方程的误差估计。[原文式 (4)](https://web.mit.edu/dimitrib/www/errbound_MOR.pdf#page=2)回顾正交投影和收缩映射的经典平方根系数。在无动作费和无约束的线性特例，串联时间上的真贪心更新恰好产生投影方程。[本文证明](WAVE10_FIXED_DRIVE.md)说明如何据此得到代价比，并给出正价格、非线性零输入演化及较弱局部条件下的精确上界。
- [Chaffey、Forni 与 Sepulchre](https://arxiv.org/abs/2103.13971)用二维几何处理增量增益与扇形条件。[Goel 与 Hassibi](https://arxiv.org/abs/2107.13657)研究相对知晓未来的离线最优控制器的竞争比。本文固定零动作作比较基准，询问只知道局部节省能够推出什么。最坏值通过一个固定频率、固定驱动和一只点探头实现。几何表示、投影收缩估计和比较代价的思想均为已有工具。

### 两条涡量轨迹之间的距离

- [Boffetta 与 Musacchio，Physics of Fluids 13, 1060 (2001)](https://doi.org/10.1063/1.1350877) 研究二维逆能量级联中的可预测性与误差增长。[Fraternale 等，Physical Review E 97, 063102 (2018)](https://doi.org/10.1103/PhysRevE.97.063102)给出剪切流扰动涡量增长的条件。有限时间的分离现象已有充分先例。
- [Morosi、Pernici 与 Pizzocchero，Hyperbolic Problems, 847–855 (2014)](https://air.unimi.it/handle/2434/252649)介绍 Euler 和 Navier–Stokes 方程近似解的后验估计，并对时间多项式给出计算机代数验证。[本文的具体检验](WAVE10_EXPANSION.md)在二维涡量范数中使用四阶多项式，给出任意常值相位、给定黏性区间和实验物理时长的显式下界。一个不满足全局假设的初态对不能代表实际闭环所遇到的状态分布。

### 两期真实代价检查与有限期最坏情形估计

- [Ryu、Taylor、Bergeling 与 Giselsson，SIAM Journal on Optimization 2020](https://doi.org/10.1137/19M1304854) 从算子插值与 Gram 矩阵出发，研究算子分裂法的最坏收缩因子。[论文 Fact 2](https://arxiv.org/pdf/1812.00146#page=5) 给出 Lipschitz 映射插值条件，使用 Kirszbraun–Valentine 延拓定理。这套工具有明确先例。
- [Couthures、Bianchin 与 Hendrickx，2026 年 10 月预印本，11 月更新](https://arxiv.org/pdf/2610.29910) 考虑给定反馈控制律、系统遭受范数有界扰动时的有限期代价。模型和真实系统的不一致进入带秩约束的半定规划。仅据预印本列示。
- [同一团队 2026 年 12 月 15 日的预印本](https://arxiv.org/pdf/2612.24277) 用线性算子插值研究有限时域 LQR，讨论状态放大、执行器振荡以及权重和规划期敏感性。他们给出与维数无关的半定规划，并由数值极端系统指导解析推导。这直接排除了将控制问题转成最坏情形半定规划本身作为论文贡献的说法。
- [本项目的比较](WAVE10_TWO_STEP.md)以同一初态始终不控为分母，要求真实访问状态上的当期和下一期停控比较成立。三个相邻自由后继之间的距离约束产生逐期四维矩阵证书。约束来自被检查的动作，允许时变外力、平面旋转和非线性自由转移。第三种比较的最优性解释限于动作段及其下一步的仿射响应。与前两篇 LQR 论文在对象、分母和局部检查条件上均有区别。

### 仿射系统的最坏情形与插值

[Bousselmi、Hendrickx 与 Glineur，SIAM Journal on Optimization 34(3), 3033–3063 (2024)](https://doi.org/10.1137/23M1575391)刻画一组输入和输出能否由同一个范数受限的线性算子连接。[预印本定理 3.1](https://arxiv.org/pdf/2302.08781#page=6)还允许给出伴随算子的输入和输出。只保留正向数据且算子范数至多为 1 时，输入的 Gram 矩阵减去输出的 Gram 矩阵必须半正定。本文[仿射证明](WAVE10_AFFINE_LIMIT.md)在每一时刻都直接使用这一必要条件。

区别在于控制比较的结构。每个零输入步骤同时作用于多条撤去不同数目动作的历史。临界尺度的能量预算使上述矩阵按时间加权后迹趋于零，第一行累积误差也趋于零。由此得到平移不变的极限内积与首个增量的等式。线性插值和半正定规划已有文献依据。本文的新结论限于这些撤控比较对应的极限与严格不等式。

## 信息更早到达，决策一定更好吗

| 论文与公开材料 | 设定及直接重合 | 对本工作的限制 |
| --- | --- | --- |
| Blackwell，[Equivalent Comparisons of Experiments](https://doi.org/10.1214/aoms/1177729032)，Annals of Mathematical Statistics 1953 | 对统计实验的信息顺序及决策风险作一般比较 | 额外外生信号可以忽略时，按相同目标重新优化不会变差。须明确区分当期目标与全程目标 |
| Wang 等，[Value of Information in Networked Control Systems Subject to Delay](https://doi.org/10.1109/CDC45484.2021.9683717)，CDC 2021，[原文](https://arxiv.org/pdf/2104.03355) | 带延迟的多回路 LQG 控制，共同考虑通信代价与控制性能，按信息价值调度传输 | 延迟与控制的关联已有定量研究。此处固定了不含通信价格的条件单步优化规则 |
| Sayin、Akyol 与 Başar，[Hierarchical Multistage Gaussian Signaling Games](https://doi.org/10.1016/j.automatica.2019.05.024)，Automatica 2019，[原文](https://arxiv.org/pdf/1609.09448) | 发送者和接收者目标不同的线性二次高斯动态博弈，通过条件估计的协方差研究信息结构，涉及通信和反馈控制 | 后验矩阵作为设计变量以及二次问题中的谱分解均有先例。在这里接收者的局部目标与评价时长不同，比较任意有限二阶矩先验下的迟早顺序 |
| Li 与 Pozzi，[Information avoidance and overvaluation](https://doi.org/10.1016/j.ress.2026.113070)，Reliability Engineering & System Safety 第 277 卷，期次为 2027 年 1 月，[原文](https://arxiv.org/pdf/2106.04984) | 设施管理的序贯决策问题，基于信念的约束使信息价值可能为负 | 负信息价值本身没有优先权主张。本项目无信念安全约束，但每一时刻的策略必须最小化当前代价 |

这些是理论推导与示例的比较，未执行上述作者的程序。另见前文 Tzoumas 等在全程 LQG 中对估计误差的矩阵加权，以及 LQGNet 在失配下的实证结果。[本项目的精确式](WAVE10_EARLIER.md)在动力学、先验和后验均正确时仍给出有正有负的方向权重。紧界比较早一期与晚一期的期望成本。分母、允许的策略、不同信息之间的顺序缺一不可。

### 读哪些未来变量

[Yao 的分布下界](https://doi.org/10.1109/SFCS.1977.24)与 [Buhrman、de Wolf 的决策树综述](https://homepages.cwi.nl/~rdewolf/publ/other/tcs.pdf)是随机询问模型的直接背景。[Krause 与 Guestrin](https://jair.org/index.php/jair/article/download/10616/25390)已经分别处理固定集合与根据读数决定下一次观察的问题。该文研究图模型上的信息价值计算，本文的有限实例以到达场对应的离散流体价差为误判权重。数值部分分别处理对手先选输入的最坏遗憾和条件生成器下的期望遗憾。[单顶点公式](WAVE10_RISK_QUERY.md)可由一个分布及若干棵只错一次的树直接推出。给定当前场仍缺未来真值的现象本身、查询模型、平均对手下界、信息价值的动态规划均有先例。不能据此申报通用决策树新算法。
