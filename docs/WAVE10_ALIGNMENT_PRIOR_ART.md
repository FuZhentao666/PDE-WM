# Wave 10　平移喷流会改变哪组传感器更有效吗

2026-12-18　[四格干预代码](../pde_wm/wave10_phase.py) · [名义几何](WAVE10_GEOMETRY.md) · [跳变过程](WAVE10_LOAD_FILTER.md) · [本页文献](wave10_alignment.bib)

**最接近的先例是周期液膜控制。** 同预算稀疏观测与执行阵列的相对平移、对齐时闭环代价最低、错位后代价出现峰值，都已见于正式论文。另一支工作已经联合设计传感、执行和常矩阵增益来抵消部分随机扰动。只把“错位损失”改述为“移动执行器使传感器排序反转”，新颖性仍很弱。

可检验的具体问题是，**能否只从喷流形状和已知外力波数预先指出有用的相位分量，再用同一条未知跳变路径、相同初场与噪声，在两个喷流位置检验两组等预算涡量点阵的闭环排序是否交叉**。还须分辨哪部分差距来自更有用的观测，哪部分来自失配时解码器自动减小输出。本页只审查设计与先例，不报告实验结果。

## 1　已有工作把问题推进到哪里

| 最接近的原文 | 已经做过的干预与结果 | 对本项目的限制 |
|---|---|---|
| **Holroyd、Cimpeanu、Gomes**，[Proc. R. Soc. A 481，20250539，2025](https://doi.org/10.1098/rspa.2025.0539)，[正式版 §4(d)、图 16](https://wrap.warwick.ac.uk/id/eprint/195160/1/maths-041225-wrap-holroyd_rspa_2025.pdf#page=19) | 周期液膜，6 个执行器和 6 个观测点。相对位移扫过一个阵列间距，比较多个雷诺数下相对零位移的代价。对齐处最低，小幅上游偏移 $\delta\approx1$ 处有峰，一段下游偏移仍近最优。非线性估计器结合 LQR，设计所用线性化方程见式 4.9 | **最高风险。** 已有同预算相对错位的闭环代价曲线。这里的对齐是位置重合，Wave 10 则是两个不同形状、不同数量的阵列在指定外力波数上相位匹配。引用期刊图 16，早期[预印本图 14](https://arxiv.org/pdf/2506.16987v1#page=17)的比较对象不同 |
| **Cimpeanu、Gomes、Papageorgiou**，[Nonlinear Dynamics 104，267–287，2021，式 14、图 6](https://link.springer.com/article/10.1007/s11071-021-06287-5#Fig6) | 用 $f=-\alpha\sum_j\delta(x-x_j)[h(x_j-\phi,t)-1]$。在直接数值模拟中固定 5 对、$\alpha=0.7$ 改位移，也固定 $\phi=4$ 改增益。图 6 附近有线性预测会稳定、实际到达非均匀形状的例子 | 固定通道数、固定增益、改变相对位置并核验非线性闭环已有直接先例。局部几何或线性预测不能替代真实积分 |
| **Thompson 等**，[Phys. Fluids 28，012107，2016](https://doi.org/10.1063/1.4938761)，[式 50–52、57–60、图 10](https://www.ma.imperial.ac.uk/~pavl/Stabilising_falling_liquid_film_flows_using_feedback_control.pdf#page=18) | 分布控制中平移把增益变成 $\alpha e^{-ik\xi}$。局部阵列满足 $x_m=mL/M,\ x_p=pL/P-\xi$，$M=P=3,5,7,9$，每对用 $b_m=-\alpha y_m$。稳定所需增益在适度上游偏移附近较小 | 这里以线性稳定区为判据，提前感知可能有利。与 Holroyd 等合读可见，零偏移不具普遍最优性 |
| **Herrmann 等**，[JFM 971，A27，2023](https://doi.org/10.1017/jfm.2023.680)，[§3.5、式 3.7–3.8、图 4](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/interpolatory-input-and-output-projections-for-flow-control/2FD5F2819204412423F37B9858EC5BF4) | 在线性 Ginzburg–Landau 中同时设计 $B,C,K$，直接测扰动 $y=Cw$，取 $u=-Ky$，剩余扰动 $(I-BKC)w$。局部方案采用 10 个高斯传感器和 10 个高斯执行器，$C=B^\top,\ K=(B^\top B)^{-1}$ | **最接近的静态抵消。** 稀疏观测、低维投影与常增益联合设计已有实例。Wave 10 观测的是受控场，须从上一转移提取负荷线索。名义读出含动作罚，喷流不能逐点消掉全部强迫 |

**作者代码核查。** [Holroyd 等的阵列初始化](https://github.com/OaHolroyd/falling-film-control/blob/f66b415ca303cbe7ef7b0f1843a861c2b6139499/src/control-core.h#L133-L153)将执行器定在 $(i+1/2)L/M$，观测点设为 $(i+1/2)L/P-\mathrm{DEL}$ 并周期回绕。这里核实的是单个相对偏移参数。[Herrmann 等的脚本](https://github.com/ben-herrmann/Interpolatory-input-and-output-projections/blob/931198d7fd25e1423fa80ff738885978f7d4edd0/section%204/scritps/cgl_feedforward.m#L33-L57)从扰动矩阵本身构造三种投影，[绘图段](https://github.com/ben-herrmann/Interpolatory-input-and-output-projections/blob/931198d7fd25e1423fa80ff738885978f7d4edd0/section%204/scritps/cgl_feedforward.m#L128-L150)用线性响应之差得到残余。两者均为静态阅读，未复现数值或假定公开版本与论文全部运行完全一致。

## 2　另外几类直接限制

| 问题 | 原文依据与适用边界 |
|---|---|
| 上游预告和相消 | Sturzebecher 与 Nitsche，[Int. J. Heat Fluid Flow 24，572–583，2003](https://doi.org/10.1016/S0142-727X%2803%2900051-1)，出版页摘要与引言已描述翼面多通道传感及反相波叠加。Guseva 与 Jiménez，[JFM 935，A35，2022，式 2.2–2.3、图 3](https://doi.org/10.1017/jfm.2022.34)，在壁面平行周期的通道以 $\hat v_w=-A_0e^{-ik_xx_0}\hat v(y_d)$ 实现统一空间平移，发现部分偏移使阻力急增。完整检测面的模态平移保留两个正交相位，稀疏点阵可能只测到其中一个。空间预告也无法透露尚未注入的独立跳变 |
| 流动反馈的共同选址 | Jin、Illingworth、Sandberg，[JFM 932，A2，2022](https://doi.org/10.1017/jfm.2021.948)，[作者稿 §3.2](https://arxiv.org/pdf/2103.16802v1#page=6)，在线性圆柱尾流中比较同位、上游执行下游观测、联合最优及分开选址，涉及传播延迟。Veldman 等，[IEEE Control Systems Letters 4，193–198，2020](https://doi.org/10.1109/LCSYS.2019.2921623)，[引理 1–2、图 2–3](https://ris.utwente.nl/ws/portalfiles/portal/132950886/08733126.pdf#page=3)，在无限域平流扩散问题用执行器、传感器、扰动与目标四点间距离给出高低增益下的相消条件。两者均直接限制“传感器价值依赖执行器位置”的概括 |
| LQG 协同设计 | Huang 等，[IEEE TAC 67，398–405，2022](https://doi.org/10.1109/TAC.2021.3055194)，[作者机构摘要](https://researchportal.hkust.edu.hk/en/publications/joint-sensor-and-actuator-placement-for-infinite-horizon-lqg-cont/)已明确用无限时域代价联合选择传感器与执行器子集。Yang 等，[2025 预印本，式 10–11、问题 P0](https://arxiv.org/pdf/2504.18731v1#page=3)，连续时间 LQG 成本含 $\operatorname{tr}(X P B R^{-1}B^\top P)$，估计误差协方差 $X$ 受 $C$ 影响，反馈 Riccati 解 $P$ 受 $B$ 影响。分离原理并不使选址目标可加分离 |
| 模态节点与相位旋转 | Seto，[J. Acoust. Soc. Jpn. (E) 12，263–272，1991](https://doi.org/10.1250/ast.12.263)，[§3、图 5](https://www.jstage.jst.go.jp/article/ast1980/12/6/12_6_263/_pdf#page=4)，已区分振型节点导致的不可见和不可控。Berdeu 等，[A&A 687，A157，2024](https://doi.org/10.1051/0004-6361/202449311)，[作者稿式 19–21](https://arxiv.org/pdf/2407.07423v1#page=7)，把变形镜与波前传感器横向错位写成角度 $2\pi k^\top\delta$ 的正余弦耦合。该光学校准工作覆盖旋转代数。单频节点不能证明混合涡量历史永久无信息 |
| 扣除已知动作和沿用过去的扰动 | Martini 等，[JFM 937，A19，2022](https://doi.org/10.1017/jfm.2022.102)，[作者稿式 25 后](https://arxiv.org/pdf/2201.00361#page=8)，用执行器脉冲响应从观测扣除已知历史动作贡献，再设计因果控制核。Roy、Lee、Baldi，[IEEE TCST 29，420–427，2021](https://doi.org/10.1109/TCST.2020.2969129)，[式 5–6](https://pure.tudelft.nl/ws/portalfiles/portal/86401480/TDC_new_bound_TCST_Brief_FIN.pdf#page=2)，重述延时估计 $\hat N(t)\simeq\tau(t-L)-\bar M\ddot q(t-L)$ 并讨论误差风险。前者是线性卷积，后者是机械系统的总未知项。两者均不能替这里的单增量近似给出无偏性或闭环稳定保证 |

## 3　用什么证据区分已有的平移效应

令 $g,j\in\{0,4\}$ 分别为传感器和喷流沿两轴同时移动的格数。$k=4$，每轴波长 16 格。$E_g$ 为 [measured_components](../pde_wm/wave10_phase.py) 的两行，$M_j$ 为平移后的[负荷矩阵](../pde_wm/wave10/forcing.py)。写 $R(s)$ 为两块相同的二维旋转，角度 $2\pi ks/64$。按仓库正负号，理想网格上有

$$
E_g=E_0R(g),\qquad M_j=R(-j)M_0,\qquad E_gM_j=E_0R(g-j)M_0.
$$

第一式来自点采样。第二式利用内积等式，将喷流的平移换成强迫基的反向平移，喷流间内积不变。故两个对角位置 $(0,0),(4,4)$ 读出相同，另两格分别读出原正弦行及其相反数。原正弦耦合很小但非零。[几何分析 §4](WAVE10_GEOMETRY.md) 的 99.984% 与 0.016% 仅指纯外力、无噪、同一时刻的 $H$ 加权解释比例。Turb 与 Jets 的喷流几何相同。

**先排除一个平凡解释。** 令 $J_{gj}$ 表示给定策略在四格中各自的期望累计代价。若它只依赖相对偏移，即 $J_{gj}=F(g-j)$，且 $F(0)<\min(F(-4),F(4))$，那么排序交叉已是代数结果。周期域、平移等变动力学、平移不变初场与强迫分布、随布局一致变换的控制器都支持这种情形。各格共用同一条未平移的样本路径时，不能要求逐轨迹对角代价相等。一个非零交互项仍可能对应两列同序。以低代价为优，应分别检验

$$
J_{40}-J_{00}>0,\qquad J_{04}-J_{44}>0.
$$

[各对照](../pde_wm/wave10_phase.py)的含义决定了能走多远。

- `inverse` 以 $E_gM_j$ 读出，错位时矩阵的 Frobenius 范数不到对齐时的 3%，实际动作幅度仍取决于输入。`shared` 共用原始读出，仍按各格修正已执行动作。`frozen` 固定原始布局训练的滤波器权重，替换动作响应。若只有 `inverse` 交叉，优先报告几何适配策略的差异。其他两种也交叉才更能支持独立于主动缩幅的布局效应，仍须并报动作幅度、饱和、动作罚、场代价与全程零动作基准。
- `raw` 只取消上一动作的名义扣除。`lag` 用真实上一拍的**可测相位分量配原始读出**，在错位格并未使用对应的完整真负荷。`oracle` 用本拍完整真负荷。后两者含特权信息，都不能作为可部署策略或非线性最优控制上界。

## 4　单个增量能否代表当前负荷

以下是针对本设计的二阶矩推导，沿用[跳变分布与更新概率](WAVE10_LOAD_FILTER.md)。在理想化观测模型中，输入只含纯外力增量和相邻独立帧的测量噪声差，即 $d_t=y_t-y_{t-1}-C_gU_j^\top a_{t-1}=Z E_g b_{t-1}+\nu_t$，$\operatorname{Cov}(\nu_t)=2\sigma^2 I$。$Z$ 含点阵符号和两轴权重，$b_t$ 为四相位系数，$v=\mathbb E[A^2]/2$。忽略限幅，`inverse` 的读出为

$$
q_t=(E_g M_j)^\top (Z^\top Z+2\sigma^2 I/v)^{-1}Z^\top d_t,\qquad t\ge1.
$$

它是上一拍 $M_j^\top b_{t-1}$ 在单个 $d_t$ 上的最佳线性估计。对事先固定的 $t$，令 $p_t$ 为此时发生跳变的边际概率，$\mu=\mathbb E A,\ q_2=\mathbb E[A^2],\ \chi=\mathbb E[\cos\Delta\phi]$。本生成器有 $\mu=1.05,\ q_2=(0.8^2+0.8\cdot1.3+1.3^2)/3,\ \chi=-\sin(0.4\pi)/(0.4\pi)$。不跳时系数不变，跳时新旧振幅独立且相位增量的正弦均值为零，故

$$
\mathbb E[b_tb_{t-1}^\top]=v\gamma_t I,\quad
\gamma_t=1-p_t+p_t\,\mu^2\chi/q_2.
$$

与 $d_t$ 的互协方差也缩放同一倍，当前负荷的最佳单增量线性估计因此为 $\gamma_t q_t$。若仍直接执行 $-q_t$，对[无约束负荷代理](WAVE10_GEOMETRY.md)完成平方，相对零动作的期望节省为 $(2\gamma_t-1)\mathbb E\|q_t\|_H^2$。仅对跳变帧取期望时 $\gamma=\mu^2\chi/q_2\approx-0.74279$，沿用上一拍会使非零读出的代理表现恶化。

- **有限时域。** 500 次决策中首帧无增量、动作零。令 $w_0=1$，其余项初值为零。按 $j$ 递增把 $w_j/6$ 分给各个 $w_{j+d}$，首段 $d=7,\ldots,12$，以后 $d=9,\ldots,14$，只保留 $j+d<500$。则 $t\ge1$ 时 $p_t=w_t$。其余 499 帧共用一个标量时，$\bar p=\mathbb E N_{\rm jump}/499\approx43.11972/499$，$\bar\gamma\approx0.849402$。
- **平稳极限。** 按长期更新率，$p_\infty=1/11.5$，$\gamma_\infty\approx0.848453$。两者均是单增量回归系数，不使用当前跳变标记。知道历史段龄、带记忆的估计或利用非线性条件均值会改变问题。

真实 $d_t$ 还含平流、耗散和未完全扣除的控制效应。该推导不能预测闭环节省比例，也不说明控制器已经使用 $\gamma_t$。只在名义模型下，时间相关性与相位几何能如此分开。

**检索范围。** 本页按阵列偏移、周期液膜、通道反向控制、对流消波、联合选址、模态节点、扰动补偿与传感执行错位查阅原文和上述两套作者实现。Huang 等仅据机构摘要，翼面反相波仅据出版页可核正文片段。所列先例没有在同一实验中同时给出本页的喷流几何预测、跳变增量对照与逐路径四格成本。此有限核查不支持“首次”主张。更广的未知输入恢复和目标导向传感文献见[前次审查](WAVE10_MECHANISM_PRIOR_ART.md)。
