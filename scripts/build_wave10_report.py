"""Generate the Wave 10 research report from the checked publication tables."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_wave10_evidence import TASKS, ENVS, HEADS, read, rows, single, require

from scripts.wave10_report_format import NAMES, NA, fmt, ci, table, point, lookup
from scripts import wave10_report_followups as followups
from scripts import wave10_report_risk as risk


def historical(a):
    g=rows(a/"evidence/legacy.csv")
    data=[]
    for e,s,name in TASKS:
        for m in ("ph","gru","linear"):
            u,v=(single(g,env=e,schedule=s,model=m,source=t) for t in ("archive","cpu"))
            data.append((name+" · "+NAMES[m],ci(u,"gain"),u["invalid"]+"/"+u["n"],
                         ci(v,"gain"),v["invalid"]+"/"+v["n"],v["invalid_control"],v["invalid_denominators"]))
    e9=rows(a/"evidence/e9.csv")
    old=[(NAMES[r["env"]],"原始" if r["model"]=="res_ph_cayley" else "固定",
          fmt(r["relative_l2"],4),ci(r,"id_gain",3),ci(r,"ood_gain",3),
          fmt(r["id_negative"],2,100)) for r in e9]
    return f"""## 1　对 Wave-9 复审的回应

[复算报告](wave9_corrected_analysis_report.md)覆盖 420 份 JSON、6,197 个逐轨收益向量、1,342 个统计组和 819 项配对差。[协议核对](wave9_protocol_audit.md)区分可修正的统计问题与无法恢复的实验条件。[未舍入数据](wave9_statistical_audit.json)保留每个对照的有效范围。历史文件保持原样。

{table(["争议","核查、修正与结论"],[
("E13 重复","KS d32 有七条重复。去重后点估计不变，训练种子的离散度恢复。"),
("异常值被过滤","KS d128 未饱和 Free 的 OOD 收益有非有限值。撤回 52.66% 的整组均值。"),
("H500 口径","逐条核对分子和分母，保留非有限比例。缺少逐时模块记录时，只报告可核实的总量。"),
("物理时间错位","新评测将决策前估计配对当前场，将预测配对下一场，并在推进后收取场代价。历史缺失状态无法追补。"),
("E5 迁移","把 DMDc 改列为系统辨识重拟合，和冻结权重迁移、全量重训分别比较。"),
("E6 Oracle","使用与部署方法相同的四个时间段。特权状态、真实外力、真实求解器和未来动作只用于诊断。"),
("E7 布局","历史观测算子、残差统计和噪声不一致，撤回因果解读。新实验记录阵列、响应矩阵、掩码和噪声身份。"),
("随机 POD","历史基底无法全部核实。新匹配组按数据集缓存同一锚点，历史 DMDc 的独立秩与辨识设定另列。"),
("训练标签共享轨迹","标签和轨迹交叉重采样，独立数据集另作一层。固定基线每数据集只拟合一次。"),
("其他偏差","旧 E12 只能解释固定输入的微基准。与测试重合的审计样本及已知数据种子 202709 只供开发。")])}

短时 ID 的 pH 相对 Linear 差值在 Turb 为 0.714 [0.309, 1.115] 个百分点，在 Jets 为 0.206 [−0.019, 0.426]。Jets 的配对绝对节省为 0.064 [0.004, 0.124]。两种估计给初态的权重不同。由此不能把局部正向证据推广到任意时域或基线。

### 原始长时结果与独立重跑

下表是 H500 逐轨平均收益 % 及点态 95% 区间。无效指一侧代价非有限或零参考不可用。末两列可能重叠。每个训练标签共享 32 个初态。历史加速器权重未能恢复，CPU 用原配方新生成数据和权重。两列来自不同运行，不能对两列作配对显著性推断。

{table(["条件","历史收益","无效","CPU 重跑","无效","被控无效","零参考无效"],data)}

[逐组成本与报警](wave10_archive/evidence/legacy.csv)还列出原始成本、零参考、尾部、首次事件和不利率。历史汇总报警率没有逐轨标记时，区间留空。CPU 两套评估代码在相同新检查点的 3,360 项端点核对中，3,026 项有限值匹配、333 项同为 NaN、一项由无穷值转为缺失。KS 和 Turb 多跳变的 pH 亏损方向复现，大小对重训敏感。Turb 漂移重跑的未控路径也会失效，无法把历史均值当作这个新样本的结果。

### E9 的旧反转

{table(["任务","过滤","后验相对 L2","ID 收益 %","OOD 收益 %","ID 负收益 %"],old)}

[旧 E9](wave10_archive/evidence/e9.csv)分别训练两种模型，重建和控制使用的轨迹分布也不同。Turb 中重建误差增加的同时控制改善。Jets 与 KS 并不支持相同的短时结论。冻结预测器的结果见第 5 节。"""


def mechanism(a):
    filters=rows(a/"evidence/frozen.csv")
    panel=[]
    for h in ("20","100","500"):
        for e in ENVS:
            z=single(filters,env=e,model="ph",horizon=h)
            panel.append((NAMES[e],h,fmt(z["adaptive_gain_pct"]),fmt(z["fixed_gain_pct"]),
                          ci(z,"delta_gain_pp"),z["adaptive_n_nonfinite"]+" / "+z["fixed_n_nonfinite"],
                          z["adaptive_n_physical"]+" / "+z["fixed_n_physical"]))
    d=read(a/"decision/summary.json")["cross_dataset"]
    decisions=[]
    for env in ENVS:
        q,=[v for v in d if v["configuration"]["env"]==env]
        require(q["configuration"]["span"]==100 and q["configuration"]["reference"]=="zero",
                "Decision panel switched")
        z=q["contrasts"]
        def contrast(k):
            item=z["ph/fixed vs ph/adaptive "+k]
            return ci(dict(x=item["estimate"],x_lo=(item["ci95"] or [None,None])[0],
                           x_hi=(item["ci95"] or [None,None])[1]),"x",3)
        decisions.append((NAMES[env],contrast("rel_l2"),contrast("control_error"),contrast("own_gain"),
                          contrast("regret_pct_zero"),contrast("random_regret_pct_zero")))
    budget=rows(a/"planners/budget_paths.csv")
    budget_rows=[]
    for env in ENVS:
        for model in HEADS:
            curve=[single(budget,env=env,model=model,suite="screen500",steps=str(i))
                   for i in (1,2,5,6,10,20,40)]
            def value(r):
                return fmt(r["gain_pct"]) if r["gain_pct"] else f"缺 {r['n_nonfinite']}"
            budget_rows.append((NAMES[env]+" · "+NAMES[model],*(value(r) for r in curve)))
    return f"""## 5　失效发生在哪里

数值非有限、经验物理报警、潜变量报警与收益为负回答四个不同的问题。物理报警包括场或累计代价非有限，或场能量超过初始能量与 1 中较大者的 100 倍。潜变量阈值依控制器的可监测量定义。没有报警只说明未越过这些阈值。控制收益还依赖每一步积累的代价，以及未控参考是否有效。

![五个条件的生存率和累计收益](wave10_figures/e4_survival.png)

**Jets 最早的异常。** 在新 CPU 权重上，多跳变和漂移两组各有 96 次 pH 闭环。首次数值事件的中位步分别为 182 和 194。最早落在求解器的有 78 和 86 条，落在累计物理代价的有 13 和 9 条，落在预测的有 5 和 1 条。预测先报错的样本也要保留。对已执行的有限指令前缀，细化两倍或四倍后重放都消除了两组中的非有限事件。在线重新估计和规划会改变后续动作，仍有大量失败。[逐步归因](../docs/WAVE10_FAILURE_DIAGNOSIS.md)及[数值步长核对](../docs/WAVE10_TIME_DISCRETIZATION.md)给出同状态干预、条件样本与不同算术的结果。

**KS 持续高代价。** 三个 pH 训练标签平均动作分量饱和率约 71.8%，未检测到数值事件。种子 42 的四分之一执行幅度使收益转正，积分步长缩到四分之一仍有损失。两项干预分别改变了反馈和求解器。由单个训练结果不能推出普适的最优幅度。[保留控制读出、改变补空间的干预](../docs/WAVE10_KS_COMPLEMENT.md)进一步区分读出和后续规划的作用。

**Turb 的信息和时域。** 新 CPU 多跳变实验中，pH 的三个训练结果均亏损。种子 42 以特权真状态的投影初始化规划后收益转正，单独缩幅未实现同样的恢复。[代表性轨迹](wave10_figures/e4_examples.png)、[频谱与功率分解](../docs/WAVE10_FLUX.md)、[撤除反馈](wave10_archive/withdrawal)分别记录状态演变、同状态一步节省和后续历史效应。局部有利的动作可能把系统带到未来代价更高的区域。

### 冻结预测器，更换同化

开发数据为 42 和 202709。各三次训练共享每套 64 条路径。下表对同一 pH 检查点使用六步优化，末两列按自适应、固定的顺序列出计数，分母各为 384。三行时域重用相同运行。差值按固定减自适应计算。

{table(["任务","H","自适应 %","固定 %","配对差 pp","无效","物理报警"],panel)}

[全部 36 个对照](wave10_archive/evidence/frozen.csv)还包括 Linear、Free 和 GRU。短期在 Turb 有利的增益替换，在 Jets 和 KS 上不利。到 H500，Turb 和 KS 的 pH 差值区间均跨零，Jets 两侧的收益均不完整。

### 在相同状态上评分

按早期、中期、晚期和观测中断四段等权。下表采用 H100 零策略历史，固定减自适应。场误差和控制方向误差越小越好。自有计划收益按各自的六步方案在真实求解器上衡量。遗憾按所选与最优候选的真实代价差除以同状态的零计划代价，再乘 100。排名、梯度方向、选中动作、分时段与掩码对照见[候选诊断](wave10_archive/decision/results.md)。

{table(["任务","相对 L2 差","控制方向误差差","自有计划收益差","全池遗憾差","随机子集遗憾差"],decisions)}

全候选池包含优化中的动作、零动作、随机动作、模型提案与局部扰动。真实代价一项无效就不能确定该状态的最优候选。三组均有缺失。缩小候选池会改变最优参照，只作敏感性检查。Turb 固定滤波的同状态重建更差，其自有计划收益差区间跨零。早期闭环改善不能由这个条件下的六步计划质量单独解释。

### 优化预算与保守规划

单一开发数据、单个拟合和 16 条路径的 H500 筛选。列是梯度更新次数，表内为相对零控制的收益 %，缺后为无效条数。

{table(["系统与模型","1","2","5","6","10","20","40"],budget_rows)}

Turb 的 pH 在两端预算下，平均预测代价从 2.408 降至 2.262，实际首步代价从 14.10 升至 15.07。KS 的收益方向相反。独立预算还改变学习率和访问的状态，不能据此断言在每个固定状态上发生优化器利用误差。[同一优化路径](wave10_archive/decision/optimizer_paths.svg)和[重新闭环的各预算](wave10_archive/planners/budget_paths.csv)分别记录两个问题。规划器附加动作费、平滑项、信赖域、协方差惩罚、锚点混合和经典回退均在四类动力学上筛选。最终评测始终按原目标付费。[配对效应](wave10_archive/planners/pairs.csv)和[交互项](wave10_archive/planners/interactions.csv)防止把通用规划改进计入结构贡献。"""


def completed_inventory(root,design):
    release=read(root/"wave10_manifest.json")
    require("integrated" in release and release["integrated"]["complete"],"Missing integrated release")
    ledger=release["integrated"]
    technical=root/"wave10_archive/checks/summary.json"
    require(technical.is_file() and "technical" in release and release["technical"]==read(technical)
            and release["technical"]["complete"] and (root/"wave10_archive/field_case/validation.json").is_file(),
            "Missing integrated technical checks")
    extra=ledger["follow_up"]["veto"]
    shear=ledger["follow_up"]["shear"]
    margin=ledger["follow_up"]["margin"]
    charge=ledger["follow_up"]["charge"]
    jets=ledger["follow_up"]["jets_precision"]
    native=ledger["follow_up"]["cg_veto"]
    require(release["jobs"]==32642 and ledger["complete"] and ledger["jobs"]==40112 and
            extra["jobs"]==192 and shear["jobs"]==24 and ledger["total_including_follow_up"]==41928 and
            native["jobs"]==576 and native["assigned_resets"]==24576 and native["reused_fit_groups"]==96 and
            native["prior_f32_matches"]==2 and native["prior_f64_matches"]==0 and
            native["directional_tests"]==0 and native["historically_disjoint"] is False and
            jets["jobs"]==640 and jets["fresh_starts"]==81920 and jets["independent_blocks"]==320 and
            jets["upper_limits"]==1 and jets["directional_tests"]==0 and
            charge["jobs"]==192 and charge["fresh_starts"]==1024 and charge["primary_fits"]==64 and
            charge["directional_tests"]==0 and
            margin["jobs"]==margin["veto_parents"]==192 and margin["directional_tests"]==0 and
            margin["primary_fits"]==64 and margin["reused_starts"]==1024 and
            shear["directional_tests"]==0 and shear["paired_noise_histories"]==32 and
            ledger["unfinished_supplements"]==0 and extra["directional_tests"]==0,"Incomplete release")
    panels=[
        ("历史与核心",release["jobs"],"早期开发、外部确认、内部交叉 22,187 与独立复核 3,520 等"),
        ("[后续 · veto](wave10_archive/veto/manifest.json)",extra["jobs"],"另外锁定。4,096 个新初态、三套离散化、五个提案源"),
        ("[后续 · shear](wave10_archive/shear/manifest.json)",shear["jobs"],"另行锁定。背景方向、三种初相位、32 条共用测量噪声序列"),
        ("[后续 · margin](wave10_archive/margin/manifest.json)",margin["jobs"],"复用否决实验中预定的 1,024 个初态，改变局部阈值和预见期"),
        ("[后续 · charge](wave10_archive/charge/manifest.json)",charge["jobs"],"新抽 1,024 个初态，两期、四期逐项或累计检验"),
        ("[后续 · Jets](wave10_archive/jets_precision/manifest.json)",jets["jobs"],"320 个新数据块，每块重新拟合四个策略并与零控制配对"),
        ("[后续 · ControlGym](wave10_archive/cg_veto/manifest.json)",native["jobs"],"外部原生计费与项目计费，沿用 96 组拟合，KS 含两处单精度历史重复")]
    for k,u in ledger["additional_manifests"].items():
        require(read(root/u["manifest"])["jobs"]==u["jobs"],"Mismatched study inventory")
        panels.insert(-6,(f"[{k}]({u['manifest']})",u["jobs"],design[k]))
    require(sum(v for _,v,_ in panels)==41928 and len(panels)==22,"Wrong experiment inventory")
    return release,ledger,extra,shear,margin,charge,jets,panels


def setup(root,partial=False):
    design={
        "phase":"传感器平移、执行器平移和固定校准",
        "return":"上一动作反馈、方向、时间步与重拟合",
        "failure":"积分步长、同动作回放和在线闭环",
        "poles":"反馈特征根与等幅方向干预",
        "substeps":"精度、离散化和自适应时钟",
        "flux":"外力、控制、黏性和预算闭合",
        "cg_blocks":"三个外部系统各 32 个独立块",
        "crossflow":"跨流场校准与移植",
        "kernel":"保持读出的补空间干预",
        "ridge":"辨识正则化、规划器和传播解耦",
        "ks_blocks":"KS 的独立重训、规划与导数",
        "ks_analytic":"固定物理解析基线，开发和独立分开",
        "signed_replay":"固定动作与反号动作、错配动作和中点",
        "persistence":"原始 Jets、相位和幅度的四组干预",
        "resolution":"开放环谱截断与物理时钟"}
    if partial:
        return provisional(root,design)+common_design()
    release,ledger,extra,shear,margin,charge,jets,panels=completed_inventory(root,design)
    return f"""## 2　实验口径和实际完成情况

[执行计划](../docs/WAVE10_EXECUTION_PLAN.md)记录了问题、数据边界及查看主结果前的报告决定。[主清单](wave10_manifest.json)与[历史配方](wave10_archive/planning)可以交叉核对。原清单有 40,112 项，其中 CPU 30,509 项、加速器 9,603 项。后续特权干预 192 项、受迫剪切流 24 项、局部阈值与预见期 192 项、逐项与累计检查 192 项、Jets 新数据准备和重训评测 640 项、外部同状态动作检查 576 项，合计 **41,928 项**。计数包括数据、拟合、共享输入和评测。一次任务可以包含多个策略。追加的同轨迹诊断不算新样本。

{table(["归档","任务数","用途"],panels)}

原清单有 {ledger['previous_attempts']} 次前序尝试，涉及 {ledger['jobs_retried']} 个任务。后续研究有 {sum(v['previous_attempts'] for v in ledger['follow_up'].values())} 次前序尝试。原清单可计时进程累计 CPU {fmt(ledger['process_hours']['cpu'],1)} 小时、GPU {fmt(ledger['process_hours']['cuda'],1)} 小时，另有 {ledger['untimed_jobs']} 项缺时长。Jets 新组单计 CPU {fmt(jets['process_hours']['cpu'],1)} 小时、GPU {fmt(jets['process_hours']['cuda'],1)} 小时。外部动作检查单计 CPU {fmt(ledger['follow_up']['cg_veto']['process_hours'],1)} 小时。其余追加干预计 GPU {fmt(extra['process_hours']+shear['process_hours']+margin['process_hours']+charge['process_hours'],1)} 进程小时。并行进程时间相加会重复统计墙钟时间。任务正常退出与每条轨迹都有效是两项独立要求。"""+common_design()


def provisional(root,design):
    release=read(root/"wave10_manifest.json")
    require(release["jobs"]==32642 and release["status"]=="final" and not release["failed"],"Check core release")
    entries=[["[核心](wave10_manifest.json)",32642,"核心研究含内部交叉 22,187 项及独立复核 3,520 项等"]]
    for k in (*design,"veto","shear","margin","charge","jets_precision","cg_veto"):
        p=root/"wave10_archive"/k/("step_manifest.json" if k=="failure" else "manifest.json")
        if not p.is_file():
            continue
        desc={**design,"veto":"逐步特权否决诊断","shear":"受迫剪切流旋转实验","margin":"局部阈值与预见期","charge":"逐项与累计检查","jets_precision":"Jets 独立风险测量","cg_veto":"外部同状态动作检查"}[k]
        n=read(p)["lock"]["jobs"] if k=="jets_precision" else read(p)["jobs"]
        if k=="return" and n<392:
            desc="仅发布先导，独立阶段未纳入"
        entries.append([f"[{k}]({p.relative_to(root).as_posix()})",n,desc])
    return f"""## 2　实验口径和实际完成情况

[执行计划](../docs/WAVE10_EXECUTION_PLAN.md)保留了数据边界及报告选择。当前可读取的清单共列 **{sum(v for _,v,_ in entries):,} 项**。计数包括训练、评测和共享输入。尚未发布的运行不计入此数。完整总清单以各批次结束后的报告为准。

{table(["已发布清单","任务数","用途"],entries)}"""


def common_design():
    return """

### 训练、校准与测试的边界

- 开发使用试验初态和既有标签，含已知种子 42、202709。已查看的结果可用于提出问题、选择超参数与压力条件。此前的独立组不能因后续探索而重新解释为新盲测。研究团队有机器权限，公开锁定不等于第三方托管。
- [内部主实验](../docs/WAVE10_INTERNAL_PREREGISTRATION.md)将 310017、310019、310031、310043、310049 五份新数据与 211、223、227、229、233、239、241、251 八个训练标签交叉。每份数据下 256 个共享测试初态。每任务每个随机主方法有 40 次拟合、1,280 个不同初态和 10,240 个拟合与初态的组合。固定基线每数据集只拟合一次。次要缩减组用前三份数据和前五个标签。
- 独立复核另取 32 个数据与训练对。第 j 块的数据种子为 511013 + 137j，训练标签为 601 + 2j，j 从 0 到 31。每块 256 个测试初态。不同方法在块内共用外力、噪声和初值。复用训练集的后续实验仅增加新的条件，不能增加原实验的独立块数。
- 原始 KS、Jets 多跳变和 Turb 多跳变使用默认观测，控制周期分别为 0.2、0.05、0.1。KS 用 8 个测点，两个二维任务分别用 36、16 个。执行控制和零控制各自发展，进入不同状态后观测也会不同。冻结策略、重新辨识、重新训练、有额外信息的诊断分别汇报。
- 内部代价是下一时刻场平方均值和动作平方均值的 0.01 倍之和。二维场项再乘 0.5。累计 500 期，不折扣。逐轨收益为 100 × (J₀ − J) / J₀，要求有限正的 J₀ 和有限 J。原生 ControlGym 单列。不同任务之间不平均收益。

### 估计和检验

交叉区间采用 20,000 次配对重采样，种子 20261217。分开重抽数据和共享训练标签，在每份抽到的数据中联合抽初态，始终保持方法配对。独立复核只重抽整块。以下区间默认是点态 95% 描述区间。主表另给 12 项较宽的分位区间。五份数据难以准确刻画极端分位数，附表保留逐数据集与留一结果。

Worst10 取最差的向上取整 10% 初态。CVaR10 按边界初态的分数权重精确取最低 10%。先在规定的初态组内算尾部再平均。缺失无条件量用“—”表示，负收益或无效的联合比例保留全部分母。只有比较所需的所有路径都有效且无指定报警、块均值差严格为正，才计一次合格胜出。平局和异常都计为未胜出。正式检验针对整块成功概率超过一半。该检验与总体平均收益是不同问题。"""


def inputs(a):
    d=a/"evidence"
    ref=rows(d/"input_digests.csv")
    replay,avx,win,precision=[read(d/("input_"+s+".json")) for s in ("replay","avx2","windows","precision")]
    checks={f"{r['env']}_{r['dataset']}":dict(changed=[],receipt=r["reference"]) for r in ref}
    count=lambda k:sum(int(r[k]) for r in ref)
    require(len(checks)==len(ref)==replay["regenerated"]==111 and len({r["input_id"] for r in ref})==111 and
            replay["complete"] is True and replay["matched"] is True and replay["checks"]==checks and
            (count("splits"),count("starts"),count("panels"))==(518,119584,327),"Incomplete primary input replay")
    for env in ("ks","jets","turb"):
        subset=[r for r in ref if r["env"]==env]
        require(len(subset)==37 and sum(int(r["starts"]) for r in subset)==replay["starts"][env],
                "Wrong task coverage")
    key="ks_310017"
    require(avx["cpu"]=="AVX2" and avx["checks"]=={key:checks[key]} and avx["matched"] is True and
            win["matched"] is False and win["starts"]==avx["starts"]==dict(ks=944,jets=0,turb=0) and
            "bank.noise" in win["checks"][key]["changed"] and
            precision["local"]["code"]==precision["reference"]["code"],"Platform checks changed")
    q=precision["comparison"]
    n,f=q["evaluation_noise"],q["train_field"]
    require(len(q)==34 and q["uniform_draw"]["changed"]==q["train_initial"]["changed"]==0 and
            (n["changed"],n["entries"])==(9122,1026048) and f["changed"]>0,"Precision comparison changed")
    from scripts.check_wave10_refit_inputs import platform_check
    jet=platform_check(read(d/"refit_precision.json"))
    white,start=jet["gaussian"],jet["initial"]
    return f"""### 从锁定的种子复原主实验输入

对每个环境的 5 份交叉数据和 32 个新块，从头生成全部短期数据、评测输入与 8 批教师的外生输入。Linux 上 [111 项逐组核对](wave10_archive/evidence/input_replay.json)均与[原始指纹](wave10_archive/evidence/input_digests.csv)逐位一致。{count('splits')} 个划分共 {count('starts'):,} 个初态，同一环境内未发现完全重复的初态。主实验实际使用 {len(ref)*256:,} 个不同起点，关联 {count('panels')} 次控制器评测。同一批初态上的多次训练保持配对。

KS 数据 310017 在 Linux 改用 [AVX2](wave10_archive/evidence/input_avx2.json) 后依然通过。[Windows 原样重放](wave10_archive/evidence/input_windows.json)未通过，944 个初态一致，评测噪声却有 {n['changed']:,}/{n['entries']:,} 项不同，最大绝对偏差 {n['max_absolute']:.3g}，训练场相对 L2 偏差 {f['relative_l2']:.3g}。[逐数组对照](wave10_archive/evidence/input_precision.json)发现均匀随机数相同，正态随机数已不同。[复原程序](../docs/WAVE10_INPUT_REPLAY.md)保留严格判据。此项不重训模型，也未重新模拟教师的全部未来轨迹。共用实现可能掩盖共同错误，指纹本身无法证明随机流独立或测试信息从未影响研究决策。

新增 Jets 的[前两组跨平台对照](wave10_archive/evidence/refit_precision.json)覆盖 2,112 个初态。在抽样前的随机数生成器状态相同、外力和滤波系数相同的情况下，{white['entries']:,} 个正态分量有 {white['changed']:,} 个不同。平滑和归一化后，初态有 {start['changed']:,} 个分量不同，最大绝对偏差 {start['maximum']:.3g}。把 Linux 生成的正态数组交给 Windows 重新平滑，两组初态均逐位相同。在 Linux 主机上从 AVX512 切到 AVX2，九项对照全部一致。此结果定位的是这两组初态，不能外推到训练后或长时闭环。"""


def training(a):
    runs=rows(a/"evidence/teacher_counts.csv")
    models=rows(a/"evidence/primary_fits.csv")
    result=[]
    require(len(runs)==111 and len(models)==len({r["state_id"] for r in models})==759,"Fit roster changed")
    for e in ("ks","jets","turb"):
        for k,name,n in [("cross","交叉",5),("block","独立",32)]:
            x=[r for r in runs if r["env"]==e and r["split"]==k]
            y=[r for r in models if r["env"]==e and r["split"]==k]
            tot=lambda f:sum(int(q[f]) for q in x)
            require(len(x)==n and len(y)==n*(25 if n==5 else 4) and
                    tot("valid_labels")+tot("masked_labels")==n*2048*193,"Unmatched supervision")
            coeff=[]
            for m in ("contrast","state","direct","fir"):
                values={int(q["coefficients"]) for q in y if q["arm"]==m}
                require(len(values)==1,"Different sizes within one condition")
                coeff.append(values.pop())
            require(coeff[0]==coeff[1],"State and contrast sizes differ")
            result.append([NAMES[e]+" · "+name,len(y),f'{tot("paths"):,}',tot("alarm_paths"),tot("nonfinite_paths"),
                           f'{tot("valid_labels"):,}',f'{tot("masked_labels"):,}',f"{coeff[1]:,} / {coeff[2]:,} / {coeff[3]:,}"])
    require(sum(int(r["masked_labels"]) for r in runs)==4078,"Training labels changed")
    return f"""### 训练代价、无效后缀和模型去向

每份数据的额外监督由八个 256 轨迹分片组成。每条轨迹 192 次推进，加上初始帧有 193 个状态标签。只在单个分片内无放回抽取，分片间起点会重用。五类行为使用有噪声的真场反馈，另三类使用开环动作。C、S、D、FIR 共享同一批训练续跑。真场反馈只负责生成训练轨迹。部署时网络输入是测量、掩码、相邻可见读数差与已执行动作。

{table(["任务","拟合","续跑数","报警","非有限","有效标签","屏蔽","参数 C 或 S / D / FIR"],result)}

报警列包含非有限情况。所有 43,874,304 个候选训练标签中，4,078 个位于失效时点或之后。这些标签保留在原始记录中，按预设训练规则屏蔽。测试轨迹无此屏蔽。按 111 份数据的 888 个分片重建流标识，逐一核对共享锚点、监督行数及每个确认模型从拟合到评测的系数摘要。759 个摘要均与对应评测一致。参数数目只计拟合系数，不计固定线性读出、POD 和归一化常数。[逐数据集账目](wave10_archive/evidence/teacher_counts.csv)和[主拟合记录](wave10_archive/evidence/primary_fits.csv)可复算。对照短离线轨迹时，额外监督同时改变了数据量、历史长度与行为分布。"""


def primary(a):
    p=lookup(rows(a/"internal/primary.csv"),"env reference")
    groups=lookup(rows(a/"internal/groups.csv"),"key")
    effects=lookup(rows(a/"replication/comparison_effects.csv"),"environment left right metric")
    tests=lookup(rows(a/"replication/sign_tests.csv"),"environment left right")
    body,risk,horizons=[],[],[]
    counts=[int(row["wins"]) for (e,left,right),row in tests.items() if left=="contrast"]
    require(len(counts)==12 and min(w for w in counts if w>=26)==31 and
            max(w for w in counts if w<26)==20,"Check the primary vote margins")
    wins=0
    for e in ENVS:
        for k in ("zero","state","direct","fir"):
            r=p[e,k]
            t=tests[e,"contrast",k]
            q=effects[e,"contrast",k,"gain_pp"]
            require(int(t["n"])==32 and int(r["trajectories_per_label"])==256,"Changed denominators")
            wins+=int(int(t["wins"])>=26)
            body.append((NAMES[e]+" · "+NAMES[k],ci(r,"delta_gain_pp",3),
                         "—" if not r["adjusted_lo"] else f"[{fmt(r['adjusted_lo'],3)}, {fmt(r['adjusted_hi'],3)}]",
                         ci(r,"absolute_cost_saving",3),point(q,3),t["wins"]+"/32",fmt(t["bonferroni_p"],4)))
        u=p[e,"zero"]
        for k in ("contrast","state","direct","fir","zero"):
            key=u["arm"] if k=="contrast" else p[e,k]["comparator"]
            r=groups[key,]
            risk.append((NAMES[e]+" · "+NAMES[k],r["n"],fmt(r["mean_cost"]),fmt(r["mean_gain_pct"]),
                         fmt(r["worst10_pct"]),fmt(r["cvar10_pct"]),fmt(r["negative_or_nonfinite_rate"],2,100),
                         r["physical_count"],r["latent_count"] or NA,r["nonfinite_control_cost"],r["invalid_zero_denominators"]))
        for ref in ("r1_x1","r2_x1"):
            for h in (20,50,100,200,500):
                k=u["arm"].replace("r1_x1",ref).replace("/h500",f"/h{h}")
                if (k,) not in groups:
                    continue
                r=groups[k,]
                horizons.append((NAMES[e],"原始" if ref=="r1_x1" else "半步",h,r["n"],ci(r,"mean_gain_pct"),
                                 ci(r,"negative_or_nonfinite_rate",2,100),fmt(r["cvar10_pct"])))
    require(len(body)==12 and wins==7,"Review the primary panel")
    return f"""## 3　十二项主比较与逐种子结果

C 是在指定动作坐标损失外加 0.1 倍状态损失的估计器。S 使用相同结构与状态损失。D 直接训练八维动作读出。FIR 是八帧线性回归。四者共享扩展教师覆盖和执行规则。C 对 S 最接近隔离训练损失。C 对 D 同时改变输出表示与辅助重建项。每行都是 C 相对表中参照的差，正值有利于 C。绝对节省为参照代价减 C 的代价。

{table(["任务 · 参照","交叉差 pp","12 项加宽区间","绝对节省","独立块差 pp","合格胜出","53 项校正 p"],body)}

原 53 项中通过 31 项，12 项主比较中通过 7 项。**三个环境的 C 对 D 均未通过。** 在 Jets，C 对 S 的收益提升约 1.41 个百分点，可复现，但与直接反馈的差很小且不确定。在 KS，三种循环规则都很强。Turb 的相对排序未解决绝对亏损问题。

**改动多少个块会改变判定。** 七项通过者各赢 31 或 32 块，五项未通过者最多赢 20 块。固定每项的分母 32，门槛为 26 时至少要翻转一项中的 6 个块判定，才可能改变这十二项里的任何结论。按 191 项统一校正把门槛提高到 27，至少仍需翻转 5 个。这个事后计算只考察二元判定，不保护平均收益，也不能应对同时影响许多块的共同偏差。

![保留全部任务的主比较](wave10_figures/confirmation.png)

逐种子证据包括[交叉拟合](wave10_archive/internal/by_seed.csv)、[数据生成种子](wave10_archive/internal/by_dataset.csv)、[独立逐臂](wave10_archive/replication/per_arm.csv)、[独立配对](wave10_archive/replication/comparison_blocks.csv)、[逐块胜负](wave10_archive/replication/batch_events.csv)和[逐初态压缩记录](wave10_archive/records)。逐组训练、数据和测试身份及失败原因从清单定位。还可查看[按原始数据独立复算的 1,696 个事件](wave10_archive/replication/independent_checks.json)。

## 4　失败率与期限敏感性

下表是主时钟 H500。N 为真实拟合与初态组合数。风险列是负收益或收益无效的百分比。后三类报警和无效参考允许重叠。无效控制或参考会使无条件收益及尾部缺失。物理报警和潜变量报警的分母均取该行 N，只解释实际监测到的变量。

{table(["任务 · 策略","N","代价","收益 %","Worst10","CVaR10","风险 %","物理数","潜变量数","控制无效","零参考无效"],risk)}

{table(["任务","时钟","期数","N","C 收益 %","风险 %","CVaR10"],horizons)}

**两个不同的失效来源。** 交叉组 Turb 有 9,357/10,240 个不利结果。数据 310049、训练标签 229、从零编号的初态 4 在 384、385、386 期依次出现物理、数值和潜变量报警。零参考全部有效。独立复核有 7,438/8,192 个不利结果，其中一条异常出自零控制，数据 512520、标签 623、初态 41 在 435 和 436 期报警。这两个样本都保留。Turb 原始增益不可估。半步组仍有 92.04% 不利，平均收益 −19.28%，CVaR10 为 −44.03%。

[完整时序复核](wave10_archive/integration/exposure.csv)检查 2,051,072,000 个已记录的控制期。增加有限增长检查后另有 125 条标记，含重复使用的控制。53 项合格胜出数均未改变。[内部报告](../docs/WAVE10_INTERNAL_RESULTS.md)列出区间和逐块证据。"""


def ablations(a):
    z=lookup(rows(a/"internal/groups.csv"),"key")
    extra=lookup(rows(a/"development/groups.csv"),"key")
    prop=lookup(rows(a/"replication/policy_effects.csv"),"environment arm metric")
    votes=lookup(rows(a/"replication/sign_tests.csv"),"environment left right")
    classical,trial,stress,load=[],[],[],[]
    def entry(r):
        if not r["mean_gain_pct"]:
            return f"— ({r['nonfinite_control_cost']}/{r['invalid_zero_denominators']})"
        return fmt(r["mean_gain_pct"])
    for e in ENVS:
        loop="stationary" if e=="ks" else "multi_jump"
        scale="0.5" if e=="ks" else "0.25"
        alt="0.25" if e=="ks" else "0.5"
        def fetch(arm,device="bw",layout="default",h=500):
            return z[f"{e}/{loop}/r1_x1/{device}/{layout}/{arm}/h{h}",]
        klass=("dmdc","linear","zero_res","lowrank","free","gru","ph","ph_fixed","ph_work_"+scale)
        classical.append((NAMES[e],*(entry(fetch(k,"cpu")) for k in klass)))
        fixed=("contrast_offline_"+scale,"contrast_extended_"+scale,"contrast_extended_"+alt,
               "rank_extended_"+scale,"kf_state_extended_"+scale,"kf_joint_extended_"+scale,
               "fir_offline_"+scale,"fir_extended_"+scale)
        trial.append((NAMES[e],*(entry(fetch(k)) for k in fixed)))
        scenarios=[(loop,k) for k in ("noise0.5","no_history","drop50","blackout","shifted")]
        if e!="ks":
            scenarios.extend(("drift","velocity"+level) for level in ("0.5","1.0","1.5","2.0"))
        for schedule,name in scenarios:
            law="contrast_extended_"+scale+("_reset" if name=="no_history" else "")
            panel=[extra[f"stress/{e}/{schedule}/bw/{name}/{law}/h{h}",] for h in (20,100,500)]
            r=panel[-1]
            stress.append((NAMES[e],name,r["n"],*(entry(x) for x in panel),
                           fmt(r["negative_or_nonfinite_rate"],2,100),fmt(r["cvar10_pct"])))
        if e=="ks":
            continue
        for layout,tag,label in (("default","default_load","默认"),("task_grid","task_load","任务布局"),
                                  ("cosine_grid","cos_load","余弦"),("sine_grid","sin_load","正弦")):
            r=fetch("load_filter_forcing_1.0_forcing_span",layout=layout)
            test=votes.get((e,tag,"zero"))
            load.append((NAMES[e]+" · "+label,r["n"],ci(r,"mean_gain_pct"),
                         fmt(r["negative_or_nonfinite_rate"],2,100),
                         point(prop[e,tag,"gain"]),point(prop[e,tag,"adverse"],2,100),
                         test["wins"]+"/32" if test else "未设检验"))
    return f"""## 6　方法、消融及适用边界

### 动力学和历史的作用

内部表示使用 KS 32 维、二维流场 48 维 POD。[控制器说明](../docs/WAVE10_METHOD_DESIGN.md)记录共享的基底、动力学锚点、仿射项、先验、观测与过程噪声以及归一化。先在同一模型上切换递推、固定、五档混合、裁剪、历史重置和无更新，再比较基于训练历史拟合的状态或任务门控。后续把当前控制读出写为 p。名义二次目标在相反动作间的差由这个读出决定，因而比较状态误差、读出误差、候选排序和直接回归。在有限幅、受扰和重新反馈的实际闭环上，这个读出没有全局最优性。

下表是独立数据交叉组的 CPU H500 收益 %，使用完全相同的起始场和分片零控制核对。零残差保留模型框架，Linear 和 DMDc 分开列。工作项为预设的物理投影反馈干预。缺失格括号内分别给出受控无效数与参考无效数，两者可能重叠。

{table(["系统","DMDc","Linear","零残差","低秩 Free","Free","GRU","pH","固定 pH","pH 工作项"],classical)}

**信息预算。** 扩展教师在训练初态上用八组输入各推进 256 条、192 期，包含五组真场反馈与三组开环。学习者不接收未来扰动或真实测试场。异常训练后缀保留并从监督损失屏蔽。每份数据最多增加 393,216 个模拟周期，行为分布、样本量和覆盖时长都变了。下表在 BW1000 上比较相同评测目标。常规幅度是 KS 0.5、二维 0.25，换幅列在两者间互换。离线列只使用原始训练集。

{table(["系统","离线 C","扩展 C","换幅 C","排序","状态 KF","联合 KF","离线 FIR","扩展 FIR"],trial)}

离线和扩展的差距大于部分学习目标之间的差距。KS 的非学习和直接反馈都足够强。Turb 的默认增益方向对当前场读出不利，即便联合 Kalman 规则也为负。单一最好数字不足以说明动力学结构的贡献。

### 专项压力与短长时差异

[开发组](wave10_archive/development/by_seed.csv)使用两份数据、三个训练标签、各 64 个初态。下表只读 C 在预设幅度的结果，不能作为附加盲测。noise0.5 为高噪声，no_history 重置循环历史，drop50 为缺测，blackout 为连续失观，shifted 检查布局。velocity 是漂移速度倍数，和多跳变协议分开。各条件完整方法、点态区间和无效计数见[全部 5,058 个分组](wave10_archive/development/groups.csv)、[8,362 个配对差](wave10_archive/development/effects.csv)。

{table(["系统","条件","N","H20","H100","H500","H500 风险 %","CVaR10"],stress)}

[功效估算](wave10_archive/development/power.csv)来自两个开发数据集的方差分量。Jets 的 C 对 S 在三份数据、五个标签、每份 256 初态的近似最小可检测差为 1.26 个百分点。只增加初态到 512 约为 1.25，增加至十个标签约为 0.89。主交叉组采用五份数据、八个标签。分量估计噪声大，这些数字无法证明对小优势有充分功效。

### 负载估计和阵列

固定线性滤波器根据最近六个观测增量，扣除已执行动作的名义响应，估计下一段负载的控制方向。部署时看不到当前尚未施加的真实载荷。先在训练侧选择阵列并匹配重拟合，另用单一标定和相对平移检验冻结移植。以下按原始时钟、执行尺度 1.0 汇报 H500。某些条件仅有缩减的三份交叉数据。独立组风险和合格胜出都保留失效的零参考。

{table(["条件","交叉 N","交叉收益 %","风险 %","独立收益 %","独立风险 %","对零胜出"],load)}

Turb 的任务阵列和余弦阵列各有 31 个合格块战胜零控制。默认阵列的投影 C 有 26 个合格块战胜零控制，和五个随机平面的平均结果相比仅胜 24 块，和投影 FIR 相比胜 9 块。把几何、拟合或反馈律改变后的结果归给原始 C 会混淆因果。Jets 的投影 C 独立均值是 22.46%，低于原始 52.74%。这限制了把同一平面当作通用改良的主张。

[独立平移干预](../docs/WAVE10_PHASE_RESULTS.md)采用半步时钟、固定校准与两个执行器位置。执行器不移时，Jets 对齐、错开 8 格和修正符号后为 28.76%、−59.42%、28.89%，Turb 为 8.84%、−13.05%、8.31%。平移 16 格又接近原结果。负载相关的控制子空间和观测相位影响读出方向。[几何推导](../docs/WAVE10_GEOMETRY.md)和[滤波假设](../docs/WAVE10_LOAD_FILTER.md)限定在这些周期图案与执行器上。

![平移、反号和有限信息的影响](wave10_figures/phase_independent.png)"""


def external(a):
    first=rows(a/"evidence/external.csv")
    pairs=lookup(rows(a/"cg_blocks/paired.csv"),"env objective horizon first second metric")
    votes=lookup(rows(a/"cg_blocks/sign_tests.csv"),"env first second")
    arms=lookup(rows(a/"cg_blocks/policy.csv"),"env objective horizon arm metric")
    require(len(votes)==54 and sum(int(r["passes"]) for r in votes.values())==17,"Check external tests")
    data=[]
    for z in first:
        e,i,j=z["env"],z["left"],z["right"]
        intervals=ci(dict(m=z["project_delta_gain_pp"],m_lo=z["adjusted_lo"],m_hi=z["adjusted_hi"]),"m")
        human=NAMES[i]+" − "+NAMES[j]
        new,raw=[pairs[e,obj,"100",i,j,"gain_pp"] for obj in ("project","native")]
        data.append((NAMES[e],human,intervals,point(new),votes[e,i,j]["wins"]+" / "+votes[e,j,i]["wins"],
                     point(raw)))
    lab={"dmdc16":"DMDc16","linear":"Linear MPC","ph.fixed":"固定 pH","lowrank":"低秩 Free",
         "half.fir":"FIR",**NAMES}
    policies=[]
    for e in ("cg_burgers","cg_ac","cg_ks"):
        for k in ("zero","dmdc16","linear","ph","ph.fixed","free","lowrank","gru",
                  "half.adaptive_linear","half.state","half.contrast","half.direct","half.fir"):
            def stat(q):
                return arms[e,"project","100",k,q]["mean"]
            counts=[int(round(float(stat(q))*8192)) if stat(q) else NA for q in ("invalid","physical","latent","output")]
            policies.append((NAMES[e],lab[k],fmt(stat("cost")),fmt(stat("gain")),fmt(stat("cvar10")),
                             fmt(stat("adverse"),2,100),*counts))
    return f"""### 外部系统的两轮独立验证

第一轮在三个新数据集上完成 [720 项交叉实验](../docs/WAVE10_EXTERNAL_CONFIRM_PREREGISTRATION.md)。每个任务保留三个 H100 主比较。第二轮在[另外 32 组新拟合和初态](../docs/WAVE10_CG_BLOCKS_PREREGISTRATION.md)上完整执行 2,112 个任务。两轮的训练预算和控制尺度一致，第二轮另加 FIR。观测为十个噪声标准差 0.5 的传感器。每组有 256 个测试初态。Allen–Cahn 和 KS 使用官方窄初态族。KS 只测原生 500 步的前 100 步，不能和内部 KS 换算。

第一轮列九重校正的区间。独立块列项目代价与原生代价各自的点态区间。原生代价在转移前计状态平方和，项目代价在转移后计均方并按 0.01 加动作均方。差值单位是百分点。胜出次数按项目代价给出正反两个方向，各自以 32 为分母。

{table(["系统","比较","第一轮","独立块","正 / 反","独立块原生代价"],data)}

[独立标准库脚本](../scripts/check_wave10_cg_signs.py)复算了 1,728 个合格判定。54 个方向有 17 个通过。Burgers 和外部 KS 中，C 对 S 的正向频率均通过，但在 KS 两者均负收益。D 在 Burgers 胜半幅 Linear，在 Allen–Cahn 32 组全败。KS 上 D 对半幅 Linear 赢 28 组，对零控制只赢 19 组，3,749 条轨迹为负收益。Allen–Cahn 上 FIR 胜 D 共 26 组，胜 C 共 31 组。任务差异决定了哪些基线有辨识力。

![全部外部方向与效应](wave10_figures/cg_blocks.png)

{table(["系统","控制器","代价","收益 %","CVaR10 %","负或无效 %","无效","物理","隐状态","输出"],policies)}

报警计数可重叠。每行都有 8,192 个初态。不适用的隐状态或输出监测记为“—”。Free 和低秩 Free 在 KS 有 17 和 18 组含无效代价，完整均值不可用。把方法专属阈值也加入判定，KS 的 pH 与 Free 互胜从 5 / 9 变为 0 / 0，不改变任何通过结论。[全部块、配对差、校正概率与风险](../docs/WAVE10_CG_RESULTS.md)可逐条核查。"""


def continuation(a):
    votes=lookup(rows(a/"replication/sign_tests.csv"),"environment left right")
    terms=lookup(rows(a/"replication/withdrawal_effects.csv"),"environment start stop metric")
    data=[]
    for e in ("ks","jets","turb"):
        wins=[votes[e,i,j]["wins"] for i,j in (("reversal","majority"),("withdrawal","early"),
                                               ("withdrawal","middle"))]
        for i,j in (("0","500"),("50","250")):
            imm,cont,total=[terms[e,i,j,k+"_pp"] for k in ("immediate","downstream","total")]
            if total["mean"]:
                require(math.isclose(float(imm["mean"])+float(cont["mean"]),float(total["mean"]),
                                     rel_tol=1.e-10,abs_tol=1.e-10),"Withdrawal components do not close")
            data.append((NAMES[e],f"{i} → {j}",point(imm),point(cont),point(total),
                         total["missing_blocks"]," / ".join(wins) if i=="0" else ""))
    return f"""### 延长控制时段有什么代价

对照 C 策略执行至各截点后，剩余时间一律施加零命令。起点、先前动作与驱动逐期匹配。起始截点为 0 时，比较对象就是全程零控制。把延长前缀的 H500 收益差分成两部分。即时项是每个新增决策从当下已受控状态出发，相对当场改用零动作节省的代价总和。剩余项来自未来演化。二者都用同一条全零路径的 H500 代价归一化，以百分点计。

{table(["任务","前缀长度","即时项","后续项","总变化","缺失块","三项合格块数"],data)}

三项预先规定的事件，按顺序为

1. 同一块中过半初态同时出现即时节省为正、全程收益为负。
2. 截至 50 期的平均收益为正，随后立即撤控，最终平均收益为负。
3. 把撤控点由 50 延至 250，新增决策的平均即时节省为正，最终平均收益差为负。

每个任务有 32 块。仅 Turb 的三项均通过 53 项族内校正。无效轨迹所在的块不能胜出，涉及它们的总体平均不报告。Jets 从 50 延长至 250 的总变化为 19.70 点，其中 0.28 点来自即时项，19.42 点来自后续项。即时代理在这里低估了收益，在 Turb 还可能给错方向。累计同态节省允许个别决策有害，逐步拒绝有害动作另用新样本检验。[撤控分解](wave10_archive/replication/withdrawal_effects.csv) · [逐块事件](wave10_archive/replication/batch_events.csv)。"""


def margins(a):
    v=lookup(rows(a/"evidence/majority_size.csv"),"env m")
    c=lookup(rows(a/"evidence/majority_margins.csv"),"env local_pp loss_pp")
    groups=rows(a/"evidence/majority_blocks.csv")
    require(len(v)==768 and len(c)==144 and len(groups)==96,"Incomplete subset sensitivity")
    source=[r for r in groups if r["env"]=="turb"]
    require(len(source)==32 and sum(int(u["bad"]) for u in groups)==1 and
            min(int(u["events"]) for u in source)==221 and max(int(u["events"]) for u in source)==246,
            "Revisit the all-subset threshold")
    prob=[]
    for i in range(1,257):
        s=v["turb",str(i)]
        j,d=int(s["favorable"]),int(s["subsets"])
        require(d==32*math.comb(256,i) and
                (i<71 or j*8192==(8192-i)*d),"Changed exact subset probability")
        prob.append(j/d)
    require(prob.index(min(prob))==1 and prob[0]==7428/8192 and prob[-1]==31/32 and
            c["turb","0.1","10"]["events"]=="5351" and c["turb","0.5","0"]["events"]=="0",
            "Changed reversal count")
    return f"""### 每块起点数和收益门槛的影响

按起点计数，Turb 中 7,428/8,192 条路径同时满足局部累计节省为正和全程代价上升。KS、Jets 各为 0/8,192。Turb 每块有 221 至 246 个反转。第 11 块从零编号，233 个起点发生反转，但一个未控起点失效，该块仍判未胜。

固定已经记录的拟合和起点。等概率选择一块，再无放回抽取 m 个起点，仍要求严格多数且所有路径无异常。在 1 到 256 的所有取值中，合格子集比例最低为 {100*min(prob):.2f}%，出现在 m = 2。每块至多 35 个起点没有观测到有效反转，抽 71 个起点就一定有严格多数。从这里起，唯一可能让整块失去资格的是抽中那条无效路径，故合格概率正好是 1 − m/8192。

反转中的局部节省幅度很小。若要求局部累计节省超过零控制总代价的 0.10%，同时长期损失超过 10%，有 5,351 个起点满足。把前者提高到 0.50%，即使只要求长期亏损也没有起点满足。[事后分析](../docs/WAVE10_MAJORITY.md)完整列出[子集计数](wave10_archive/evidence/majority_size.csv)与[门槛网格](wave10_archive/evidence/majority_margins.csv)。同一批数据的子集不能当作新样本。

![不同块大小和局部节省及长期损失门槛](wave10_figures/majority.png)"""


def ks(a):
    d=lookup(rows(a/"ks_blocks/policy.csv"),"arm horizon metric")
    k=lookup(rows(a/"ks_analytic/policy.csv"),"split arm horizon metric")
    modes=[]
    for model in ("linear","free","ph","gru"):
        for obs in ("contrast","state"):
            keys=[f"{model}_{obs}_{u}_-4_-4" for u in ("whole","zero","carry","oracle")]
            keys += [f"{model}_{obs}_{u}_-3_-3" for u in ("whole","carry")]
            modes.append((NAMES[model],NAMES[obs],*(fmt(d[arm,"500","gain"]["mean"]) for arm in keys)))
    phys=[]
    for model,desc in (("direct","D"),("fir","FIR"),("interpolate","插值"),("fourier","傅里叶"),
                       ("lqr","傅里叶 LQR"),("tracking","跟踪 LQR"),("static","静态抵消"),("shuffled","循环错配")):
        item=lambda h,m="gain":k["independent",model,h,m]
        phys.append((desc,fmt(item("20")["mean"]),fmt(item("200")["mean"]),
                     point(item("500"),3),fmt(item("500","cost")["mean"]),fmt(item("500","cvar10")["mean"],3)))
    return f"""### KS 的重建反转、规划干预和已知物理基线

新的 32 个独立块分别使用 256 个初态。将观测器输出分解为固定动作读出可见的分量和不影响这个读出的正交补。把正交补置零、换为递归滤波的分量或换为真实投影的分量，再交给六步规划器。所有策略沿自己的轨迹继续观测。最后两列将辨识正则从 0.0001 改为 0.001 后重新拟合。表内为 H500 收益百分比。

{table(["模型","观测器","完整","补空间置零","递归补全","特权补全","重拟合完整","重拟合递归"],modes)}

- pH 搭配 C 并把补空间置零，起始场相对误差由 0.373 上升到 0.508，自身历史平均误差由 0.707 上升到 0.782，收益反而提高 13.72 [9.04, 19.30] 点。这个三条件事件有 26 个合格块，通过 32 项校正，在 191 项敏感性检查中未通过。起始误差共享真值，后续观测来自各自到达的状态。
- 八项递归补全反转的合格块数全为零。FIR 分别胜过四种模型的递归补全和特权补全规划器，C 为 28、28 块，S 为 27、29 块。四项均通过较宽的校正。83 个策略中有七个缺少完整均值，合计 5,000 条无效结果。不能按策略数扩大样本量。
- 在同一段历史上重算动作，3,407,872 次探测中有 514 次不可用。159 个浮点展开用原始存储值改作有理数复核。pH 和 C 的递归补全在原正则下增加误差却降低六步代价，重拟合后代价差也反向。局部动作实验不能替代五百步反馈判定。

{table(["控制器","H20 %","H200 %","H500 %","代价","CVaR10 %"],phys)}

已知方程和测量信息的跟踪 LQR 在 H20 比 D 低 7.35 点，在 H500 高 0.207 [0.194, 0.219] 点。它使用额外物理知识。此处只作描述性参照。原始 KS 任务含可预测的固定强迫，不能把高收益推广到其他系统。[逐方法风险、报警、导数和正则化分解](../docs/WAVE10_KS_RESULTS.md)。

![KS 规划与重建干预](wave10_figures/ks_complement.png)

![已知物理与离线学习的比较](wave10_figures/ks_analytic_independent.png)"""


def persistence(a):
    cells=lookup(rows(a/"persistence/policy.csv"),"refine cell horizon arm metric")
    changes=lookup(rows(a/"persistence/intervention.csv"),"axis fixed arm change metric")
    data=[]
    for k in ("contrast","state","direct","fir","load_filter"):
        col=[cells["4",i,"500",k,"gain"] for i in ("stationary","amplitude","phase","joint")]
        delta=changes["forcing","4",k,"phase_minus_stationary","gain_pp"]
        data.append((NAMES[k],*(fmt(t["mean"]) for t in col),point(delta)))
    return f"""### 固定负载、相位跳变与幅度跳变

用另 8,192 个 Jets 初态，保留开关任务上已拟合的策略。在同一初态、首段驱动、噪声和扰动切换时点上，仅放开相位、仅放开幅度或同时允许二者变化。每个条件重新闭环。下表用四分之一步长，前四列是 H500 收益百分比，最后一列是逐初态配对差，单位为百分点。

{table(["策略","固定","仅幅度","仅相位","两者","仅相位减固定"],data)}

固定负载时，C 前 20 步收益 18.78%，200 步变为 −4.21%，500 步有 5,987 条负收益，CVaR10 为 −59.10%。允许相位跳变后，控制代价由 3,784.66 降为 709.51，零控制代价也由 3,357.93 降为 1,578.40。直接动作罚分别为 0.099 和 0.040。原始场代价差也变号。单独改变幅度的估计只有 0.064 [−0.488, 0.623] 点。给定这个模拟器和冻结策略，相位变化足以翻转平均收益。具体记忆、滤波和流场机制仍未分离。

固定负载的原步长有 966 个零控制代价无效、1,144 个 C 代价无效，其中 281 个重叠。1,829 个比值不可用。原步长仅相位跳变也有一个无效零控制。两种细化步长均未触发记录的报警。五种反馈在四个条件中的平均增益，半步和四分之一步最大相差 0.085 点。[设计与完整计数](../docs/WAVE10_PERSISTENCE_RESULTS.md)。

![时间步、相位与幅度](wave10_figures/persistence.png)"""


def signed(a):
    sign=lookup(rows(a/"signed_replay/sign_tests.csv"),"environment source")
    match=lookup(rows(a/"signed_replay/overlap.csv"),"environment horizon source metric")
    policy=lookup(rows(a/"signed_replay/policy.csv"),"environment horizon refine arm metric")
    data=[]
    for e in ("jets","turb"):
        for s,desc in (("own","自身"),("swap","循环错配")):
            g=[policy[e,"500","2",s+"_"+k,"gain"] for k in ("plus","minus")]
            h,q,over=[match[e,"500",s,k] for k in ("half","quarter","intersection")]
            t=sign[e,s]
            count=lambda r:round(8192*float(r["mean"]))
            require(0<=count(over)<=min(count(h),count(q)),"Inconsistent intersection count")
            data.append((NAMES[e]+" · "+desc,*(fmt(r["mean"]) for r in g),
                         count(h),count(q),count(over),point(over,2,100),t["wins"]))
    return f"""### 正反动作序列能否同时优于零

将半步长上负载滤波器产生的完整命令序列按原方向和相反方向回放，再把整段命令循环转交给同一块的另一初态。零控制、两种符号、两种时钟都配对初态与驱动。每个流场 8,192 个新初态。每个时钟的命中要求两种方向都节省超过 1%，并预留累计舍入裕度。交集要求同一初态在两个时钟都命中。合格块需至少 13 条命中且无失败。

{table(["系统与序列","半步正向 %","半步反向 %","半步命中","四分步命中","交集","交集 %","合格块"],data)}

Turb 自身和错配两项均通过四项族内校正，分别有 31 个合格块。错配后两个方向的平均收益都为负，仍出现双向命中。它无法单独证明传感器利用有效。两种时钟的边际频率接近，也不能保证相同轨迹重复。此处转交的命令保留原来的整段时间结构，不能等同于独立随机动作。

对于一个固定初态和外力，若候选序列 a 和 −a 均优于零，任何对整段命令凸的单一代价函数都不能把二者同时严格排在零之前。中点不等式给出等概率二选一菜单下的简单遗憾下界，详见[严格范围和数值核查](../docs/WAVE10_SIGNED_REPLAY_RESULTS.md)。该结论不限制重新规划，不说明方向事件在连续极限下仍存在。

![动作符号和条件复现](wave10_figures/signed_replay.png)"""


def theory(a):
    samples=rows(a/"theory/horizons.csv")
    require(len(samples)==57 and all(int(r["negative"])>=1 for r in samples
                       if int(r["rates"])>=3 and int(r["horizon"])>=2),"Finite-horizon examples changed")
    require([int(r["null"]) for r in samples if r["case"]=="effort_5/6"]==[1],"Two-step boundary")
    exact=read(a/"theory/greedy.json")
    path=rows(a/"theory/greedy.csv")
    require(len(path)==1200 and [int(r["period"]) for r in path if float(r["gain"])<0]==list(range(245,1031))
            and all(float(r["local"])>0 for r in path) and float(exact["two"]["finite_lower_gap"])>0
            and float(exact["three"]["tail_ratio_upper"])<1,"Lost the exact sign certificate")
    data=[(p["period"],fmt(p["zero"],6),fmt(p["greedy"],6),fmt(p["gain"],4),fmt(p["sum_local"],6))
          for p in path if int(p["period"]) in (1,244,245,500,1030,1031,1200)]
    return f"""## 7　能证明到哪一步

### 传播、同化和真实控制

[离散能量证明](../docs/WAVE10_THEORY.md)使用实际解出的中点 z̄，偏斜和耗散矩阵在预测锚点处求值。它们在一次线性求解中保持固定。若 R 的最小特征值至少为 α > 0，则传播一步的能量增量为 h(−z̄ᵀRz̄ + z̄ᵀb)。完成平方得到

$$
H(z_T) \\le H(z_0) + \\frac{{h}}{{4\\alpha}}\\sum_{{k<T}}\\|b_k\\|^2.
$$

显式正端口、偏置与动作都进入 b。一次同化修正 δ = K(y − Cz⁻) 还要另加 (z⁻)ᵀδ + ‖δ‖²/2。校正向量的方向和大小都重要。即使传播满足有限时界，连续的有界输入也可能使右端线性累积。统一算子上界、耗散下界及适当输入约束才给出更强的传播估计。闭环还需检查观测更新、优化器和实际积分器。

[两模态临界定理](../docs/WAVE10_THRESHOLD.md)考虑各向同性阻尼 α、常数第二分量输入 b、与锚点第一坐标成比例的旋转 κ。用该文指定的线性 Cayley 预测器时，存在无界轨道当且仅当 h(κb − α²) > 2α。临界点的各轨道趋向可能退化的二周期。超临界族能达到前述线性能量增长的系数。数值算例检验直接矩阵、低秩求解和实际能量变化。这里没有断定训练得到的矩阵就在此二模态族中。

### 对所有局部获益策略的保证

[仿射模型的充要条件](../docs/WAVE10_STAGE_BOUND.md)固定实际外力和期限。对后继场取二次能量加非负二次努力代价，用 M 和 g 表示从该场开始、以后全部零动作的能量和的二次项与线性项。若行动集含原点邻域，未控后继可达整个状态空间，则任意初态、任意每步都不劣于局部零动作的策略均不增加总成本，当且仅当每期都满足

$$
M_t B_t=\\lambda_t B_t,\\qquad B_t^\\top g_t=0,\\qquad \\lambda_t\\ge1.
$$

充分性不需要可达性。必要性允许任意小的严格局部改善。不能直接推广到固定的正节省门槛。逐期替换前缀后的零动作得到精确望远镜和，文中还给出限定后继范数时可以达到的最坏单脉冲损失。无背景驱动的周期黏性剪切流没有非线性对流贡献，多种执行器必须共享同一绝对频率才能给出这种普遍保证。两频脉冲首期节省 0.002384，两期累计多花 0.00764725，之后每个期限仍亏。

### 每期直接取唯一真最优动作

这一限制更强。[单点反馈定理](../docs/WAVE10_GREEDY.md)假设无外力、正自伴严格收缩的状态转移、正定动作罚、无需裁剪的真最优动作。无限时域贪心策略代价不超过零控制。在单通道下，存在对全部初态都适用的期限，此后每个有限期限都不亏，当且仅当被激励的不同衰减速率最多两个。这一期限依赖系统。对每个指定有限 H ≥ 2 都能构造在 H 亏损的二频系统。

**固定同一系统，能否逐期限判断？** [有限期证明](../docs/WAVE10_HORIZONS.md)将代价差化为一个奇次幂和在秩一扰动下的差，再利用实根计数求出一组主子式的符号。固定上述单通道系统，只要有三个或更多活跃衰减率，任意选定 H ≥ 2 都存在严格亏损的初态，也存在获益初态。恰好三率时，代价节省二次型在活跃空间有两个正方向和一个负方向。这个初态允许随期限变化。系数为 3/4、1/4，控制向量为 (1, 1) 的两率例中，H = 2 还会出现动作费系数为 5/6 的退化边界。[分数核算](../paper/wave10/review/horizons.py)通过真实动作递推和独立多项式计算逐项比较[57 个代价差矩阵](wave10_archive/theory/horizons.csv)。

下面是固定二频系统上从同一初态出发的结果。唯一的无噪声探头恰好测得所需的动作相关量。每期只优化当前代价，表中改变的是评价期限。

{table(["期限","零代价","贪心代价","累计收益 %","即时节省之和"],data)}

前 1,200 个期限按整数计算。第 1,200 期的零控制累计代价已高于贪心策略的整个无穷和，此后不再翻转。无限时域收益为 {fmt(exact["two"]["infinite_gain"],4)}%。另有固定三频例子在所有 H ≥ 2 都亏，极限恰好打平。从第十期起，贪心剩余代价与未经控制的剩余代价之比上界低于 0.583 且继续下降。这里的有限损失趋于零。两组例子在二维独立积分上检查 16 和 32 格点每轴的解，所有已验前缀的收益方向一致。

![单点贪心策略的计分期限](wave10_figures/greedy.png)

### 决策误差和可用信息

- 对固定候选集，真实代价误差在**全部候选**上的上确界为 ε，近似优化误差为 η，则选择遗憾至多为 2ε + η。只核对被选动作不能得到该界。模型转换误差的迭代界还需要相应的 Lipschitz 和可达域条件。
- 当前场的未约束二次代理下，动作读出误差的加权平方恰好等于该代理的额外成本。长时任务包含传播、剪裁、隐藏驱动与未来观测。全场误差下降不能推出控制相关投影也改善。正交补删除保持同一历史下的固定读出，却可以改变多步优化。
- 对正反两个单独菜单，若同一初态上的整段命令与其相反命令都胜零，任意同一个凸代价评分都至少拒绝其中一段或给出平局。在平局取零、等概率二菜单下，真实遗憾至少为两个方向正收益较小值的一半。改变菜单、评分函数或重规划条件会改变结论。
- [首个单期亏损的必要证据](../docs/WAVE10_STAGE_ORDER.md)只用两条真实轨迹和同态零动作分支。每期局部不亏而最终亏损时，必有一对原先按能量排序的输入场，在完全相同的外部驱动、相同的零动作下，下一期能量顺序反转。单独观察这种反转不足以推出最终必亏。"""

def resolution(a):
    folder=a/"resolution"
    r=lookup(rows(folder/"agreement.csv"),"env horizon source metric")
    p=lookup(rows(folder/"policy.csv"),"env horizon scheme arm metric")
    z=read(folder/"validation.json")
    require(z["solver_periods"]==30720000 and z["new_starts"]==0 and z["new_tests"]==0 and
            z["starts_per_block"]*z["blocks_per_task"]==2048 and len(p)==3500 and len(r)==280,
            "Wrong spatial comparison")
    require(all(float(v["mean"])==0 for k,v in p.items() if k[-1] in ("failure","invalid")),
            "A spatial comparison is missing")
    def count(e,s,m):
        v=2048*float(r[e,"500",s,m]["mean"])
        require(abs(v-round(v))<1.e-8,"Bad resolution count")
        return round(v)
    dat=[]
    names=("原求解器半步","原求解器四分之一步","RK4 截断 21","RK4 截断 42","RK4 截断 42 半步",
           "两种原方案的交集","三种 RK4 的交集","五种的交集")
    for key,name in zip(("half","quarter","low","wide","fine","original","three","all_five"),names):
        c=[count(e,s,key) for e in ("turb","jets") for s in ("own","swap")]
        gain=point(p["turb","500",key,"own_plus","gain"]) if key in ("half","quarter","low","wide","fine") else NA
        dat.append([name,*c,gain])
    def moves(x,y):
        lost,added=[count("turb","own",y+"_minus_"+x+"_"+suffix) for suffix in ("lost","new")]
        old,new=[count("turb","own",k) for k in (x,y)]
        require(new==old-lost+added,"Lost spatial pairing")
        return lost,added,old-lost
    lost,added,common=moves("low","wide")
    left,entered,_=moves("wide","fine")
    return f"""### 同样的发生比例，是否来自同一批起点

[空间复核](../docs/WAVE10_RESOLUTION_RESULTS.md)按原顺序每四条取一条，每个流场 2,048 条，不增加独立样本。重算原来的两种时钟，另用复双精度 Fourier–Galerkin 求解器，逐级改变空间截断和步长。三种新方案使用相同的带限初态、执行器和外力。保持动作序列不变，全部 192 项完成，未见非有限或物理报警。下表命中均按 H500 两种符号分别节省超过 1% 计数，收益是原方向序列的平均值。

{table(["离散方案","Turb 自身","Turb 错配","Jets 自身","Jets 错配","Turb 正向收益 %"],dat)}

固定时间步把截断从 21 提到 42，Turb 自身命中减少 {lost} 条，又增加 {added} 条，两边相同的有 {common} 条。再把步长减半，减少 {left} 条，新增 {entered} 条。五套方案都命中的比例为 {point(r["turb","500","own","all_five"],2,100)}%。平均频率相似不足以保证同一初态的命令排序可以复现。新旧实现还同时改变了投影、精度和积分方法。此处没有证明连续极限收敛，也无法由开环回放推断重新闭环执行的收益。

![多种离散方案的逐起点交集](wave10_figures/resolution.png)

"""

def ratio(a):
    cert=read(a/"theory/ratio.json")
    curve=lookup(rows(a/"theory/ratio.csv"),"horizon")
    lo,hi=map(float,cert["supremum_excess_pct"])
    ex=float(curve["500",]["excess_pct"])
    require(29.84256<lo<=hi<29.842561 and 26.2369<ex<26.237 and
            abs(float(cert["h500_excess_pct"][0])-ex)<1.e-8 and len(curve)==3000,
            "Check uniform bound or spatial replay")
    early=abs(float(curve["20",]["excess_pct"]))
    return f"""### 精确贪心控制最多能多付多少

**相对零控制的统一上确界为 {hi:.8f}%。** 假定没有外力，状态转移自伴且不扩张，按后继状态的二次代价加正定动作费计分，每步都精确选择无约束最优动作。允许多输入和负特征值。用折扣因子 1 − 1/H 构造两种策略均可比较的几何级数，再控制有限和与贴现和的谱比值。最大额外比例为 ξ exp(−ξ)，其中 ξ 是 exp(ξ) = 1 + ξ + ξ² 的唯一正根。

由两个剪切频率、一个执行器和一个对齐的无噪声测点即可逼近此界。逼近过程中随系统改变计分期限。另一个固定算例使用频率 1 与 106。第 20 期节省 {early:.2f}%，到 500 期多付 {ex:.4f}%，第 2,000 期又有收益。有理数区间逐期确认前 2,000 次局部节省均严格为正，累计损失只出现在第 208 至 1,202 期。256 和 512 点的物理空间计算与 500 期有理数区间核算一致。图 B 的大规模点由解析不等式得到，无需运行相应长度的仿真。[证明](../docs/WAVE10_RATIO.md)、[数值界](wave10_archive/theory/ratio.json)、[逐期重放](wave10_archive/theory/ratio.csv)。本结论不限制受迫流场、任意学习策略或一般有界输入下的损失。

![逐步真最优的有限期额外成本和最坏界](wave10_figures/ratio.png)"""


def transport(a):
    cert=read(a/"theory/transport.json")
    curve=lookup(rows(a/"theory/transport.csv"),"horizon")
    end=curve["500",]
    upper=float(end["upper"])
    ratio=float(end["ratio"])
    require(len(curve)==500 and upper==125.5005 and 102.47<ratio<102.48 and
            cert["form_checks"]==7860 and cert["spatial"]["grids"]==[65536,131072] and
            all(0<float(r["ratio"])<=float(r["upper"]) for r in curve.values()),
            "Check transport bound or spatial replay")
    return f"""### 输运会把最坏相对代价推到多高

**只要求无外力线性转移不扩张时，第 H 期的精确最坏代价比为 (H+1)²/(4H)。** 这个上确界允许系统随 H 改变。证明按零控制下能量在未来各期的耗散量加权，允许转移随时间变化、动作限幅和沿任意方向的一维精确优化。只检查当期是否节省时，上确界放宽到 H。对每个 H，单输入、固定正规严格收缩系统在动作费趋于零时可逼近前一个界。固定正的动作费和单位输入时，例子仍给出随 H 线性增长的下界。

H500 的上界为 {upper:.4f} 倍，带均匀横向流速的黏性剪切算例第一步节省 {100*(1-float(curve["1",]["ratio"])):.2f}%，累计代价达到零控制的 **{ratio:.2f} 倍**。绝对值为 {float(end["greedy"]):.7f} 和 {float(end["untreated"]):.8f}。分母很小，波数高达 32,000，施力形状的均方根约为 144。单点传感器按模态对齐。两个空间网格重放了全部 500 期。去掉横向输运、保留真实单步最优动作并改用全场信息时，固定单步输入响应得到 {float(end["no_drift_sampled"]):.6f} 倍，固定物理施力形状得到 {float(end["no_drift_held"]):.6f} 倍。零控制代价在这些比较中保持一致。此构造没有估计湍流中此类情形的发生率。[证明与假设](../docs/WAVE10_TRANSPORT_BOUND.md)、[代价序列](wave10_archive/theory/transport.csv)、[有理数复核](wave10_archive/theory/transport.json)。

![剪切输运下的累计代价比](wave10_figures/transport_bound.png)"""


def earlier(a):
    cert=read(a/"theory/earlier.json")
    curve=lookup(rows(a/"theory/earlier.csv"),"horizon")
    caps=cert["bounds"]["500"]
    v=cert["probes"]
    first,last=curve["1",],curve["500",]
    gap=[i for i in range(1,501) if float(curve[str(i),]["early_over_late"])>1]
    require(len(curve)==500 and cert["first_loss"]==48 and gap==list(range(48,501)) and
            cert["spatial"]["grids"]==[2048,4096] and v["grids"]==[64,128] and
            all(abs(float(v["final"][k][0])-float(last["probe_"+k]))<1.e-13 for k in v["final"]) and
            abs(float(cert["final"][0])-float(last["early_over_late"]))<1.e-13 and
            all(abs(float(v["gains"][k][0])-(1.-float(last["probe_"+k])/float(last["probe_late"])))<1.e-13
                for k in v["gains"]),"Observation timing check")
    values=[]
    for i,(name,k) in enumerate(zip(["均不读","只读 A","只读 B","两个都读"],["late","first","second","both"],strict=True)):
        gain=100*float(v["gains"][k][0]) if k!="late" else 0.
        values.append([name,v["mse"][i],fmt(first["probe_"+k],6),fmt(last["probe_"+k],6),fmt(gain,4)])
    return f"""### 准确观测提前一期到达，为什么可能付出更高代价

同一个无外力黏性剪切流有两个点测量，首次只读任意一个，初始场的均方误差都减半。从第二期起四种控制器都读两个测点。先验是四种等概率初态，每个动作都按正确的条件分布精确优化当期代价。下表的对照为首期不读、第二期起完整观测。收益按期望代价之比计算。

{table(["首期测点","初始均方误差","首期期望代价","500 期期望代价","相对晚一期收益 %"],values)}

**首期只读 B 比同时读两个更省。** 加入 A 后初始估计完全准确，500 期反而多付 {100*(float(v["full_over_second"][0])-1):.3f}%。从第一期算起，增加 A 的累计效应在前三期有利，从第四期起至第五百期均不利。固定假设下，提前知道一个状态方向的价值由一个可能不定的二次型决定。追求全程最优的控制器若能忽略提前到达的外生信号，最优值不会变差。

![两个同等精度测点的长期价值](wave10_figures/probe_choice.png)

**最坏代价比。** 无外力线性非扩张系统，固定正定动作费，精确条件单步最优且无限幅。信息最多提前一期时，500 期的期望代价比上确界分别为半正定自伴 {float(caps["positive"][0]):.6f}、自伴 {float(caps["symmetric"][0]):.6f}、一般线性 {float(caps["general"][0]):.4f}。这三个数的分母是晚一期才得到信息的控制器。另一组两频剪切流构造中，提前收到一比特准确观测使首期代价降低 {100*(1-float(first["early_over_late"])):.2f}%，从第 48 期开始累计反转，500 期多付 {100*(float(last["early_over_late"])-1):.2f}%。两者都胜过全程零控制。更改首次观测的误码率后，初始均方误差降得越多，500 期的代价越高。

[假设与证明](../docs/WAVE10_EARLIER.md) · [逐期结果](wave10_archive/theory/earlier.csv) · [区间核验](wave10_archive/theory/earlier.json)。这是可直接构造的机制反例，不估计高维湍流中这种反转的频率。

![提前观测的时间效应与理论最坏界](wave10_figures/earlier.png)"""


def local_margin(a):
    from fractions import Fraction
    data=read(a/"theory/margins.json")
    p=data["positive"]
    factor=Fraction(p["ratio"]["fraction"])
    require(data["forms"]==28400 and len(data["linear"])==42 and len(data["nonlinear"])==128 and
            p["horizon"]==500 and p["price"]=="1/100" and
            Fraction(p["greedy"]["fraction"])/Fraction(p["untreated"]["fraction"])==factor and
            245<factor<Fraction(250000,999) and
            data["nonlinear"][-4]==dict(horizon=500,gamma="1",lipschitz="1",factor="250000/999"),
            "Unexpected margin certificate")
    bounds=[["无外力线性、算子范数不超过 1","H","(H+1)²/(4H)","125.5005"],
            ["固定原点，任意两点间距离不增加","H","H²/(2H−1)","250.2503"],
            ["只保证各状态相对原点的范数不增加","H","H","500"]]
    return f"""### 更严格的局部条件能防住多少损失

同一来态下，设执行动作和零动作的下一状态分别为 x 和 y，动作费为 e。令 b = ‖x−y‖²/2 + e。要求每次节省至少 γ b。γ 为 0 时只要求不增费。γ 为 1 时，若动作以线性方式改变下一状态、动作费为二次型，这等价于在零到当前动作的整条线段上取单步最优。非线性动作响应下直接检查实际不等式。以下是每个固定期限的最小统一上界，比较的是累计代价比 J/J₀。

{table(["零动作映射的假设","γ = 0","γ = 1","γ = 1，H500"],bounds)}

**只把线性映射放宽到不扩张的非线性映射，H500 的上界几乎翻倍。** 三维分段线性例子只需要一个测量坐标和一个限幅执行器。固定动作费系数为 0.01 时，真贪心策略仅第一步动作非零，累计代价 {p['greedy']['value']:.4f}，零控制 {p['untreated']['value']:.4f}，比值 {float(factor):.4f}。这一例子排除了积分和训练误差。上界还允许显式计入局部条件的不足量，未证明这些附加项的系数最优。受外力驱动的 Jets 和 Turb 不满足这里的统一假设。对它们只能直接检验局部阈值的效果。[中间阈值、证明与构造](../docs/WAVE10_LOCAL_MARGIN.md) · [有理数复核](wave10_archive/theory/margins.json)。"""


def driven(a):
    from fractions import Fraction
    cert=read(a/"theory/driven.json")
    paths=rows(a/"theory/driven.csv")
    require(cert["enumerated"]==12192 and len(cert["brackets"])==12 and len(paths)==6000 and
            cert["grids"]==[16,32],"Incomplete driven bound")
    data=[]
    bounds={(r["q_squared"],r["gamma"],r["price"]):r for r in cert["brackets"]}
    last={(r["q_squared"],r["gamma"],r["price"]):r for r in paths if r["step"]=="500"}
    require(set(last)==set(bounds),"Missing witness")
    for g in ("0","1/2","1"):
        for price in ("0","1/100"):
            line=[g,price]
            for q in ("1","62499/62500"):
                r=bounds[q,g,price]
                m=last[q,g,price]
                lo,hi=map(Fraction,(r["low"],r["high"]))
                require(hi-lo==Fraction(1,5000000) and lo<float(m["cost"])/float(m["untreated"])<hi,
                        "Driven ratio missed the exact bracket")
                line.append(fmt(r["estimate"],4))
            data.append([*line,r["aligned"]])
    return f"""### 共同外力如何改变上界

允许零输入映射把原点推走，只限制同一外力下两个自由后继之间的距离至多为两来态距离的 q 倍。另要求动作费至少是动作所致后继位移的平方乘以 ρ。以下是第 500 期的最坏累计代价比。对通用动作，须先确定从物理响应到 ρ 的换算。不能直接使用损失中的动作系数。

{table(["局部阈值 γ","费用下界 ρ","q = 1","q² = 62499/62500","右列构造的同轴期数"],data)}

最坏情形可由两个方向实现。先在执行器方向演化，至多转动 90 度一次，之后只用垂直方向。在 q = 1、余量和费用下界都为零时，最坏比值为 cot²(π/(4H))。当两者中至少一个为正时，最坏比值除以 H 趋于 1/(γ + 2ρ(1+γ))。弱条件下的极端策略可主动耗尽全部节省。只有最后两行的构造执行真贪心控制。其余各行不能用于估计真贪心策略的表现。

在 12 种配置下，用整数比较把最坏比值夹在宽 0.0000002 的区间内。对短期限穷举 12,192 个方向序列，并在两种网格上重放 12 个单频构造。当期外力已知，感知与施力时序特定。这里的余切范数有已知文献依据。完整论证见[推导和适用范围](../docs/WAVE10_DRIVEN_BOUND.md)、[整数区间](wave10_archive/theory/driven.json)、[逐期轨迹](wave10_archive/theory/driven.csv)。"""


def rollout(a):
    cert=read(a/"theory/rollout.json")
    windows=rows(a/"theory/rollout_windows.csv")
    paths=rows(a/"theory/rollout_paths.csv")
    c,original=cert["cases"]
    require(len(windows)==len(paths)==1000 and [v["c"] for v in cert["cases"]]==[23,-1] and
            all(v["comparisons"]==125250 for v in cert["cases"]) and
            cert["grids"]==[16,32] and cert["grid_sign_lengths"]==32 and
            (c["always_pointwise"],c["pointwise_monotonic"],c["always_summed"],c["sum_monotonic"])==(18,18,28,28)
            and (original["always_pointwise"],original["always_summed"])==(1,2),"Pulse checks changed")
    win={int(r["window"]):r for r in windows if r["c"]=="23"}
    require(set(win)==set(range(1,501)),"Missing pulse windows")
    delta=float(c["untreated"][0])-float(c["charged"][0])
    require(all(abs(float(r["total_advantage"])+float(r["remainder"])-delta)<1.e-8 for r in win.values()),
            "Pulse comparison failed to close")
    data=[[w,fmt(win[w]["minimum_advantage"],8),fmt(win[w]["total_advantage"],4),
           fmt(win[w]["remainder"],4)] for w in (1,2,18,28,29,500)]
    return f"""### 多看几期，能保证重复决策不亏吗？

先只试一个动作，两边以后都执行零动作。把本期含费节省与接下来 m−1 期的场能节省相加，临近终点就缩短比较。每期从实际到达的状态重做这个选择。下表在同一条 500 步轨迹上改变核算长度。每行后两列相加都等于真实总节省 {delta:.4f}。最后一列衡量从头不控制与只撤掉最近 m 个动作之间的差额。

{table(["比较长度 m","单次比较的最小累计节省","逐次节省之和","剩余差额"],data)}

**每个决策单独看，其后前 18 期的每期代价都严格下降。把比较长度增加到 28，仍是每次比较都省钱。** 在要求满足全部单步裕量的动作区间里，这 28 种长度的最优首动作都和真单步最优相同。实际执行后，从第 {c["first_paid_loss"]} 期首次多花钱，从第 {c["first_prefix_loss"]} 期起累计亏损，最终代价达到零控制的 {fmt(c["ratio"][0],5)} 倍。

反例只用一个受恒定外力的黏性剪切频率、一个校准测点和一个有界输入，动作费系数为 0.01。若 m 随总期限 H 次线性增长，允许黏性、平流速度、外力随 H 变化，可以让每次检查的每一期均严格获益，而实际代价比按 min(H, (H/m)²) 的量级发散。这是可实现的下界。完整的基础策略后续代价能保证改进。允许后续每一步也参与优化时，问题会改变。

这个构造在查看下一个均衡点算例后设计，调整了正弦分量和抵消它的恒定负载。两个均衡点各有 125,250 个可行的决策和比较长度组合，已用整数独立核查。两个空间网格及四档 RK4 步长另行复算，最细时间步复现前 32 种长度的全部符号。[证明及背景](../docs/WAVE10_ROLLOUT.md) · [整数证据](wave10_archive/theory/rollout.json) · [全部长度](wave10_archive/theory/rollout_windows.csv) · [逐期代价](wave10_archive/theory/rollout_paths.csv)。

![逐次比较和累计代价的分离](wave10_figures/rollout.png)"""


def window_bound(a):
    cert=read(a/"theory/window_bound.json")
    rows_all=rows(a/"theory/window_bound.csv")
    require(len(rows_all)==cert["intervals"]==643 and
            sum(bool(r["reflection"]) for r in rows_all)==cert["trajectories"]==637,
            "Incomplete window certificate")
    subset={int(r["m"]):r for r in rows_all if r["H"]=="500" and r["q_squared"]=="1"}
    require(set(subset)==set(range(1,501)),"Missing integer comparison lengths")
    data=[]
    for m in (1,2,28,29,100,250,278,445,499,500):
        r=subset[m]
        low,high=(int(r[k])/int(r["denominator"]) for k in ("floor","ceiling"))
        require(low-1.e-8<=float(r["reflection"])<=high+1.e-8 and high-low<=1.1e-8,"Wrong sharp factor")
        data.append([m,r["blocks"],r["last"],fmt((low+high)/2,5),fmt(min(500.,high),5)])
    for cap,first in ((5,278),(2,445),(1.1,499)):
        require(next(m for m in sorted(subset) if int(subset[m]["ceiling"])<=cap*10**8)==first,
                "Wrong guarantee threshold")
    checked=[r for r in cert["nonlinear"] if r["screen"]]
    require(sum(r["paths"] for r in cert["nonlinear"])==1152 and sum(r["paths"] for r in checked)==576
            and sum(r["worse_charge"] for r in checked)==5779 and not any(r["worse_prefix"] for r in checked),
            "Wrong coverage in nonlinear examples")
    return f"""### 检查到多长才能控制最坏损失？

对同一外力序列，假设每期的零输入转移不会放大任意两条轨迹之间的距离。仍然只试当前一个动作，之后两边都置零。若从每个决策点开始，长度 1 至 m 的每种累计代价都不高于零动作，最坏比值可以精确计算。靠近终点只检查剩余期限内的长度。下表总期限为 500，分段只用于证明，与统计中的训练块无关。

{table(["比较长度 m","段数","末段长度","最坏代价比","另加全部当期裕量后的上界"],data)}

**保证代价至多为零控制的两倍，最短要检查到第 445 期。** 要把比值上限降至 1.1 则需 499 期。检查长度恰为总期限的一半时，最坏代价比为 5.82843。这里的保证针对满足这些假设的全部路径，实际系统可能在更短的比较下已经受益。只在最长窗口比较一次不够，一个六步例子在每次三期比较或末段比较都打平，实际比值却为 161/27。

证明对照从头不控制和只撤掉最近 m 个动作两种轨迹，把问题化成带权三角矩阵的谱范数。总期限可被 m 整除时恢复已知余切范数，末段不足 m 时最后一个权重必须减小。一般路径还可用实测差额作带符号修正。一维反射能达到界，允许正动作费趋零时可任意接近。加上全部当期裕量后，最坏增长量级恰为 min(H, (H/m)²)，上一节的恒定外力剪切给出匹配下界。最后一列只给有限期限的上界，没有证明其逐项最优。

独立整数计算覆盖 643 组。637 组另用反射轨迹复核，余下 6 组的奇异向量数值不稳定，保留矩阵和整数检查。1,152 条非线性合成轨迹检验带符号公式，其中一半轨迹要求所有较短比较累计非负，仍出现 5,779 个动作使某个单期更贵。真实湍流未验证这里的非扩张前提。[定理与证明](../docs/WAVE10_WINDOW_BOUND.md) · [整数区间和构造](wave10_archive/theory/window_bound.csv) · [非线性核算](wave10_archive/theory/window_bound.json)。

![有限比较窗口的最坏代价](wave10_figures/window_bound.png)"""


def joint_bound(a):
    cert=read(a/"theory/joint_bound.json")
    tbl=rows(a/"theory/joint_bound.csv")
    by={int(z["m"]):z for z in tbl}
    scale=cert["ratio_scale"]
    def value(m,k):
        r=by[m]
        lo,hi=int(r[k+"lo"]),int(r[k+"hi"])
        require(0<=hi-lo<=2 and int(r["minimum_immediate"])>0,"Joint bound enclosure")
        return .5*(lo+hi)/scale
    require(set(by)==set(range(2,501)) and len(tbl)==cert["lengths"]==499 and scale==10**8 and
            cert["q_squared"]=="62499/62500" and cert["price"]==.01 and
            cert["direct_checks"]==sum(m*500-m*(m-1)//2 for m in by)==41791250 and
            cert["turn_examples"]==len(rows(a/"theory/joint_turns.csv"))==15,
            "Missing joint examples")
    for label,cutoff,first in (("point",444,419),("sum",445,265)):
        require({m for m,x in by.items() if int(x[label+"_certified"])}==set(range(first,500)) and
                value(cutoff-1,label+"_")>2>value(cutoff,label+"_"),"Unconfirmed sharp threshold")
    require(all((value(m,"")>1)==(m<=151) for m in by),"Wrong family change")
    data=[]
    for m in (2,8,28,100,151,152,443,444,445,499):
        data.append([m,fmt(value(m,""),5),fmt(value(m,"point_"),5),fmt(value(m,"sum_"),5)])
    return f"""### 真正达到当期最优，再额外检查未来

设动作在已知的线性输入方向上最小化当期真实二次代价。除第一期的动作费以外，试验双方未来都停控。区分两个要求。其一，每一期都要单独不更贵。其二，每个长度的累计代价不更贵，允许用先前节省抵扣后续损失。两者都在每次决策时重新检查。

**在同一类系统上，两种判据保证至多两倍代价所需的最短长度分别为 444 和 445。** 这里总期限为 500，零输入转移的 Lipschitz 上界平方为 62499/62500，单位输入方向的动作价格为 0.01。允许共同外力和输运按预先给定的时间表变化。下表三列是三种不同的构造。第二、第三个数值列分别自 419 和 265 期起，至 499 期都有匹配的上界，给出对应类别的精确最坏值。表中更短长度只列可实现的下界。

{table(["检查长度","每次决策各期严格改善的例子","逐期检查 · 一次动作","累计检查 · 一次动作"],data)}

即使只漏掉最后一项，逐期检查也允许增加约 {fmt(value(499,"point_")-1,2,100)}% 的成本。一次动作的例子允许打平，严格改善可逼近相同上确界。第一列数值来自另一组随长度变化的单频系统。直接积分单独核对了 {cert['direct_checks']:,} 个当期或延续代价。该组从长度 152 起不再亏损，但这不是对其他系统的保证。

在非扩张类上，固定价格 ρ，在真实当期最优且每项被检查代价都改善的条件下，若 m 相对 √H 趋于零，最坏代价比除以 H 趋于 1/(1+4ρ)。若 m 相对 √H 趋于无穷，最坏值与无额外当期裕量的最坏上界之比趋于一。同阶过渡区的逐项检查仍只给出增长量级。下节针对累计检查。时间表构造与恒定外力剪切例的假设不同，也未假设 Turb 满足收缩条件。

[定理、范围与推导](../docs/WAVE10_JOINT_BOUND.md) · [有理数区间](wave10_archive/theory/joint_bound.csv) · [转向检查](wave10_archive/theory/joint_turns.csv) · [独立算术](../paper/wave10/review/joint.py)。

![严格逐期改进和两种检查准则的代价比](wave10_figures/joint_bound.png)"""


def weighting(a):
    effects=rows(a/"evidence/weights.csv")
    entries=rows(a/"evidence/weight_blocks.csv")
    changed=[r for r in entries if r["paired"]!=r["pooled"]]
    switched=sum(r["paired"]!=r["majority"] for r in entries)
    require(len(effects)==12 and len(entries)==384 and len(changed)==1 and switched==10
            and all((int(r["paired"])>=26)==(int(r["pooled"])>=26)==(int(r["majority"])>=26)
                    for r in effects),"Recheck post hoc weighting")
    r,=changed
    require((r["env"],r["reference"])==("turb","direct"),"Unexpected change of block")
    return f"""### 什么算一次胜出

**事后敏感性检查。** 对 C 与每个基线，在相同起点、同一失败规则下，将逐轨百分比差的均值换成先平均成本再除以平均零控制成本。384 个块判定中只有 1 个变化。Turb 上 C 对 D，数据种子 {r['dataset']}、拟合标签 {r['label']}，从 {float(r['paired_pp']):+.3f} 变到 {float(r['pooled_pp']):+.3f} 个百分点。若要求超过一半起点获益，则有 {switched} 个判定变化。两种改法都没让任何一项越过原有的 26 胜门槛。各比较共用轨迹。这里没有追加正式检验。

[逐块结果](wave10_archive/evidence/weight_blocks.csv)与[交叉估计和总数](wave10_archive/evidence/weights.csv)还显示，交叉研究中八个可计算的差值均未变号。Turb 的缺失值仍使其余四项无法报告。第 7 节给出一个两种均值相差很大的精确例子。"""


def flips(a):
    law=read(a/"theory/flips.json")
    pop=law["population"]
    groups=rows(a/"theory/flip_groups.csv")
    paths=rows(a/"theory/flip_scaling.csv")
    require(pop["paths"]==32768 and pop["wins"]==19334 and pop["moment_ceiling"]<.963
            and pop["ties"]==0 and pop["paired_high"]<0<pop["aggregate_gain"]
            and law["physical"]["count"]==pop["paths"] and len(groups)==8
            and float(paths[-1]["mean_V"])>.499 and abs(float(paths[-1]["correlation"]))<.001,
            "Revisit the sign-history example")
    return f"""### 每条轨迹和每单位成本，应该给谁相同权重

保持上一例的初态、输入上限和外力幅度，把 500 个决策期分成 16 段。首段外力固定，以后每段独立等概率取正负号。只用一个点的瞬时观测就能给出唯一真单步最优动作，而且每个动作都严格节省当期费用。整数递推穷举了全部 {pop['paths']:,} 种等可能序列。

**{pop['win_rate']:.2f}% 的序列获益，平均成本下降了 {pop['aggregate_gain']:.2f}%，但逐轨平均收益为 {pop['paired_low']:.2f}%。** 零控制成本最低的八分之一序列就贡献了 {float(groups[0]['paired_contribution']):.2f} 个百分点。独立有放回抽 256 条时，整块平均收益非负的概率小于万分之一。外力符号的抽取间隔约为计分期数平方根的 1.4 倍时，极限下两种平均也给出相反符号。推导改变了系统参数，并排除了特定共振点。

![按零控制成本分组的收益贡献和极限](wave10_figures/sign_aggregation.png)

[有限构造与极限证明](../docs/WAVE10_PHASE_FLIPS.md)｜[数值核查](wave10_archive/theory/flips.json)｜[分组](wave10_archive/theory/flip_groups.csv)｜[二阶矩与相关性](wave10_archive/theory/flip_scaling.csv)。这里的变号外力没有复刻 Jets 或 Turb 的跳变分布。不把该机制当作实际流场的因果解释。"""


def critical_window(a):
    path=a/"theory"
    cert=read(path/"critical.json")
    bounds=rows(path/"critical.csv")
    real=rows(path/"critical_direct.csv")
    large=rows(path/"critical_grouped.csv")
    scale=cert["denominator"]
    keys={(int(r["beta_num"]),int(r["beta_den"]),int(r["length_num"]),int(r["length_den"])):r
          for r in bounds}
    require(len(keys)==len(bounds)==cert["bounds"]==48 and scale==10**9 and
            all(int(r["hi_e9"])-int(r["lo_e9"])==1 for r in bounds),"Transition enclosures")
    require(len(real)==9 and len(large)==11 and
            sum(int(r["checked"]) for r in real)==cert["directly_checked"] and
            sum(int(r["lost"]) for r in real)==cert["direct_lost"] and
            [int(r["m"]) for r in real if r["eligible"]=="0"]==cert["direct_ineligible"]==[32] and
            all(int(r["lost"])==0 and float(r["min_scaled_phase_saving"])>0 for r in large),
            "Missing cumulative violation")
    display=[]
    for u,v in [(1,4),(1,2),(1,1),(2,1),(4,1)]:
        def pair(n,d):
            r=keys[n,d,u,v]
            return f"({int(r['lo_e9'])/scale:.9f}, {int(r['hi_e9'])/scale:.9f})"
        display.append([f"{u/v:g}",pair(1,1),pair(25,26)])
    return f"""### 检查长度接近总期限的平方根时

设 m/√H 趋向正常数，每次动作都达到真实当期最优，每个较短的窗口累计代价都不增加。对允许共同驱动的非扩张系统，最坏代价比除以 H 有一个确定的极限。检查长度取 √H、动作费下界为零时，分开看两个约束只能得到 1，联合计算得到约 0.585。表中是渐近系数的有理数区间，价格按后继状态位移的范数平方计。

{table(["m/√H 极限","价格下界 0","价格下界 0.01"],display)}

这个上界利用两条轨迹的距离增量，一方面受当前输入代价限制，另一方面受此前动作被撤销后的代价限制。两项先加权再取界。达到它的例子在平面内保持半径并压缩角度，用到非线性零输入映射。等号结论没有推广到线性剪切流或固定系统。

如果保留累计检查，并对每个完整窗口单独核对末期代价，最坏渐近系数就能严格收紧。归一化长度为 1 时，价格下界为零的系数上界小于 9/16，价格下界为 0.01 时小于 0.549。另一个[有理数计算](../paper/wave10/review/critical.py)按 256 个区间积分，验证了两处严格不等式。仅单独增加末期约束时，还不知道最优系数。

如果窗口内每一期代价都不能增加，可以用[逐项检查的变分问题](../docs/WAVE10_SEPARATE_LIMIT.md)刻画最优渐近系数。关键是不同撤控历史必须共用同一组零输入映射。逐步撤销动作产生一条曲线，其弦长在平移下不能增加。离散内积矩阵给出逐级收紧的上界，有限维构造能逼近变分极限。归一化长度为 1、完整裕量时，零价格和 0.01 价格的系数分别严格位于 (0.53735, 0.56188) 和 (0.52428, 0.54813)。六组有理数双侧界均使用解析估计，未依赖浮点优化器。达到极限时允许维数和映射随期限改变。实际湍流的零动作演化可能扩大距离，以上系数不能用于估计其风险。

**最坏损失是否依赖非线性。** 在检查长度与期限平方根之比趋向任意正有限常数时，若限制为线性非扩张转移加公共外力，累计与逐期检查的最坏首项系数都会严格下降。在这一极限中，线性转移使撤销动作后的状态差向量之间的内积只取决于撤销长度之差。累计情形若取到一般上界，状态差就必须绕回原方向，违反一个更短的检查。逐期情形使用 24 等分的有理数证书，在同一参数点把仿射局部目标压到 3.10 以下，而一般构造超过 3.12。这两个数字是证明中的局部量。[仿射定理](../docs/WAVE10_AFFINE_LIMIT.md) · [复算平方项](../paper/wave10/review/critical.py) · [直接积分](../tests/test_wave10_affine_limit.py)。

在 9 个有限期限构造上逐步核算 {cert['directly_checked']:,} 个累计窗口。m=32 时有 {cert['direct_lost']} 个不合格，保留该组并标记。其他八组的 {cert['eligible_checked']:,} 个窗口都通过，但其中 {cert['individual_adverse_on_eligible']:,} 个单期收费仍然增加。更大规模的 11 个例子用各阶段的几何和计算，最后一例的比值除以期限为 {cert['grouped_ratio_over_h']:.5f}，相应极限为 {cert['ratio_limit']:.5f}。这些是数学构造，不能解释为独立训练实验或 Turb 的风险估计。

**四种最坏损失的严格排序。** 同一过渡尺度下，非扩张仿射系统只检查每个前缀的累计代价时，所允许的最坏首项系数仍严格高于一般非扩张系统逐期核验的系数。前者可用正交演化加驱动逼近，后者的上界同时使用等长的首尾两段。两类系统中的逐期检查都比各自的累计检查更严格。结论针对随期限变化的系统族，不能决定具体流场上哪种规则的实际平均代价更小。[完整推导](../docs/WAVE10_CRITICAL_ORDER.md) · [精确证书](../paper/wave10/review/ordering.py) · [独立积分](../tests/test_wave10_ordering.py)。

[证明与条件](../docs/WAVE10_CRITICAL_WINDOW.md) · [系数区间](wave10_archive/theory/critical.csv) · [逐步核验](wave10_archive/theory/critical_direct.csv) · [分段计算](wave10_archive/theory/critical_grouped.csv)。

![窗口长度与最坏代价比系数](wave10_figures/critical_window.png)"""


def two_step(a):
    folder=a/"theory"
    v=read(folder/"two_step.json")
    records=rows(folder/"two_step.csv")
    require(v["periods"]==500 and v["squared_contraction"]=="62499/62500" and v["price"]=="1/100"
            and v["pivots"]==v["other_pivots"]==1996 and min(v["smallest_pivot"],v["other_smallest_pivot"])>0
            and v["least_slack"]>1.e-9 and len(records)==1000,"Two-period certificates changed")
    data=[]
    for key,label,support in (("cumulative","两期总和","一次动作达到原上界"),
                              ("separate","逐项节省","平面内每期严格节省"),
                              ("optimum","下一期也在动作段上最优","三维系统中全线最优")):
        lo,hi=(v[key+"_"+k] for k in ("low","high"))
        require(hi-lo<3.1e-7 and lo>1,"Unverified accuracy")
        if key!="optimum":
            seq=[r for r in records if r["test"]==key]
            require([int(r["period"]) for r in seq]==list(range(1,501)) and lo<float(seq[-1]["ratio"])<hi,
                    "Numerical replay not in certified interval")
        data.append([label,fmt(lo,7),fmt(hi,7),support])
    for name in ("proposal_float64","proposal_float32"):
        r=v[name]
        require(r["full"]==r["calls"]==1000 and r["minimum_surplus"]>1.e-9 and r["minimum_extra"]>0,
                "Guarded command changed")
    return f"""### 两期检查的最坏代价能精确到什么程度

固定 H500、自由转移的收缩率平方 62499/62500，以及后继位移平方的价格下界 0.01。三个问题均要求动作相对当前零输入的节省达到完整即时门槛。第一行检验累计至第二期的节省。第二行还要求第二期本身不亏。第三行进一步要求沿零至所选动作的线性响应，第二期零动作代价也在全幅处最小。下表给出最坏代价比的严格下界和有效上界。

{table(["检查要求","下界","上界","下界构造"],data)}

第二行收紧了前节在两期检查下的构造下界。即使第三行的同一个标量动作分别在整条实线上最小化当期代价和下一期停控后的场能量，仍可损失数百倍。后两行的上界由两份有理数证书支持，每份检查 {v["pivots"]:,} 个严格为正的消元主元。最坏比值覆盖一类带外力的系统，对具体流场不提供发生率估计。

![前期动作及两组长期代价比](wave10_figures/two_step.png)

前两幅图是第二行的构造。最后一幅在两个不同的预定系统上比较前两行的比值。另一个平面构造在动作段上可达到 {fmt(v["guarded"],6)} 倍，全部 500 次动作都严格通过实验的数值余量。把预定提案舍入成单精度后，原即时与两期选择代码合计 {r["full"]:,} 次均在五档中选中全幅，最小额外余量为 {float(r["minimum_surplus"]):.4e}。这个设置使用指定提案和线性单频演化，不能保证学得的控制器提出同样的动作。[证明与复核](../docs/WAVE10_TWO_STEP.md) · [逐期记录](wave10_archive/theory/two_step.csv) · [精确读者](../paper/wave10/review/two_step.py)。"""


def fixed_system(a):
    proof=read(a/"theory/fixed_drive.json")
    cases=rows(a/"theory/fixed_cases.csv")
    n=proof["scale"]
    items=proof["systems"]
    require(proof["cases"]==len(cases)==180 and n==10**8 and len(items)==5 and
            {row["law"] for row in cases}=={"rotation","reflection"} and
            all(float(row["fixed_path"])<=float(row["finite_factor"])*(1+2.e-12) and
                float(row["finite_factor"])<=float(row["uniform_factor"])*(1+2.e-12)
                for row in cases),"Bad fixed-system comparison")
    def cost(interval):
        low,up=interval
        require(0<low<=up<=low+1,"Unexpected fixed-system interval")
        return (low+up)/(2*n)
    data=[]
    for t in items:
        x,z=t["controlled"],t["untreated"]
        require(x["sign_changes"]==[x["first_loss"]] and
                t["separate_min"]<=t["separate"]<=t["cumulative"] and
                t["separate_min"]<=t["cumulative_min"]<=t["cumulative"],
                "Fixed plant changed order")
        data.append([t["q_squared"],t["separate"],t["cumulative"],x["first_loss"],
                     fmt(cost(x["ratios"]["500"]),5),fmt(cost(z["ratios"]["500"]),5),
                     fmt(cost(t["limit"]),5)])
    x=items[-1]["controlled"]
    require((items[-1]["q_squared"],items[-1]["separate"],items[-1]["cumulative"],
             items[-1]["cumulative_min"],x["first_loss"])==("62499/62500",267,483,86,710),
            "First bad horizon changed")
    return f"""### 固定同一流场，延长计分期限

令每个零动作转移将状态间距离至多缩至原来的 q 倍，其中 0 < q < 1。每个实际动作满足完整的即时节省条件，动作费不小于 ρ 乘以它造成的后继位移平方。对任意计分期限，**相对零控制的最坏代价比有同一个锐上界**。

$$
  1+\\frac{{q^2}}{{(1-q^2)[1+2\\rho(1+q^2)]}} .
$$

叠加各时刻的两个状态和动作位移，可将上界与实际代价之差乘以常数，写成一个平方和以及收缩、局部节省和动作价格的余量。一个黏性剪切模态、一个对准的点探头和固定外力即可逼近等号。各行是一套固定系统，ρ = 0.01。两条轨迹分别在相同的受控平衡点 X 和相同的零控制平衡点 Z 初始化，每一种初始化下均比较反复行动和全程零动作。表内检查长度和反转时间只针对从 X 出发的情形。

{table(["q²","逐项通过","累计通过","首次转亏","从 X 出发 H500","从 Z 出发 H500","长期极限"],data)}

最后一行中，从 X 出发，每次执行动作会回到 X。试一次动作再停控，等于把之后的自由轨迹整体推迟一期。第 268 期第一次出现新增代价反向，第 484 期单次动作的累计比较第一次反向，第 710 期重复决策的累计代价第一次高过零控制，之后一直亏损。限定为满足完整即时节省的连续动作时，同一个动作对前 86 种检查长度的累计代价也分别最优。它在 H500 仍有正收益，到 H1000 的代价比才达到 {fmt(cost(x["ratios"]["1000"]),7)}。最后一列不能代表有限期实测值。实验中的 Jets 和 Turb 尚无上述收缩界。

[固定参数证明及先例](../docs/WAVE10_FIXED_DRIVE.md) · [精确区间](wave10_archive/theory/fixed_drive.json) · [有限期对照](wave10_archive/theory/fixed_cases.csv)

![固定参数下两种初始化及三个转折点](wave10_figures/fixed_drive.png)"""


def expansion(a):
    from fractions import Fraction
    cert=read(a/"theory/expansion.json")
    data=rows(a/"theory/expansion.csv")
    require(len(data)==cert["examples"]==24 and
            [Fraction(z["slope"]) for z in cert["proof"]]==[Fraction(13,40),Fraction(3,10)]
            and all(float(r["distance"])>float(r["lower"]) for r in data),
            "Two-field lower bound changed")
    table_rows=[]
    for e in ("jets","turb"):
        row=[e.title()]
        for a0 in (0.,1.5,2.,-3.):
            values={r["scheme"]:float(r["distance"]) for r in data
                    if r["env"]==e and float(r["amplitude"])==a0}
            require(set(values)=={"low","wide","fine"} and len({fmt(x,6) for x in values.values()})==1,
                    "Unexpected rounding difference between the three schemes")
            row.append(fmt(values["low"],6))
        table_rows.append(row)
    return f"""### 黏性是否足以保证两条轨迹靠拢

即使每条轨迹各自都耗散，两条轨迹的距离仍可增长。取二维周期涡量场，以 −sin(x) sin(2y) 为中心，分别加减 (cos(x) + cos(2y))/2。两条轨迹的初始均方根距离为 1，各自的初始涡量平方均值的一半为 1/4。平移坐标即可匹配常值外力的两个相位。

当黏度在 0 至 0.01 之间，且共同外力的幅度绝对值不超过 2 时，经过任意 0 至 0.1 之间的正时间 t，这对初态的距离严格大于 1 + 13t/40。幅度上限放宽至 3 时，下界为 1 + 3t/10。证明以四阶时间多项式包住轨迹误差，逐项计算到八阶的余项。结论覆盖光滑解与方形频率截断至少为 10 的精确时间演化。

{table(["物理周期","幅度 0","幅度 1.5","幅度 2","幅度 −3"],table_rows)}

表中为独立计算的周期末距离。每项均用三组空间和时间设置，六位小数一致。此例直接否定全局非扩张假设。能否在具体反馈路径上使用较弱的不等式，还要对实际访问的状态配对检查。解析解的证明没有给出反馈失效率，也没有给数值积分器提供全局精度保证。

[傅里叶推导](../docs/WAVE10_EXPANSION.md) · [有理数余项](wave10_archive/theory/expansion.json) · [24 次积分](wave10_archive/theory/expansion.csv) · [实测路径的检查方案](../docs/WAVE10_SEPARATION_PROTOCOL.md)"""


def preview(a):
    from fractions import Fraction
    cert=read(a/"theory/preview.json")
    plans=rows(a/"theory/preview.csv")
    path=rows(a/"theory/preview_paths.csv")
    growing=rows(a/"theory/preview_scaling.csv")
    require(len(path)==len(plans)==cert["strict_steps"]==500 and len(growing)==56 and
            cert["first_loss"]==20 and cert["first_below"]==43 and cert["best"]==50 and
            Fraction(cert["planned_upper"])<1 and cert["planning"]["planned_commands"]==62625000 and
            all((Fraction(r["ratio_lower"])>1 if j<=42 else Fraction(r["ratio_upper"])<1)
                and int(r["lookahead"])==j for j,r in enumerate(plans,1)) and
            all(float(r["local"])>0 and (float(r["ratio1"])>1)==(j>=20) for j,r in enumerate(path,1)),
            "Incorrect preview signs or feasibility")
    effects=[]
    for m in (1,2,4,10,20,42,43,50,500):
        ratio=float(plans[m-1]["ratio_lower"])
        effects.append([m,fmt(ratio,6),fmt(100*(1-ratio),5) if m<500 else "正，低于 4×10⁻¹⁹",
                        fmt(plans[m-1]["max_planned"],5)])
    return f"""### 单频受迫剪切流需要预测多远

取一个空间频率、单一执行器和恒定外力。零控制让流场保持在平衡点。控制器知道全部动力学和外力，计算未来 m 期真实代价的最优解，只执行首个动作，每期重新计划。末端不加额外代价，临近计分结束时也保持预测长度。单步策略只看一个无噪声测点就能真最优，多步规划给定真状态。

**单步最优第一期节省 {100*(1-cert['first_ratio']):.2f}%，每一步相对当前状态的零动作都严格节省，却从第 20 期起累计亏损。** H500 总代价 {cert['greedy']:.4f}，不施加控制为 {cert['untreated']:.4f}。原本抵消正弦外力的是余弦分量的输运。控制器反复压低这个分量，让正弦模态逐渐积累。自由演化和单步最优闭环的线性部分都严格收缩。初态和标量读数各容许 0.001 范围的误差时，仍逐步节省，代价比超过 180。

{table(["每次预测期数 m","H500 代价比","收益 (%)","规划中动作幅度最大值"],effects)}

固定这个系统检查 m 从 1 到 500 的全部整数。预见 43 期首次超过零控制，50 期的滚动规划表现最好。预测 500 期时，反复重算所得的极小正收益在双精度下难以辨认。若只求解一次、按原计划执行 500 期，收益为 {100*(1-cert['execute_entire_plan']):.4f}%。表中幅度取浮点值。全部 6,262.5 万个计划动作另经区间核算，保守上界 {cert['planned_upper']}，故加单位限幅不改变有限例中的解。16 和 32 点空间网格各用四种子步数重算了单步控制。

对这族系统，让黏性、平流速度和外力随计分期限 H 改变。固定任一 m，总代价比渐近为正数 Cₘ 乘以 H。若 m 发散但比 √H 增长慢，比值渐近为 H/(4m²)。取 m/√H → c > 0，比值趋于 coth²(2c)。这些极限适用于无约束精确滚动优化。实验比较里没有用它们选择超参数。均衡点已知时，加上线性末端项可精确还原跟踪代价，从均衡点起最优解就是零动作。这一思路在经济型 MPC 中已有先例。[定理、已知背景与证明](../docs/WAVE10_PREVIEW.md) · [所有预测长度](wave10_archive/theory/preview.csv) · [轨迹](wave10_archive/theory/preview_paths.csv) · [变化尺度](wave10_archive/theory/preview_scaling.csv) · [区间核算](wave10_archive/theory/preview.json)。

![恒定受迫剪切流上的预测长度、收益和极限](wave10_figures/preview.png)"""


def forced(a):
    proof=read(a/"theory/forced.json")
    exact=rows(a/"theory/forced.csv")
    noisy=lookup(rows(a/"theory/forced_causal.csv"),"policy period")
    check=proof["causal"]
    from fractions import Fraction
    baseline=check["proportional_caps"]
    require([p["warmup"] for p in baseline]==[3,0] and
            all(p["area"]=="1" and Fraction(p["upper_percent"])<15 for p in baseline) and
            len(exact)==1500 and len(noisy)==2500 and check["exact_coincidence_reset"] and
            all(r["gap_low"]==r["gap_high"] for (policy,_),r in noisy.items() if policy=="robust"),
            "Lost a forced certificate")
    data=[]
    for p,name in (("clip","逐期裁剪"),("half","裁剪后半幅"),("quarter","裁剪后四分之一"),
                   ("reset","保留回归动作"),("robust","再加误差惩罚")):
        line=[name]
        for h in ("20","50","100","200","500"):
            w=noisy[p,h]
            x,y=(float(w[k]) for k in ("gain_low","gain_high"))
            line.append(fmt(x,3) if x==y else f"[{math.floor(x*100)/100:.2f}, {math.ceil(y*100)/100:.2f}]")
        data.append(line)
    return f"""### 受迫系统中，限幅改变了结论

[完整证明与代码](../docs/WAVE10_FORCED.md)考虑时变仿射动力学、列满秩执行器、闭凸动作集和任意加性驱动。对真实逐期最优动作，要保证每个前缀累计代价都不高于零控制，三个条件合起来充要。执行器造成的偏离经下一次传播后仍在下一步输入像空间内。代价差分解中的二次矩阵半正定。对所有可能历史，下一步精确回到零控制轨迹所需的动作始终可行。对每期剩余幅值为 q 的单模态收缩和固定对称限幅，所有期限都满足的分界是 |q| ≤ 1/2。

取 q = 0.9、动作上限 0.1、努力代价 0.01u²，从零开始重复驱动 (1.028, 0.101, −1.129)。当前驱动已知时，限幅的一步最优动作每期都降低局部代价。H20 收益 +29.49%，H500 为 −17.12%，第 75 期起每个期限都亏损，长期平均收益为 {fmt(proof["exact_limit"]["gain_limit"])}%。两种二维离散网格合计 {sum(r["comparisons"] for r in proof["spatial"]):,} 个前缀符号全部符合精确解。仅要求下一期回到零控制轨迹的动作仍然可行，H500 为 +16.40%。

![限幅和回到无控制轨迹的可行性](wave10_figures/forced.png)

进一步隐去全部外力数值，只告知周期为三。策略前三期不用动作，之后用过去的单点观测和历史命令恢复同相位外力。下表是每次归一化读数误差绝对值均不超过 0.02 时的**确定性包络**，单值表示所有允许的误差序列都产生相同结果。收益单位为百分比。

{table(["因果策略","H20","H50","H100","H200","H500"],data)}

即使从第一期提供精确的当前场和驱动，对任意固定比例反馈 u = clip(−ky, ±a)，其中 y 是当前无控制后继，0 ≤ k ≤ 1，0 ≤ a ≤ 0.1，H500 收益仍严格低于 15%。用向外取整的区间证明覆盖全部参数，含相同三期零动作和直接启动两种设定。基准覆盖改变常数动作代价权重和裁剪前后缩放。回归策略使用动作历史，未与任意动态控制器比优。

两个回归规则在此驱动上完全相同，误差惩罚没有独立增益。一般性结果要求投影估计误差有已知上界，或以二次余量限制超出误差半径产生的累计损失。固定对齐探头、已知周期、有限噪声和封闭的输入像都属于构造系统。实际二维湍流、一般测量噪声及训练后的网络没有这些保证。

"""


def completion(a):
    data=lookup(rows(a/"evidence/completion.csv"),"split env arm")
    require(len(data)==24,"Incomplete sensitivity panel")
    result=[]
    for key,name,missing,threshold in [("cross","交叉",1,181),("block","独立",1,1079)]:
        for arm in ["contrast","state","direct","fir"]:
            row=data[key,"turb",arm]
            m=missing if key=="block" or arm=="contrast" else 0
            require(int(row["missing"])==m and int(row["ordinary_mean_available"])==int(not m)
                    and float(row["best_block_sup_hi"])<0,"Turb completion status changed")
            if arm=="contrast":
                require(int(row["starts_to_positive"])==threshold,"Recheck the start threshold")
            result.append([name+" · "+NAMES[arm],m,
                          *[fmt(row[measure+"_sup_hi"],3) for measure in ("mean","best_block","cvar10")],
                          row["starts_to_positive"]+"/"+row["starts"],row["groups_to_positive"]+"/"+row["groups"]])
    bounds=lookup(rows(a/"evidence/completion_pairs.csv"),"split other")
    from decimal import Decimal,ROUND_FLOOR,ROUND_CEILING
    def extremes(key,arm):
        q=bounds[key,arm]
        require(int(q["unbounded_below"])==(key=="cross") and q["env"]=="turb","Wrong paired range")
        def outward(s,mode):
            return str(Decimal(q[s]).quantize(Decimal("0.001"),rounding=mode))
        low="(−∞" if key=="cross" else "["+outward("inf_lo",ROUND_FLOOR)
        return low+", "+outward("sup_hi",ROUND_CEILING)+"]"
    paired=[["C − "+NAMES[arm],extremes("cross",arm),extremes("block",arm)]
            for arm in ("zero","state","direct","fir")]
    raw=lookup(rows(a/"replication/comparison_effects.csv"),"environment left right metric")
    cd=raw["turb","contrast","direct","cost_change"]
    require(len(bounds)==8 and all(float(bounds[s,"direct"]["sup_hi"])<0 for s in ("cross","block")),
            "Revisit the paired sensitivity conclusion")
    return f"""### 缺失值能否单独改变结论

只要受控代价非负且零控制代价严格为正，每个收益就至多为 100%。保留全部有效代价，把无效比值的收益上限放宽到 100%，可以给出有限样本均值及尾部均值的上确界。交叉组缺一个分子，独立组四种方法共用同一个缺失分母。这个放宽忽略了已经支付的代价，甚至允许一个有限分母任意大。下表按最近的 0.001 个百分点显示。原始均值和判决均维持不变。

{table(["Turb · H500","缺失","均值上确界 %","最好一组 %","CVaR10 上确界 %","需改动起点","需改动整组"],result)}

最后两列分别计算两种干预。允许把任意完整起点下所有拟合的收益提高到 100%，或按整个数据集和独立块一起提高。先改动与 100% 差距最大的起点或组，达到严格正均值所需的最少改动数如表。交叉组 C 至少要改动 181 个起点，但改动一个完整数据集就可能越过零，因此对单条异常的稳健性不等于跨数据集稳定性。两条单臂上界相减无法约束配对差，重新积分也可能改变全部记录。详见[推导](../docs/WAVE10_COMPLETION.md)和[向外舍入的结果](wave10_archive/evidence/completion.csv)。

**保留 H200 前缀后，可以直接对配对差求界。** 将缺失的最终代价记作 x。每期代价非负。交叉组的 x 是 C 代价，至少 2,755.36，配对差随 x 下降。独立组的 x 是共同零参考，至少 1,780.38，两个已知控制代价之差除以 x 后趋近零。表内为固定其余记录所能达到的范围闭包，向外舍入到 0.001 个百分点，无统计置信度含义。

{table(["Turb · 收益差","交叉条件范围","独立条件范围"],paired)}

两组都不能仅靠补全这一条异常让 C 胜过 D。独立组 C 对 S 和 FIR 的优势在这个假设下保留，交叉组仍无法定向。独立组 C 相对 D 多付原始代价 {point(cd)}，这里按完整块重采样，不使用零参考。见[前缀](wave10_archive/evidence/prefixes.csv)、[成对界](wave10_archive/evidence/completion_pairs.csv)和[代价配对结果](wave10_archive/replication/comparison_effects.csv)。"""


def opening(partial,a):
    state="阶段报告" if partial else "研究报告"
    note=(
        "> 本版只读已发布且可复核的结果。各项补充研究均在全组完成后纳入，已发布数量见第二节。本轮反方审读范围见第十节。"
        if partial else
        "> 本版包含完整研究清单与单列的技术复核。所有确认性结论以各自锁定的比较及失败规则为准。第十节单列反方评审。")
    return f"""# Wave-10 {state}｜部分观测 PDE 控制中，单步节省何时伴随长期损失

{note}

## 结论速读

**研究裁决。** 保留系统评测与机制研究路线。把“降低单步真实代价能否保证长时获益”作为论文问题。冻结新的架构搜索。现有实验没有证明耗散残差、任务加权观察器或某个规划器能在两个独立任务上稳定超越强对照。

**本轮新增。** [1,536 项独立确认](../docs/WAVE10_RISK_CONFIRMATION.md)中，两项物理反转与真场规划对照各有 32/32 个拟合块达标。Turb 在真实单步筛选下的收益从 −16.07% 变为外力减半后的 +10.49%，Jets 从 +54.31% 变为相位固定后的 −10.56%。五项事前预测都未通过。此前的主档案、另行确认和本轮开发检验分别记账。第六节含八项检验、控制成本、预测与加密结果。第十节为独立反方模拟审读。

| 任务 | 锁定结果 | 对研究目标的判定 |
| --- | --- | --- |
| KS | C 在 500 期节省 97.23%，八帧线性回归已节省 96.38%。C 在 32 个新块中仅 9 次胜 D | 相对零控制恢复正收益，接近强基线。已知物理控制器进一步缩小学习方法的解释空间 |
| Jets | C 节省 52.16%，比 S 多 1.41 个百分点。交叉组的 10,240 个组合未见无效代价 | 独立组 C 在多跳变下观察到 0/8,192 次失败。32 块的单项 95% 上界为 8.94%。{followups.precision_short(a)}固定负载另列 |
| Turb | C 的两个 H500 均值都因单条异常而缺失。半步积分时节省 −19.28%。独立组中 31/32 个块多数初态有局部净节省且全程亏损 | 原始方法没有达到长期正收益目标。换传感器和负载先验后的改善单列。仅补全缺失代价也无法让 C 胜过 D |
| 外部 | 直接反馈 D 在 Burgers 和 Allen–Cahn 改善长期原生代价，ControlGym KS 对零控制缺乏稳定优势 | 能部署到其他离散系统。没有验证通用的结构优势或冻结权重跨系统泛化 |

C 和 S 都从观测历史预测低维状态，C 额外关注动作方向的二次代价，S 只拟合状态。D 直接预测控制坐标。FIR 是有限历史线性回归。四者使用相同的限幅与任务内固定缩放。pH 是独立的耗散动力学与模型预测控制方案。C、S、D 的比较不直接测量 pH 的贡献。

**读数方法。** 正收益表示相同起点下比零控制少付代价。两种方法的收益差按百分点给出。胜出次数以独立重训的整块为单位。估计均值、通过频率检验、出现报警和模型传播有界分别回答不同问题。所有表都保留负值与不可计算项。补充阅读可从[协议与结果索引](../docs/WAVE10_CLAIM_MAP.md)、[失效诊断](../docs/WAVE10_FAILURE_DIAGNOSIS.md)或[复现说明](../docs/WAVE10_REPRODUCTION.md)进入。"""


def shear(a):
    meta=read(a/"shear/validation.json")
    audit=rows(a/"shear/audits.csv")
    policy=lookup((r for r in rows(a/"shear/policy.csv") if r["horizon"]=="500" and r["phase"]=="mean"),
                  "scheme axis amplitude info rule")
    panel=rows(a/"shear/orientation.csv")
    effects=lookup((r for r in panel if r["info"]=="noisy" and r["rule"]=="reset"),
                   "scheme amplitude horizon")
    require(meta["solver_periods"]==8856000 and meta["jobs"]==len(audit)==24 and
            meta["directional_tests"]==0 and len(panel)==1080 and len(effects)==45 and
            len(policy)==696 and not any(int(r[k]) for r in audit for k in ("monitor","nonfinite","physical")),
            "Check shear panels")
    rows_out=[]
    for amp,label in (("0.0625","1/16"),("0.25","1/4"),("1.0","1")):
        t=effects["fine",amp,"500"]
        refs=[policy["stokes","transverse",amp,"noisy",name] for name in ("reset","plan")]
        off=float(refs[0]["gain"])-float(refs[1]["gain"])
        require(abs(off-float(t["parallel"]))<1.e-9,"Check the suppressed-advection control")
        rows_out.append([label,fmt(t["parallel"],3),fmt(t["transverse"],3),
                         fmt(t["change"],3)+f' [{fmt(t["lo"],3)}, {fmt(t["hi"],3)}]',
                         fmt(effects["low",amp,"500"]["change"],3),
                         fmt(effects["wide",amp,"500"]["change"],3),fmt(off,3)])
    r=effects["fine","0.25","500"]
    arms=[policy["fine","transverse","0.25","noisy",key] for key in ("reset","plan")]
    sig=sum(float(t["transverse"])>0 for t in effects.values())
    return f"""### 旋转背景流会改变重置和规划的排序吗

[事先锁定的对照](../docs/WAVE10_SHEAR_PROTOCOL.md)在同一位置观测涡量。将平衡背景流与维持它的外力一起旋转，初始能量、控制形状与执行器约束固定。七条规则均先空转三期，每期的控制代价系数为 0.01。三步规划精确求解标量模型的有限时域二次问题。只在平行背景上，受控模态与外界的非线性平流耦合恒为零。24 项共 {meta["solver_periods"]:,} 个计分周期，未见告警。

下表是有噪单点读数下，普通重置减三步规划在第 500 期的收益差，单位为百分点。变化量是横向减平行。细网格每边 128 点，谱截断 42，每期 80 步。宽谱使用 40 步。粗网格每边 64 点、截断 21、每期 40 步。关掉平流采用粗网格、横向背景。先按各初相位的零控制代价归一化，再等权平均。配对百分位区间来自 32 条完整测量噪声历史的 20,000 次重采样。三种相位与不同求解器不增加独立样本数。

{table(["背景幅值","平行","横向","变化与区间","粗网格变化","宽谱变化","关掉平流"],rows_out)}

幅值 1/4 时，横向背景使普通重置与规划的收益分别为 {ci(arms[0],"gain")}% 和 {ci(arms[1],"gain")}%。最差一成均值为 {fmt(arms[0]["cvar10"])}% 和 {fmt(arms[1]["cvar10"])}%。旋转前后原始节省差改变 {fmt(r["saving_change"],3)}。传播位移残差在上述收益差变化中贡献 {fmt(r["transport"],3)} 个百分点，其余项部分抵消。这是两条实际路径上的代数分解。不能把某一项等同于单一物理原因。

切换背景后，五个期限、三种幅值和三套求解器中，普通重置在 {sig}/45 个横向均值中超过规划。幅值 1 时，重置与普通裁剪的差约为 −0.009 个百分点，区间跨零。无噪声、幅值 1 时，重置相对规划的符号也随空间分辨率改变。七条规则和信息条件事先指定，强调这对策略及其交互差属于事后分析，没有新增方向检验。[完整解释](../docs/WAVE10_SHEAR_RESULTS.md) · [逐相位结果](wave10_archive/shear/policy.csv) · [配对差](wave10_archive/shear/paired.csv) · [全部交互差](wave10_archive/shear/orientation.csv) · [数值审计](wave10_archive/shear/audits.csv)。

![同能量平行背景与横向背景的策略比较](wave10_figures/shear.png)"""


def limitations():
    return """## 8　失败实验、局限和不确定性

| 可能误判 | 用什么检查 | 仍然不能断言什么 |
| --- | --- | --- |
| 潜空间能量有界即可稳定控场 | 逐步分解传播与观测更新，真实 PDE 用固定动作重放并改变积分步长 | 早期物理报警不能定位全部上游原因，离散潜变量能量不等价于真实场能量 |
| 使用固定滤波就能长期改善 | 同一个 checkpoint 上替换增益，分开首帧、历史和其余帧，在共同候选上核对 | 原始 E9 比较含重训差异。开发筛选中的排序反转没有产生跨任务优势 |
| 优化器越强越好或越差 | 比较同一路径的候选与独立重启后的真实闭环，在四个模型上平移保守项 | 更新次数也改变学习率与后续访问状态，多项筛选仅一个拟合和 16 条路径 |
| 学习模型均优于线性 | 同时保留确定性 FIR、直接反馈、历史辨识、解析控制和不同正则化强度 | 输入、可用物理知识、监督预算及推断开销并非处处匹配，不能合成总排名 |
| 同一强迫技巧可以迁移 | 分开阵列、读出、方向、动作幅度和强迫持续性 | 相位校准依靠特定周期。原始 Jets 的参考也会发散。两个二维系统在物理与代码上相关 |
| 配对符号等价于平均效应 | 单独报告均值、完整块的频率与所有失败路径 | 32 个独立块的成功概率不直接给出任意单条轨迹的成功概率 |
| 很多轨迹消除了不确定性 | 固定训练标签和数据集层级，另保留独立重拟合 | 交叉组只有五份独立数据。二十万次以上的路径调用仍可能共用同一组外力或同一拟合 |
| 更换积分器即可证明物理因果 | 固定时间、轨迹或控制律，分别改变时步、频带和反馈 | 延长时间后逐点路径会分离。全体发生率接近仍可来自不同初态。没有连续极限或真实设备证明 |
| 公开锁定就是外部双盲 | 记录查看顺序、数据身份、版本及事后诊断 | 项目团队能访问运行设备，没有独立第三方保管测试集。后续提出的新问题需要单独解释 |

完整候选池的遗憾在部分状态无法定义，截小候选池会改变问题。有限状态的梯度对齐、费用预测误差、动作排序与谱分量是诊断量。用这些量挑选成功窗口后报告闭环胜率会产生偏差。本报告保留统一时间段、逐轨分母及缩减组的真实覆盖范围。没有把未执行的全因子组合记作负结果。"""


def novelty():
    return """## 9　新颖性与最接近的反证

[十类文献核对](../docs/WAVE10_RELATED_WORK.md)记录原文、代码及实验环境。[新颖性审计](../docs/WAVE10_NOVELTY_AUDIT.md)给出直接竞争工作。这里按最容易出现过度主张的地方归纳。

| 可以借鉴的既有结论 | 本项目还能回答什么 |
| --- | --- |
| [NAPI-MPC](https://proceedings.mlr.press/v283/li25d.html)已有结构化 PDE 预测控制，[DA-MIRL](https://arxiv.org/abs/2506.01755v3)研究部分观测流场 | 在共享表示、输入和计算预算的子矩阵内拆开传播、同化和规划。对照显示这些因素的贡献会随任务和时域改变 |
| [VAML](https://proceedings.mlr.press/v54/farahmand17a.html)、[Lambert 等](https://proceedings.mlr.press/v120/lambert20a.html)和 [LQGNet](https://arxiv.org/abs/2210.12803)已经指出预测或估计误差与控制代价可以分离 | 同一批起点上引入更强的真实后继比较、撤控和反号动作干预。对照 D 和有限线性历史检验是否需要完整状态 |
| [Bertsekas](https://www.mit.edu/~dimitrib/ADP-MPC.pdf)的基础策略展开利用后续代价。[Hinze](https://doi.org/10.1137/S036301290241246X)已研究流体的瞬时反馈 | 固定单步控制规则，改变实际计分期限。刻画局部比较对所有可接受动作何时足够，进一步限制到真实贪心策略时阈值怎样改变 |
| [参考调节](https://www2.et.byu.edu/~beard/papers/library/gilbertKolmanovsky02.pdf)和[预测安全过滤](https://arxiv.org/abs/1812.05506)已有未来可行性的思想 | 对限定的加性驱动系统给出逐期真最优相对零控制的条件，以及一维可核算的反例和修正。它不保证一般状态安全 |

**优先主张可精确检验的边界及其在控制评测中的用途。** 能量估计、离散中点、对比动作、加权损失、滤波、重采样和局部收益可能失真均有先例。现有检索不能证明首创。特别需要控制理论同行核对有限期限充要条件与标准二次控制结果的关系。"""


def route():
    return """## 11　投稿判断与剩余问题

**推荐系统评测和机制论文，贡献类型优先考虑 Negative Results。** 拟题 *When One-Step Savings Increase Long-Run Cost in Partially Observed PDE Control*。论文应首先让读者分辨三个命题，即累计局部节省为正、每一步都非劣、每一步都真正最优。数学条件和实验干预分别指明它们能推出什么。若正文改为以审计方法及跨实现复核协议为主，可按 [ICML 贡献类型说明](https://icml.cc/Conferences/2027/ContributionTypes)重新衡量 Datasets, Evaluations and Benchmarks。两者中只选择与主贡献相符的一项。

**理论作为备选。** 固定线性系统的最坏界与单次动作的窗口反例需单列证明和优先权审核。中长期实证干预只限本轮任务与既定离散化。

**方法路线暂缓。** 不按某一项胜率、半步时钟、局部阵列、已知物理控制器或合成例改选主方法。若要恢复方法主张，应先冻结部署信息、监督和交互预算，在两个新的独立任务上让同一策略同时通过长期成本、尾部风险、异常与强对照。现有独立组已被查看，不能回用作下一轮盲测。

**交稿前的人工责任。** 核对理论优先权和反例的适用空间，逐项核对引用、作者贡献、利益冲突、实验权限、第三方代码分发和 AI 使用披露。公开仓库带有身份信息。匿名评审材料要单独去标识并复查元数据。按[作者说明](https://icml.cc/Conferences/2027/AuthorInstructions)、[征稿页面](https://icml.cc/Conferences/2027/CallForPapers)和[作者 AI 政策](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)核对最新版本。项目内部冻结日为 2027 年 1 月 8 日，征稿页面列出的摘要与全文日期分别为 1 月 14 日和 1 月 22 日，均按 AoE。未向会议提交任何材料。"""


def reproduction(partial):
    extra=("" if partial else "python scripts/build_wave10_feedback_packet.py\n"
                              "python scripts/build_wave10_intervention_packet.py\n"
                              "python scripts/build_wave10_distance_packet.py\n"
                              "python scripts/build_wave10_charge_packet.py\n"
                              "python scripts/build_wave10_field_packet.py\n"
                              "python scripts/check_wave10_refit_inputs.py\n"
                              "python scripts/check_wave10_rehearsal.py\n"
                              "python scripts/build_wave10_precision_packet.py --with-width\n"
                              "python scripts/build_wave10_crossing_packet.py --workers 4\n"
                              "python scripts/build_wave10_native_packet.py\n"
                              "python scripts/build_wave10_device_packet.py\n"
                              "python scripts/build_wave10_replay_packet.py\n"
                              "python scripts/build_wave10_seed_packet.py\n"
                              "python scripts/check_wave10_multiplicity.py --packet output/review/multiplicity-audit.zip\n"
                              "python scripts/build_wave10_review_bundle.py --existing output/review --workers 4\n")
    flag=" --partial" if partial else ""
    inputs="" if partial else " --with-refits"
    return f"""## 12　复现实验与统计

使用包含历史提交的完整克隆，在仓库根目录执行。先安装与设备兼容的 PyTorch，再按[依赖列表](../requirements-wave10.txt)准备隔离环境。使用[复现说明](../docs/WAVE10_REPRODUCTION.md)区分离线证据核对和重新训练。{"当前命令仅验证已发布部分。" if partial else "完整核对会重算清单关联和独立检验。"}

**本轮八项确认。** 前三条只需紧凑档案。要从逐起点重算 20 张表，给第二条加上 `--starts output/review/risk-starts.zip --workers 4`。第四条另查 2,048 对独立积分，增加同一 `--starts` 路径可追到原始数组。复算始终要求新输出目录。

~~~bash
python -B -m scripts.verify_wave10_registration_source
python -B -m scripts.verify_wave10_confirmation --out output/verify-blocks
python -B -m scripts.verify_wave10_confirmation_training
python -B -m scripts.verify_wave10_confirmation_rk
~~~

**原清单的一键复算。** 在临时目录重建受支持的统计表和图，按键、种子、计数、判决和浮点容差检查。它不启动训练。

~~~bash
python scripts/reproduce_wave10.py --statistics --workers 8{flag}
~~~

**离线复核和 CPU 小示例。** 第一条生成一个经过隔离运行验证的离线包。第二条提取已固定版本的求解器和学习代码，使用新的示例数据在 CPU 上完成三个环境的闭环回放和一组 Jets 特权干预演练。[示例说明](../paper/wave10/review/SIMULATION.md)列出输入、输出和完整规模选项。演练结果不进入论文统计。

~~~bash
python scripts/build_wave10_supplement.py{flag}
python scripts/build_wave10_example.py --check
~~~

**重建报告、分项复核及全量调度计划。**

~~~bash
python scripts/build_wave10_report.py{flag} --check
python scripts/build_wave10_input_packet.py --verify results/wave10_archive/evidence/input_replay.json --packet output/review/inputs.zip{inputs}
python scripts/build_wave10_review_packet.py
python scripts/build_wave10_path_packet.py
python scripts/check_wave10_rotation.py --packet output/review/rotation-audit.zip
{extra}python -I paper/wave10/review/bounds.py output/review/primary-audit.zip --prefixes results/wave10_archive/evidence/prefixes.csv
python -I paper/wave10/review/majority.py output/review/paths-audit.zip
python -I -S paper/wave10/review/check_shear.py
python -I -S paper/wave10/review/margins.py
python -I -S paper/wave10/review/preview.py
python -I -S paper/wave10/review/driven.py
python -I -S paper/wave10/review/rollout.py
python -I -S paper/wave10/review/windows.py
python -I -S paper/wave10/review/joint.py
python -I -S paper/wave10/review/critical.py
python -I -S paper/wave10/review/ordering.py
python -I -S paper/wave10/review/two_step.py
python -I -S paper/wave10/review/contraction.py
python -I -S paper/wave10/review/expansion.py
python -I -S paper/wave10/review/flips.py
python -I -S paper/wave10/review/horizons.py
python -I -S paper/wave10/review/ratio.py
python -I -S paper/wave10/review/transport.py
python -I -S paper/wave10/review/earlier.py
python scripts/replay_wave10_supplements.py --with-core --with-veto --with-shear --with-margin --with-charge --with-precision --with-native
~~~

**一键重跑训练与模拟。** 以下示例需要 Linux、兼容计算环境、充足空间和分配给自己的八张卡。新目录须在仓库外且尚不存在。中断后沿用同样的设置并追加 `--resume`。训练重跑和公开记录的统计重算是两个不同步骤。

~~~bash
python scripts/reproduce_wave10.py --simulate --run-root /scratch/pde-run --cards 0 1 2 3 4 5 6 7 --workers 24
~~~

上述模拟命令按[模拟清单和依赖顺序](../docs/WAVE10_SIMULATION_REPLAY.md)提取 41,928 项研究作业的对应代码。另有 [2,075 项技术核查](../docs/WAVE10_TECHNICAL_INDEX.md)，按各自来源复算，未加入独立样本分母。[平台差异](wave10_archive/runtime/README.md)记录不同算术库的浮点偏差。现有证据不保证换硬件重新训练会逐位相同。新运行保留自己的清单，不覆盖此处数字。"""


def validate(text,root):
    sections=list(map(int,re.findall(r"^## (\d+)　",text,flags=re.MULTILINE)))
    require(sections==list(range(1,13)),"Missing, repeated or misplaced section")
    require(not re.search(r"\b(?:TODO|FIXME)\b|\|\s*(?:nan|[+-]?inf|None)\s*\|",text,flags=re.I),
            "Unresolved value")
    require(text.count("~~~")%2==0,"Incomplete code block")
    for name in re.findall(r"\]\(([^)]+)\)",text):
        if name.startswith(("https://","#")):
            continue
        path=(root/name.split("#")[0]).resolve()
        require(path.is_relative_to(root.resolve().parent) and path.exists(),f"Missing report link {name}")
    for paragraph in text.split("\n\n"):
        if paragraph.startswith("| "):
            lines=paragraph.splitlines()
            require(len(lines)>=3 and all(line.endswith("|") and line.count("|")==lines[0].count("|")
                                          for line in lines),"Damaged table")
    return text


def report(root,partial):
    a=root/"wave10_archive"
    scope=setup(root,partial)
    review="""## 10　独立反方模拟审稿

**评分 7/10，弱接收，信心 4/5。** 独立审查者从块级资料和匿名逐起点数据分别复算八项检验，另检查预测时序、支付时钟、704 组零控制参照、理论和复现材料。没有发现要求重跑八项的阻断性错误。该分数是内部模拟。审查未重训、未重跑求解器或核实全部优先权，开始审读时附录还不含 2,048 对独立 CPU 区间测试。详见[审查记录和修订](../docs/WAVE10_FINAL_REVIEW.md)。

**主要反对意见。** 局部筛选接受时才严格省费，拒绝打平。真场对照同时改变信息、首动作可行域和实际努力。第 50 期的脉冲在网格加密时经常换号。高总体 AUROC 可能主要反映工况间的事件率差。未见条件的联合判断依赖组平均的计算顺序。即便数值核验无误，也不能把固定系统上的最坏界搬到任意受迫流场。

**采取的修订。** 正文限定固定算子与信息权限，补充单脉冲和联合的差额、未通过的预测及网格敏感性。附录列出 35 个逐条件预测、训练报警、计算耗时和独立子步核验。匿名复核材料增加了规划和数值计算对照。所有注册结果保持原始分母。"""
    parts=[opening(partial,a),historical(a),scope,followups.technical(a),inputs(a),followups.stream_inventory(a),training(a),followups.dev_replay(a),followups.actuation(a),followups.platform(a),
           primary(a),followups.block_risk(a),followups.precision(a),followups.width(a),followups.rehearsal(a),followups.feedback_pair(a),followups.host_feedback(a),completion(a),weighting(a),mechanism(a),
           ablations(a),risk.tables(root),continuation(a),margins(a),followups.veto(a),followups.crossing(a),followups.drive_signs(a),followups.margin(a),followups.charge(a),followups.field_case(a),followups.separation(a),
           ks(a),persistence(a),signed(a),followups.feedback(a),resolution(a),external(a),followups.native_checks(a),followups.epoch_replay(a),followups.multiplicity(a),
           theory(a),ratio(a),transport(a),earlier(a),local_margin(a),driven(a),rollout(a),window_bound(a),joint_bound(a),critical_window(a),two_step(a),fixed_system(a),expansion(a),preview(a),flips(a),forced(a),shear(a),limitations(),novelty(),review,route(),reproduction(partial)]
    return validate("\n\n".join(s.strip() for s in parts if s.strip())+"\n",root)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    p.add_argument("--partial",action="store_true",help="Read only the released cohorts")
    p.add_argument("--check",action="store_true",help="Compare the generated report without writing")
    args=p.parse_args()
    dst=args.out or args.results/"wave10_analysis_report.md"
    text=report(args.results,args.partial)
    if args.check:
        require(dst.read_text(encoding="utf-8")==text,"Published report differs")
    else:
        dst.write_text(text,encoding="utf-8",newline="\n")
    print("Interim" if args.partial else "Complete",len(text),"characters",text.count("\n| ---"),
          "tables",text.count("!["),"figures",dst.name)


if __name__=="__main__":
    main()
