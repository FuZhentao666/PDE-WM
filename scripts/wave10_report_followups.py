"""Report the registered feedback and the matched physical diagnostics after their individual gates."""
from __future__ import annotations

import gzip
import json
import math

from scripts.build_wave10_evidence import require, rows, read
from scripts.wave10_report_format import ci, fmt, table, point, lookup, NAMES

FLOWS=("jets","turb")
SCHEMES=("low","wide","fine")
SCHEME_NAMES={"low":"21 阶","wide":"42 阶","fine":"42 阶半步"}
SOURCES=("contrast","oracle")
LABELS={**NAMES,"oracle":"全场","local":"即时","half":"半阈值","full":"全阈值","continuation":"预见"}
FEEDBACK=(
    ("crossed_feedback","交叉输出与回馈"),
    ("leading_direction","主方向与正交方向"),
    ("boundary_gap","越界不等于立即失败"),
    ("positive_w90","W 的 0.9 倍标定值为正"),
    ("beats_fixed_w","胜全部三种固定 W"),
    ("beats_supervised","胜全部四种指定 E"),
    ("beats_learned_load","胜六个负载预测参照"),
    ("beats_field","胜八个当前场参照"))
HEADS=("zero",*(s+"_"+k for s in ("W","E") for k in
                 ("base","constant14","onehalf","g80","g90","high_out_low_return")),
       *(s+"_"+k for s in ("G","L") for k in ("50","100","150")),
       *(s+"_"+f+"_"+k for s in ("C","F") for f in ("history","forcing_span") for k in ("25","50")))


def head(tag):
    if tag=="zero":
        return "零控制"
    start,key=tag.split("_",1)
    if start in ("W","E"):
        name={"base":"1","constant14":"1.4","onehalf":"1.5","g80":"0.8g⋆","g90":"0.9g⋆",
              "high_out_low_return":"高输出、低回馈"}[key]
    elif start in ("C","F"):
        name=("全方向" if "history" in key else "投影")+(" 0.25" if key.endswith("25") else " 0.5")
    else:
        name=str(int(key)/100)
    return start+" · "+name


def utility(groups):
    seen={arm for e,stage,h,arm in groups if stage=="utility" and h=="500"}
    require(len(HEADS)==len(seen)==27 and set(HEADS)==seen,"Missing feedback comparators")
    data=[]
    for k in HEADS:
        row=[head(k)]
        for e in FLOWS:
            r=groups[e,"utility","500",k]
            row.extend([ci(r,"gain"),fmt(r["adverse"],1,100),fmt(r["cvar10"])])
        data.append(row)
    return data


def stress(groups):
    data=[]
    for e in FLOWS:
        for branch in ("stress","refine"):
            for kind in ("W","E"):
                def get(name):return groups[e,branch,"500",kind+"_"+name]
                stats=[fmt(get(k)["excess"],1,100) for k in
                       ("g80","low_out_high_return","high_out_low_return","g120","lead","perp")]
                data.append([NAMES[e],"1/2" if branch=="stress" else "1/4",kind,*stats,
                             fmt(get("g101")["any_event"],1,100),fmt(get("g120")["held_before_excess"],1,100)])
    return data


def feedback(a):
    path=a/"return"
    doc=read(path/"manifest.json")
    if doc["jobs"]<392:
        return ""
    with gzip.open(path/"summary.json.gz","rt",encoding="utf8") as f:
        summary=json.load(f)
    v=summary["validation"]
    require(doc["jobs"]==392 and v["phase"]=="independent" and
            (v["seed"],v["B"],v["batches"],v["groups"],v["contrasts"],v["tests"])==
            (20261217,20000,64,610,1180,16),"Unfinished independent feedback study")
    data=lookup(rows(path/"groups.csv"),"env stage h arm")
    tests=lookup(rows(path/"tests.csv"),"env event")
    ballots=rows(path/"events.csv")
    require(len(data)==610 and all(int(r["batches"])==32 and int(r["starts"])==8192 for r in data.values())
            and len(tests)==16 and len(ballots)==64,"Wrong number of blocks")
    results=[]
    for index,(k,label) in enumerate(FEEDBACK,1):
        line=[label]
        for e in FLOWS:
            r=tests[e,k]
            wins=int(r["wins"])
            block={t["train_ds"]:int(t[k]) for t in ballots if t["env"]==e}
            require(int(r["index"])==index and int(r["n"])==len(block)==32 and set(block.values())<={0,1} and
                    wins==sum(block.values()) and
                    int(r["reject"])==int(wins>=25) and int(r["pooled_reject"])==int(wins>=26),
                    "Vote or multiplicity mismatch")
            line.extend([wins,fmt(r["simultaneous_lower"],3),fmt(r["adjusted"],4)])
        results.append(line)
    return f"""### 上一动作如何通过观测修正回到控制器

单独评估[上一动作反馈](../docs/WAVE10_RETURN_PREREGISTRATION.md)。W 按传感器名义矩计算 Wiener 读出，E 通过监督学习预测负载。两者都用最近六次增量，并扣除上一动作的名义响应。将零频响应矩阵最大正实特征值的倒数记为 g⋆。达到这个值时，固定状态下的线性递推出现单位根。它不是非线性闭环的安全阈值。

32 个区组每组 256 个新初态。两个环境合计 16,384 个初态，训练数据与内部复核共用，测试数据另取。先导 8 项与独立阶段 384 项分开，以下仅计后者。每个事件至少 25 块成立才通过 16 项单侧校正。下限为成功概率的同时单侧下界，p 已乘 16。合计通过 {sum(int(r['reject']) for r in tests.values())}/16，若按方案与另两组一起校正（合计 101 个事件）则保留 {sum(int(r['pooled_reject']) for r in tests.values())}/16。

{table(["整块事件","Jets 次数","下限","校正 p","Turb 次数","下限","校正 p"],results)}

前三项要求 W、E 和两种步长全部成立。高低两档分别为 1.2g⋆ 与 0.8g⋆。依次改变输出与回馈的档位，同时考察主方向和与它正交的方向。两种方向改变的矩阵范数相等，实际动作变化未必相等。下表前六个数为存在有限单步增长越过输入包络的比例，均按百分数。倒数第二列是两档都为 1.01g⋆ 时出现普通失败或越界的比例。末列是两档都为 1.2g⋆ 时先出现连续四期大动作投影、后来才越界的比例。未出现有限越界的失败仍计在原分母中。

{table(["任务","步长","读出","低低","低高","高低","高高","削主向","削正交","1.01 异常","先持续后越界"],stress(data))}

![反馈通道干预的有限越界率与整块票数](wave10_figures/return_events.png)

效用实验使用半步积分和同一批观测历史的生成规则。W、E、G、L 的倍数在裁剪投影之前使用。G 和 L 分别为递归与八帧线性负载估计。C 与 F 分别为递归和八帧线性当前场读出，缩放在限幅后执行。后五项检验使用 W 的 0.9g⋆。要胜过一组参照，候选必须干净且正收益、所有相关轨迹均通过有效性与报警检查，并且平均收益差对每个参照都严格为正。

{table(["策略","Jets 收益 %","负或无效 %","尾部 %","Turb 收益 %","负或无效 %","尾部 %"],utility(data))}

![标定 W 相对另外 26 种策略的配对收益差](wave10_figures/return_utility.png)

高输出配低回馈，在两种积分步长和两种读出中都未出现有限单步越界。反过来，低输出配高回馈时，越界比例至少为 98.5%。在相同矩阵改变量下，削弱主方向能消除本次观测的有限越界，削弱正交方向仍有 77.4% 至 100% 越界。这个干预定位到上一动作的回馈通道。它不能把线性化的单位根阈值解释成非线性闭环必然失效的精确分界。

W 在 0.9g⋆ 下的两个任务均获得正收益且没有报警。与八帧线性负载读出 L 的 1.5 倍版本配对时，Jets 低 1.85 [1.69, 2.01] 个百分点，Turb 低 0.87 [0.67, 1.07] 个百分点。改与原尺度的 C 比较，同一 W 在 Jets 低 26.77 个百分点，在 Turb 高 18.05 个百分点。比较对象会改变结论。Turb 的 W 固定为 1.5 倍时有 6 个无效收益和 7 个物理报警，表中保留缺失。详见[反馈结果与界限](../docs/WAVE10_RETURN_RESULTS.md)。

图中正差值表示 0.9g⋆ 的 W 收益更高。每条横线对应候选与一个参照的收益差。表中尾部使用最差 10% 的分数权重均值。区间是对整块配对抽样的点态 95% 区间。各组使用各自实际积分得到的零动作代价。不能跨求解器直接相减而假设分母相同。[逐块记录](wave10_archive/return/by_block.csv) · [成对差值](wave10_archive/return/effects.csv) · [逐次标定](wave10_archive/return/poles.csv) · [全部事件](wave10_archive/return/tests.csv) · [数值复核](wave10_archive/return/validation.csv)。"""


def series(path,stem,cols):
    data=lookup(rows(path/(stem+".csv")),cols+" metric")
    require(data and all(int(r["blocks"])==32 for r in data.values()),"Missing paired blocks in "+stem)
    def value(*key):
        return data[key]
    return value


def count(r,n,cap=None):
    x=float(r["mean"])*n
    require(int(r["missing_blocks"])==0 and abs(x-round(x))<1.e-8 and 0<=x<=(cap if cap is not None else n),"Invalid assigned count")
    return int(round(x))


def equal_sum(a,*others):
    if a["mean"] and all(r["mean"] for r in others):
        require(math.isclose(float(a["mean"]),sum(float(r["mean"]) for r in others),
                             rel_tol=2.e-8,abs_tol=2.e-7),"Broken cost identity")


def same_study(path,kind):
    meta=read(path/"validation.json")
    required={"veto":("original_starts",4096),"margin":("reused_starts",1024)}
    k,n=required[kind]
    require((meta["jobs"],meta["blocks_per_task"],meta[k],meta["new_tests"],
             meta["bootstrap_draws"],meta["bootstrap_seed"])==(192,32,n,0,20000,20261217),
            "Unexpected matched intervention panel")
    return meta


def veto(a):
    folder=a/"veto"
    if not (folder/"validation.json").is_file():
        return ""
    meta=same_study(folder,"veto")
    require(meta["verified_veto_decisions"]==30720000,"Wrong number of local checks")
    design="env scheme horizon arm"
    policy=series(folder,"policy",design)
    stage=series(folder,"stage",design)
    pair=series(folder,"paired","env scheme horizon left right")
    agreement=series(folder,"agreement","env horizon arm")
    order=series(folder,"order","env scheme arm")
    witness=series(folder,"witness","env scheme arm")
    withdrawal=series(folder,"withdrawal","env scheme arm")
    regimes=("contrast","oracle","state","direct","fir")
    gains,certificates,prefixes=[],[],[]
    for e in FLOWS:
        for rule in regimes:
            b=rule+"_veto"
            common=count(agreement(e,"500",b,"strict_rate"),2048)
            missing=count(agreement(e,"500",b,"missing"),32,2048)
            vetoed=[]
            for mode in SCHEMES:
                arm=e,mode,"500",b
                strict=stage(*arm,"strict")
                rev=stage(*arm,"reversal")
                require(count(strict,2048)==count(rev,2048)==count(order(e,mode,b,"strict"),2048)>=common,
                        "Local veto or three-way intersection changed")
                total=policy(*arm,"gain")
                one=stage(*arm,"immediate_pp")
                later=stage(*arm,"continuation_pp")
                equal_sum(total,one,later)
                vetoed.append(count(strict,2048))
                if mode=="fine":
                    gains.append([NAMES[e],LABELS[rule],point(policy(e,mode,"500",rule,"gain")),
                                  point(total),point(pair(e,mode,"500",b,rule,"gain_pp")),
                                  fmt(one["mean"]),fmt(later["mean"]),fmt(stage(*arm,"accepted")["mean"],2,100),
                                  count(policy(*arm,"failure"),2048)])
            certificates.append([NAMES[e],LABELS[rule],*vetoed,common,missing,
                                 point(agreement(e,"500",b,"strict_rate"),1,100),
                                 count(agreement(e,"500",b,"majority"),32)])
        for rule in SOURCES:
            for mode in SCHEMES:
                b=rule+"_veto"
                k=e,mode,b
                ext,vis,both=[count(witness(*k,key),2048) for key in
                              ("external_negative","viscous_negative","both_negative")]
                n=count(order(*k,"strict"),2048)
                require(both<=min(ext,vis) and ext+vis-both<=n,"Incompatible work signs")
                parts=[withdrawal(*k,u) for u in ("prefix","middle","late")]
                equal_sum(withdrawal(*k,"gain"),*parts)
                prefixes.append([NAMES[e],LABELS[rule],SCHEME_NAMES[mode],n,count(order(*k,"clear"),2048),
                                 f"{ext} / {vis} / {both}",*(fmt(x["mean"]) for x in parts)])
    work=series(folder,"work","env scheme arm")
    solver=series(folder,"solver","env horizon arm left right")
    balance=[]
    for e in FLOWS:
        for r in SOURCES:
            b=r+"_veto"
            terms=[work(e,"fine",b,k+"_pp") for k in ("external","control","viscous","effort","residual")]
            equal_sum(work(e,"fine",b,"gain"),*terms)
            balance.append([NAMES[e],LABELS[r],*[fmt(x["mean"],2 if j<3 else 8) for j,x in enumerate(terms)],
                            fmt(work(e,"fine",b,"absolute_residual_pp")["mean"],8),
                            fmt(work(e,"fine",b,"gain")["mean"])])
    change=solver("turb","500","contrast_veto","fine","wide","switched")
    detail=("","","")
    if (folder/"manifest.json").is_file():
        require(read(folder/"manifest.json")["jobs"]==192,"Incomplete veto release")
        require(count(change,2048)==432 and all(count(stage(e,m,"500",k+s,"trial_invalid"),2048)==0 and
                count(policy(e,m,"500",k+s,"failure"),2048)==0
                for e in FLOWS for k in regimes for m in SCHEMES for s in ("","_veto")),
                "Veto outcome or numerical integrity changed")
        fine="turb","fine","500"
        checked=("contrast","state","direct","fir")
        require(all(float(policy(*fine,r,"gain")["mean"])<float(policy(*fine,r+"_veto","gain")["mean"])<0
                    for r in checked) and
                [count(agreement("turb","500",r+"_veto","strict_rate"),2048) for r in regimes]==
                [1089,5,1624,910,1672] and
                all(count(stage("jets",m,"500",r+"_veto","strict"),2048)==0
                    for r in regimes for m in SCHEMES) and
                count(agreement("turb","500","contrast_veto","majority"),32)==20 and
                count(stage(*fine,"oracle_veto","accepted"),1024000)==1024000-196 and
                [count(stage("turb",m,"500","contrast_veto","strict"),2048)
                 for m in ("wide","fine")]==[1435,1413],"Different veto results")
        for r,expected in (("contrast_veto",[-1,-1,-1]),("oracle_veto",[-1,1,1])):
            require(all(sign*float(withdrawal("turb","fine",r,k)["mean"])>0
                        for k,sign in zip(("prefix","middle","late"),expected,strict=True)),
                    "Different withdrawal signs")
        detail=(
            f'在高分辨率半步下，否决改善了 Turb 的四种稀疏读出，但改善后平均收益仍全为负。C 的局部节省合计 0.25 个百分点，后续损失为 8.16 个百分点。全场提案在相同动作约束和否决规则下获益 16.46%，在 1,024,000 个决策中仅 196 个提案被拒。三种离散化下均未发现无效试算或末期失败。这说明数值告警和当期误选都不足以解释全部损失。全场读出无法在稀疏传感器条件下直接部署。',
            f'Turb 中 1,089 个 C 起点在三次计算里都严格反转，超过半数的块有 20 个。S 和 FIR 的共同反转更普遍。全场提案的交集仅有 5 个起点，说明这一现象也可能出现在没有当前场估计误差的轨迹上。Jets 五种提案在三次计算中均无严格反转。对 Turb 的 C 而言，42 阶的两种时间步虽然反转总数只差 22，但有 {count(change,2048)} 个起点的收益符号分类改变，占 {point(change,2,100)}%。这些结果无法保证单条湍流轨迹随网格收敛。',
            f'Turb 的 C 三次延长都造成损失。全场读出只执行前 50 期也会亏损，继续控制到 250 和 500 期才扭转方向。',
        )
    return f"""### 每一步都否决昂贵动作，长期结果怎样

在[预定的独立求解器](../docs/WAVE10_VETO_PROTOCOL.md)中，每期从同一状态分别模拟候选动作和零动作。否决器能看到真实后继代价和当前隐藏外力，反馈历史接收实际执行的动作。它是特权诊断。全场提案将真实场代入名义目标，也不能代表已求得当前或长期最优动作。

每任务重新抽取 32 块各 64 个初态。控制时钟不变，投影到相同的初始频带。每个闭环完整运行三次，依次使用 64 方格的 21 阶截断、128 方格的 42 阶截断，以及 42 阶截断再减半时间步。高精度指场及代价使用双精度，提案仍是单精度。逐步核对了 {meta['verified_veto_decisions']:,} 个否决决策。以下先列 42 阶半步的 H500 结果。配对差是加入否决后减去原提案的收益。即时和后续两项合计为否决策略相对全程零动作的收益，均以同一初态的零动作代价归一化。

{table(["任务","提案","原收益 %","否决后 %","配对差 pp","即时 pp","后续 pp","接受 %","报警或无效数"],gains)}

{detail[0]}

严格反转须满足三条条件，每一期动作都不比同一状态的零动作贵，累计即时节省严格为正，全程却比从未控制更贵。下面前三列计数各以 2,048 个初态为分母。“三者都有”按初态求交集。“缺失”是至少一种离散化无法比较的初态数。只有三者均完整且共同反转超过半数的块才计入末列。比例区间以 32 个完整配对块为单位，属于描述性分析。

{table(["任务","提案","21 阶","42 阶","42 阶半步","三者都有","缺失","交集 %","多数块数"],certificates)}

{detail[1]}

![每期严格检查与长期反转](wave10_figures/veto.png)

对 C 和全场提案另外保留两种撤控时刻、首个昂贵阶段的能量收支。此处“首期”指第一次实际阶段代价超过全程未控轨迹的对应阶段代价。此前的场能量顺序有利或持平，此时两个零输入后继的顺序已经相反。计入稳健数需要阶段差额超过预定舍入门槛。外力、黏性和二者同时为负，指在严格反转的首个昂贵阶段，两条自由路径中未控路径的相应做功减去已受控路径的做功为负。它们会重叠，只描述沿途贡献。

{table(["任务","提案","设置","严格数","稳健数","外 / 黏 / 两者","0→50","50→250","250→500"],prefixes)}

最后三列为逐次延长控制前缀对 H500 收益的影响，单位为百分点。{detail[2]}

下表按 501−t 加权第 t 期的涡量能量增量，列出 42 阶半步中未控轨迹减去否决策略的各项贡献，除以同一起点的未控总成本，单位为百分点。动作费仅扣一次。绝对余项把两条轨迹每一期的余项分别取绝对值后加权相加，再按相同分母归一化并平均，用于核对闭合误差。大幅相抵的做功项不能当作删去某项后的因果效应。

{table(["任务","提案","外力","控制做功","黏性","动作费","余项","绝对余项","总收益"],balance)}

[首期顺序](../docs/WAVE10_STAGE_ORDER.md) · [区组](wave10_archive/veto/policy_blocks.csv) · [全部对照](wave10_archive/veto/paired.csv) · [撤控](wave10_archive/veto/withdrawal.csv) · [时刻分布](wave10_archive/veto/first_counts.csv) · [总做功](wave10_archive/veto/work.csv)。"""


def margin(a):
    folder=a/"margin"
    if not (folder/"window_validation.json").is_file():
        return ""
    meta=same_study(folder,"margin")
    win=read(folder/"window_validation.json")
    require((win["jobs"],win["blocks_per_task"],win["starts_per_block"],win["new_tests"])==(192,32,16,0)
            and len(win["branches"])==4,"Missing two-period checks")
    design="env scheme horizon arm"
    policy=series(folder,"policy",design)
    stage=series(folder,"stage",design)
    pair=series(folder,"paired","env scheme horizon left right")
    agreement=series(folder,"agreement","env horizon arm")
    windows=series(folder,"windows",design)
    joint=series(folder,"window_joint","env horizon arm")
    future=series(folder,"future",design)
    main,strict,change=[],[],[]
    for e in FLOWS:
        for name in SOURCES:
            label=LABELS[name]
            for mode in ("local","half","full","continuation"):
                arm=name+"_"+mode
                key=e,"fine","500",arm
                mean=policy(*key,"gain")
                immediate=stage(*key,"instant_pp")
                cont=stage(*key,"continuation_pp")
                equal_sum(mean,immediate,cont)
                obs=[count(stage(e,s,"500",arm,"reversal"),512) for s in SCHEMES]
                n=count(agreement(e,"500",arm,"reversal"),512)
                require(n<=min(obs),"Reversal intersection exceeds a solver frequency")
                main.append([NAMES[e],label,LABELS[mode],point(mean),fmt(immediate["mean"]),
                             fmt(cont["mean"]),fmt(stage(*key,"nonzero")["mean"],1,100),
                             count(policy(*key,"failure"),512)," / ".join(map(str,obs)),n])
                if mode in ("full","continuation"):
                    ref=e,"500",arm
                    ids=[count(joint(*ref,k),512) for k in ("joint","guarded","pointwise","missing")]
                    require(max(ids[1:3])<=ids[0]<=n and ids[0]+ids[-1]<=512,"Inconsistent pulse events")
                    split=[windows(*key,k+"_pp") for k in ("instant","next","two","drop","saving")]
                    equal_sum(split[2],split[0],split[1])
                    equal_sum(split[4],split[2],split[3],windows(*key,"residual_pp"))
                    strict.append([NAMES[e],label,LABELS[mode],*ids,point(joint(*ref,"joint"),1,100),
                                   *(fmt(v["mean"]) for v in split[1:4])])
            x=name+"_continuation"
            y=name+"_full"
            for s in SCHEMES:
                k=e,s,"500"
                change.append([NAMES[e],label,SCHEME_NAMES[s],point(pair(*k,x,y,"gain_pp")),
                               point(future(*k,y,"disagreement"),1,100),point(future(*k,x,"disagreement"),1,100),
                               fmt(future(*k,x,"regret_pp")["mean"]),fmt(future(*k,x,"improvement_pp")["mean"])])
    return f"""### 提高即时节省门槛并预见下一期

[幅度实验](../docs/WAVE10_MARGIN_PROTOCOL.md)固定使用否决实验每块前 16 个初态，每任务 512 个。每期只在同一提案方向上比较 0、1/4、1/2、3/4 和 1 倍的动作。即时、半阈值和全阈值三种规则均选择通过门槛后当期最便宜的动作。非零动作的节省须分别超过 0、1/2、1 倍的“后继位移平方的一半加动作费”，均加预定舍入余量。预见规则也使用全阈值，并按当期代价加上下一期零动作代价评分。它需要知道下一期的真实外力。所有规则都可以选择零。共计 {meta['solver_advances']:,} 个候选及参考期推进，没有新增拟合或独立检验。

下表前几列是 42 阶半步下的 500 期结果。收益按百分数，分解项按百分点。反转指累计即时节省为正且全程亏损。三组计数依次为 21 阶、42 阶和 42 阶半步。交集要求同一初态在三种设置下都反转。

{table(["任务","提案","规则","收益 %","即时","后续","非零 %","失败数","三组反转数","交集"],main)}

![四种幅度选择下的反转](wave10_figures/margin.png)

[单次动作的两期核查](../docs/WAVE10_WINDOW_DIAGNOSTIC.md)从实际访问的状态出发，执行一次动作后停控，与两期均无动作比较。在终点只比较剩下的一期。联合反转还要求每次单期和两期累计比较都不差、两种总节省都为正。稳健计数再要求两期总节省和长期亏损分别超过累计数值差与舍入余量之和。逐项计数要求下一期单独也从未变贵。后两项分别是联合反转的子集，彼此可以重叠。前四项计数使用三套求解器的配对结果，均以 512 为分母。

{table(["任务","提案","规则","联合交集","稳健","逐项","任一缺失","联合 %","新增 pp","两期 pp","余项 pp"],strict)}

后三列采用 42 阶半步。新增项是多看一期的零动作后继节省。它与即时项相加给出两期总节省。余项比较全程不控与只擦除最近两期动作。两期总节省加余项并计入数值核算差才得到实际收益，不能把两期比较当作独立的非重叠片段。单条轨迹最大的累计绝对核算差为 {fmt(win['largest_sum_abs'],7)}，不能据此推断连续方程误差。

{table(["任务","提案","设置","预见减全阈值 pp","全阈值路径分歧 %","预见路径分歧 %","即时牺牲 pp","两期改善 pp"],change)}

在 Turb 的稀疏提案中，将全阈值再加上真实下一期预见，平均收益改变 −0.20 [−0.99, 0.60] 个百分点，仍为负。预见分支有 270 个初态在三种离散化下均出现联合反转，均超过数值核算余量。对应比例为 52.7% [48.8%, 56.8%]，区间包含一半。另要求下一期单独也从未变贵时，交集降为零。这个附加条件只用来检查已发生的动作，无法说明主动拒绝这些动作以后的闭环会怎样。

分歧率在两条历史各自的到达状态上计算，分母为前 499 个决策。末两列仅在预见路径的同一状态比较两种备选动作，分别为多付的当期代价和少付的两期代价，相对零控制的 500 期成本计。它们与两个完整闭环的收益差分开报告。[原始区组](wave10_archive/margin/policy_blocks.csv) · [配对差](wave10_archive/margin/paired.csv) · [全部前缀](wave10_archive/margin/windows.csv) · [三组求交](wave10_archive/margin/window_joint.csv)。"""


def _charge_members(folder,common):
    """Check full membership on matched starts before quoting any overlap counts."""
    members=lookup(rows(folder/"matching.csv"),"env dataset proposal start")
    require(len(members)==2048,"Incomplete charge memberships")
    summary=[]
    for e in FLOWS:
        for p in SOURCES:
            groups={}
            for k in ("sum2","each2","sum4","each4"):
                values=[members[e,str(211615303+509*j),p,str(i)] for j in range(32) for i in range(16)]
                flags=[tuple(int(v[k+"_"+m]) for m in ("valid","joint","separate")) for v in values]
                require(all(1>=a>=b>=c>=0 and (k.startswith("sum") or b==c) for a,b,c in flags),
                        "Inconsistent reversal flags")
                expected=[count(common(e,"500",p+"_"+k,metric),32,512)
                          for metric in ("valid_all","count","each_count")]
                require([sum(col) for col in zip(*flags)]==expected,"Changed membership totals")
                groups[k]={j for j,(_,b,_) in enumerate(flags) if b}
            a,b=groups["each2"],groups["each4"]
            summary.append([NAMES[e],LABELS[p],len(a-b),len(a&b),len(b-a),512-len(a|b),
                            len(a&groups["sum2"]),len(b&groups["sum4"]),len(set.intersection(*groups.values()))])
    return summary


def charge(a):
    folder=a/"charge"
    if not (folder/"validation.json").is_file():
        return ""
    meta=read(folder/"validation.json")
    require((meta["jobs"],meta["fresh_starts"],meta["blocks_per_task"],meta["periods"],
             meta["solver_advances"],meta["new_tests"],meta["bootstrap_seed"],meta["bootstrap_draws"])==
            (192,1024,32,13824000,185425920,0,20261217,20000) and
            meta["verified"]==dict(commands=12288000,fractions=61440000,continuations=122449920),
            "Unverified charge comparison")
    policy=series(folder,"policy","env scheme horizon arm")
    preview=series(folder,"preview","env scheme horizon arm")
    paired=series(folder,"paired","env scheme horizon left right")
    common=series(folder,"agreement","env horizon arm")
    benefits,losses,changes=[],[],[]
    for e in FLOWS:
        for src in SOURCES:
            for m in ("2","4"):
                desc=[NAMES[e],LABELS[src],m]
                for rule,title in (("sum","累计"),("each","逐项")):
                    name=src+"_"+rule+m
                    key=e,"fine","500",name
                    gain=policy(*key,"gain")
                    total=preview(*key,"preview_pp")
                    remain=preview(*key,"remaining_pp")
                    equal_sum(gain,total,remain)
                    benefits.append([*desc,title,point(gain),fmt(policy(*key,"cvar10")["mean"]),
                                     fmt(preview(*key,"instant_pp")["mean"]),fmt(total["mean"]),
                                     fmt(remain["mean"]),fmt(preview(*key,"nonzero")["mean"],1,100),
                                     count(policy(*key,"failure"),512)])
                    repeated=[]
                    for metric in ("reversal","separate"):
                        counts=[count(preview(e,s,"500",name,metric),512) for s in SCHEMES]
                        target=common(e,"500",name,metric)
                        both=count(target,512)
                        require(both<=min(counts),"Unmatched solver events")
                        repeated.append((" / ".join(map(str,counts)),both,point(target,1,100)))
                    joint,strong=repeated
                    n=count(common(e,"500",name,"missing"),32,512)
                    b=count(common(e,"500",name,"each_majority"),32)
                    require(strong[1]<=joint[1]<=512-n and 9*b<=strong[1] and
                            (rule!="each" or joint==strong),"Impossible separate losses")
                    losses.append([*desc,title,joint[0],joint[1],strong[0],strong[1],strong[2],b,n])
                tags=e,"fine","500",src+"_each"+m,src+"_sum"+m
                changes.append([*desc,"逐项−累计",point(paired(*tags,"gain_pp")),
                                point(paired(*tags,"cvar10_change")),
                                point(paired(*tags,"adverse_change"),1,100),
                                point(preview(*tags[:4],"disagreement"),1,100),
                                point(preview(*tags[:3],tags[4],"disagreement"),1,100)])
            for rule,title in (("sum","累计"),("each","逐项")):
                tags=e,"fine","500",src+"_"+rule+"4",src+"_"+rule+"2"
                changes.append([NAMES[e],LABELS[src],title,"四期−两期",point(paired(*tags,"gain_pp")),
                                point(paired(*tags,"cvar10_change")),
                                point(paired(*tags,"adverse_change"),1,100),"—","—"])
    membership=_charge_members(folder,common)
    return f"""### 在作出选择时逐项核对每一期费用

先前的两期检查中，Turb 的 C 提案在 512 个起点中有 270 个同时满足三种离散化下的累计检查并在长期亏损，其中没有一个起点同时通过三种离散化下的所有单期检查。为检验实际改变选择的效果，[后续方案](../docs/WAVE10_CHARGE_PROTOCOL.md)冻结 32 个拟合区组，另取每任务 512 个起点，比较两期和四期。两种规则在相同状态下各模拟五个幅度，使用真实未来驱动，首期必须满足完整裕量。累计规则要求所有前缀均通过。逐项规则还要求每一个未来时点都通过。规则分别选取合格方案中试验总代价最低者，仅执行首个动作。

下表给出 42 阶半步积分的 H500 结果。即时和预见分别是同一状态下首期及整段试验的节省，均相对从未控制的费用归一化。预见窗口彼此重叠，余差等于实际收益减预见节省。尾部为每块最差 10% 的分数权重均值。报警列合计触发报警或收益无效的起点，分母为 512。

{table(["任务","提案","期数","规则","收益 %","尾部 %","即时 pp","预见 pp","余差 pp","非零 %","报警数"],benefits)}

当即时节省的总和、预见节省的总和均为正，全部前缀通过，长期仍亏损时，记作累计反转。再要求所有单期比较通过得到逐项反转。各列依次给出 21 阶、42 阶、42 阶半步积分的计数。交集要求同一起点在三种离散化下都满足。多数块数仅计 16 个起点全部有效且至少 9 个逐项反转的区组。缺失仍保留在 512 个起点的分母中。

{table(["任务","提案","期数","规则","累计反转","交集","逐项反转","交集","逐项交集 %","多数块数","缺失数"],losses)}

在查看四组总数后，按同一拟合、同一起点作[事后交叉计数](wave10_archive/charge/matching.csv)。每个事件已经要求三种离散化同时发生累计反转。逐项规则还在选动作时强制逐项节省。前四列拆分两种逐项窗口，末三列分别要求同一期数下两种策略都反转，以及两种期数的四个策略全部反转。每行仍为 512 个起点。对累计规则的既有轨迹追加检查，不能替代改变规则后重跑闭环。

{table(["任务","提案","仅逐项两期","两种逐项均反转","仅逐项四期","两种逐项均未反转","两期两策略","四期两策略","四策略"],membership)}

下面为 42 阶半步的配对差，单位为百分点。不利率同时计入负收益和无效收益。右侧两列分别在逐项策略实际到达和累计策略实际到达的状态上，报告两种规则给出不同选择的决策比例。长度不同时计算预算也改变。区间使用同一组 20,000 次整块重采样，均为描述性 95% 区间。此次复核新增 {meta['new_tests']} 个方向检验。

{table(["任务","提案","期数或规则","对比","收益差","尾部差","不利率差","逐项路径分歧 %","累计路径分歧 %"],changes)}

![两种预见规则与长期控制](wave10_figures/charge.png)

独立程序对照了 {meta['verified']['commands']:,} 条实际指令和 {meta['verified']['fractions']:,} 个候选，含未选中的方案。全部 192 项共使用 {meta['solver_advances']:,} 个单周期求解分支。三种离散化共用起点，两种选择规则均属于特权诊断。非扩张系统的渐近界无法给出切换流场在 500 期内的数值预测。

[分块代价](wave10_archive/charge/policy_blocks.csv) · [逐块预见](wave10_archive/charge/preview_blocks.csv) · [全部对照](wave10_archive/charge/paired.csv) · [共同起点](wave10_archive/charge/agreement.csv) · [核验计数](wave10_archive/charge/validation.json)。"""


def field_case(a):
    folder=a/"field_case"
    if not (folder/"validation.json").is_file():
        return ""
    info=read(folder/"validation.json")
    require(info["selected_after_outcomes"] and
            (info["accelerator"],info["cpu"],info["decisions"],info["candidates"],info["policy"],
             info["new_starts"],info["added_tests"],info["slot"],info["parent_dataset"])==
            (8,2,65000,325000,"oracle_each4",0,0,15,211621411),"Different field-case accounting")
    parent=lookup(rows(a/"charge/matching.csv"),"env dataset proposal start")
    keep={key[:2]+key[-1:] for key,r in parent.items() if key[2]=="contrast" and
          all(parent[(*key[:2],p,key[-1])][f"{m}_joint"]=="1" for p in SOURCES
              for m in ("sum2","each2","sum4","each4"))}
    require(keep=={("turb","211621411","15")},"Different case selection")
    data=lookup(rows(folder/"endpoints.csv"),"method grid cutoff steps slot horizon")
    require(len(data)==info["estimates"]==650,"Incomplete field trace")
    checks=[]
    specs=((64,21,40),(128,42,40),(128,42,80),(128,42,160),(192,63,80),(192,63,160),
           (256,84,80),(256,84,160))
    for m,label,grids in (("flux","通量",specs),("gradient","梯度",(specs[0],specs[2]))):
        slots=range(16) if m=="flux" else (15,)
        for n,k,s in grids:
            count_rev=invalid=alarms=0
            for i in slots:
                for h in (20,50,100,200,500):
                    r=data[m,str(n),str(k),str(s),str(i),str(h)]
                    valid=r["valid"]=="1"
                    require(r["valid"] in ("0","1") and (r["gain"]!="")==valid and
                            (not valid or (r["individual_bad"]==r["cumulative_bad"]=="0" and
                             math.isclose(float(r["gain"]),100*(1-float(r["cost"])/float(r["untreated"])),
                                          abs_tol=1.e-8))),"Wrong pulse charges")
                    event=valid and float(r["gain"])<0 and min(float(r[t]) for t in
                                  ("immediate_pp","preview_pp"))>0
                    require(int(r["reversal"])==int(event) and
                            int(r["adverse"])==int(not valid or float(r["gain"])<0),"Wrong pulse event")
                count_rev+=int(event)
                invalid+=int(not valid)
                alarms+=int(any(int(r[t]) for t in ("physical","untreated_alarm","readout_alarm")))
            checks.append([label,n,k,s,fmt(r["gain"],3),fmt(r["preview_pp"],3),r["nonzero"],
                           r["reversal"],f"{count_rev}/{len(slots)}",invalid,alarms])
    return f"""### 一个真场反例对离散化有多敏感

这是由结局触发的[数值复核](../docs/WAVE10_FIELD_CASE_PROTOCOL.md)。在 512 个 Turb 起点中，有一个在两种提案、两种条件、两种窗口和三种离散化的所有组合下都出现累计反转。它位于第 12 块第 15 个位置，从 0 开始计数。保留整块 16 个起点，用真场提案和四期逐项比较重新计算。原三种设置下，该起点的收益依次为 −7.16%、−4.73% 和 −2.49%。

下表前四个结果列只描述该起点，依次为 H500 收益、重叠试验的总节省（按未控代价归一化）、500 次中非零动作数和反转标记。末三列覆盖当行全部起点。通量形式在加速卡上运行，梯度形式在 CPU 上只算选中起点。新实现都用双精度计算读出，系数仍由同一单精度矩阵提供。空间分辨率变化时读出网格保持 64×64，更高频率可能混叠。

{table(["形式","网格边长","截断","子步","收益 %","预见 pp","非零数","反转","整行反转数","无效","报警"],checks)}

选中的第 15 个位置在 128 网格、80 子步时两种实现都亏损约 3.17%。在 192 和 256 网格的四种设置中，它的收益均超过 22%。最细设置唯一亏损的是第 1 个位置（−1.72%），与预先选定的起点不同。原例对数值设置敏感。[全场复核结果](../docs/WAVE10_FIELD_CASE_RESULTS.md)单列这一反证。

实际积分涵盖 65,000 次闭环选择，共复查 325,000 个候选动作。[逐起点的五个期限](wave10_archive/field_case/endpoints.csv)和[独立程序](../paper/wave10/review/field_check.py)包含所有设置。此例不能用于推断总体频率，也不能把有限分辨率的持久性外推为连续 PDE 的结论。"""


def separation(a):
    folder=a/"separation"
    if not (folder/"validation.json").is_file():
        return ""
    doc=read(folder/"validation.json")
    require((doc["groups"],doc["jobs"],doc["exact_checks"],doc["periods"])==
            (48,192,38400000,12288000),"Incomplete free-state comparison")
    counts=lookup(rows(folder/"counts.csv"),"env scheme arm")
    pars=series(folder,"paired","env scheme arm")
    require(len(counts)==48 and all(int(r["starts"])==512 for r in counts.values()),"Wrong distance table")
    def total(env,metric):
        return sum(int(v[metric]) for k,v in counts.items() if k[0]==env)
    sums={key:tuple(total(e,key) for e in FLOWS)
          for key in ("guard","unavailable","ever_loss","loss_earlier","lost","applicable","useful")}
    require((sums["guard"],sums["unavailable"])==((12288,12288),(0,0)),
            "Reassess the interpretation of distance coverage")
    dates,work,joint=[],[],[]
    for e in FLOWS:
        for name in SOURCES:
            for mode in ("local","half","full","continuation"):
                k=e,"fine",name+"_"+mode
                r=counts[k]
                row=[NAMES[e],LABELS[name],LABELS[mode]]
                cols=[int(r[t]) for t in ("growth","guard","lost","lost_no_guard","lost_before_guard","unavailable")]
                require(cols[1]<=cols[0]<=512 and cols[3]+cols[4]<=cols[2],"Changed timing sets")
                full=mode in ("full","continuation")
                dates.append([*row,*cols, r["applicable"] if full else "—",r["useful"] if full else "—"])
                def n(metric):
                    return count(pars(e,"all",k[2],metric),512)
                for event in ("stage","loss"):
                    require(n("lost")==sum(n(event+"_final_"+i) for i in
                                ("prior_or_alone","same","later","mixed")),"Inconsistent loss orders")
                joint.append([*row,n("lost"),n("stage_final_prior_or_alone"),n("loss_final_prior_or_alone"),
                              n("loss_final_same"),n("loss_final_later"),n("loss_final_mixed"),
                              n("guard_no_loss"),n("unavailable")])
                terms=[pars(*k,v+"_pct") for v in ("transport","viscous","defect","injection",
                                                  "separation","alignment","saving","net")]
                equal_sum(terms[4],*terms[:4])
                if all(q["mean"] for q in terms):
                    u,v,w,l=[float(q["mean"]) for q in terms[4:]]
                    require(math.isclose(u+v-w,l,abs_tol=2.e-7,rel_tol=2.e-8),"Lost one term in gain")
                work.append([*row,*(fmt(q["mean"],3) for q in terms[:7]),point(terms[7])])
    return f"""### 访问到的两条轨迹是否靠拢

[距离核查](../docs/WAVE10_SEPARATION_PROTOCOL.md)使用同一批实际动作，重新积分各期的未控后继和零动作备选。核对 38,400,000 个能量及位移值，{doc['original_batch_retries']} 个批次需恢复五候选的原始批量形状。先测量受控历史和全程未控历史在决策前的距离，再让二者接受相同外力与零动作，测量两个后继的距离。扩张指至少一期距离增加。稳健扩张要求半平方距离的增加超过能量积分余项的绝对值与协议容差之和。表内为 42 阶半步的 512 个初态。

{table(["任务","提案","规则","扩张","稳健","期末亏损","亏且无稳健扩张","先亏后扩张","缺失","可算界","界≤2"],dates)}

“先亏后扩张”只计最终亏损且首次累计亏损早于首次稳健扩张的轨迹。末两列针对全阈值，使用整条轨迹的实测距离、位移及价格代入平方和恒等式。可算界包括两个自由后继始终重合的直接情形。这些数据在控制结束后才可得，不能用来预先认证新轨迹。

第二张表以累计代价超出零动作为正。相同驱动在两条自由轨迹的差分方程中直接相消，但仍会改变它们的状态。输运、黏性、积分余项及动作注入按影响的后续期数加权，合计为距离项。距离项加对齐项再减即时节省，等于超额代价。各项均除以自身零动作的总成本再乘 100。分量可能很大且互相抵消，不能把单个分量当作关闭该物理机制的干预效应。

{table(["任务","提案","规则","输运","黏性","积分余项","注入","距离","对齐","即时节省","超额 %"],work)}

两式未归一化的最大绝对闭合误差依次为 {fmt(doc['distance_error'],6)} 和 {fmt(doc['cost_error'],6)}。[各设置及区间](wave10_archive/separation/paired.csv) · [首次时刻](wave10_archive/separation/timing.csv) · [复核与定义](../docs/WAVE10_SEPARATION_REPLAY.md)。

#### 同一起点上的次序能否跨离散化保持

[补充分析](../docs/WAVE10_ORDER_COMPARISON.md)在已知上游控制结果、尚未读取距离回放结果时确定。下表的“三者均亏”要求同一起点在三种设置下期末均亏。随后五列只计这些起点。“先单期超支”和“先累计超支”要求每种设置的相应超支都早于首次稳健扩张，或超支后直到末期仍未观察到扩张。累计超支列与同时、先扩张、次序不一四列合计为三者均亏。另列出三种设置均有稳健扩张且期末均未亏的起点。每行仍是 512 个起点。该先后关系无法证明因果。

{table(["任务","提案","规则","三者均亏","先单期超支","先累计超支","同时","先扩张","次序不一","扩张但未亏","缺失"],joint)}

![三种离散化下首次超支与稳健扩张的次序](wave10_figures/separation.png)

图中使用全部起点，分别列出仅有一种事件与两者都没有的情况，不合并未观测到的事件。

每个任务的 12,288 条策略和离散设置记录都出现过稳健扩张，两个任务期末亏损分别为 {sums['lost'][0]:,} 和 {sums['lost'][1]:,} 条。Jets 有 {sums['ever_loss'][0]} 条出现过累计亏损，其中 {sums['loss_earlier'][0]} 条先亏后扩张。Turb 的每种设置和规则中，首次稳健扩张的中位数都是第 2 期。如此早且普遍的事件不能单凭有无来预报成败。每个任务的 6,144 条全阈值记录中，分别有 {sums['applicable'][0]:,} 和 {sums['applicable'][1]:,} 条能计算事后界。界不超过 2 的条数分别为 {sums['useful'][0]} 和 {sums['useful'][1]}。同一起点重复计数，统计区间仍按 32 块计算。

[解读与反例](../docs/WAVE10_SEPARATION_RESULTS.md) · [逐块次序](wave10_archive/separation/order_blocks.csv) · [全部区间](wave10_archive/separation/paired.csv)。"""


def drive_signs(a):
    folder=a/"crossing"
    if not (folder/"truth.csv").is_file():
        return ""
    keys="env scheme policy timing endpoint"
    q=lookup(rows(folder/"truth.csv"), keys)
    masks=lookup(rows(folder/"patterns.csv"), keys)
    levels=lookup(rows(folder/"amplitudes.csv"), keys+" viscosity")
    require(set(masks)==set(q) and len(q)==72 and len(levels)==144, "Unmatched secondary tables")
    for key,r in q.items():
        hist=masks[key]
        require(r["assigned"]=="2048" and r["complete"]==r["eligible"] and
                all(int(r[j])==0 for j in ("missing","ambiguous")) and
                sum(int(hist[f"mask_{j:03d}"]) for j in range(256))==int(r["complete"]) and
                all(hist[f"mask_{j:03d}"]==r[term+"_determines"] for term,j in
                    (("F",170),("A",240),("V",204))), "Incorrect matched sign table")
    results=[]
    for timing,time in (("first","首次超支"),("strict","首次超支且严格反转"),("50","第 50 期")):
        k="turb","fine","contrast_veto",timing
        z=q[(*k,"paid")]
        ci0=dict(p=int(z["F_determines"])/2048,p_lo=z["F_determines_lo"],p_hi=z["F_determines_hi"])
        results.append([time,z["eligible"],q[(*k,"free")]["F_determines"],z["F_determines"],
                        ci(ci0,"p",2,100),z["F_opposite"],z["multi"]])
    h=levels["turb","fine","contrast_veto","strict","paid","1"]
    require(h["eligible"]==str(sum(int(h[k]) for k in ("upward","downward","both_positive","both_negative")))
            and int(h["interior_only"])<=int(h["both_negative"]), "Drive classification differs")
    return f"""### 事后分析中哪些起点的超支符号由外力决定

看过删去单项的结果后，再对每个起点逐一核对全部八种方程。无论平流和黏性是否存在，保留外力就超支、去掉外力就严格节省，才计入“随外力”。要求两个时间步长下都超出容差。下表为 Turb、C、42 阶半步。比例分母始终为 2,048。“反向”要求四对符号都相反。“多项”指改变至少两个不同的物理项都可能改变符号。各时间行重叠。

{table(["时点","入选","自由随外力","付费随外力","付费占比 %","付费反向","付费多项"],results)}

删去平流、保留黏性后，三个后继共享同一个外力响应。因此原提案和零动作各自相对未控场的代价差随外力比例线性变化。重新否决后的超额在两者最小值的一个容差以内。原严格反转中有 {int(h["upward"]):,} 例随外力从零增至原强度而由负转正。其交点中位数为 {fmt(h["median"],4)}，四分位数为 {fmt(h["q25"],4)} 和 {fmt(h["q75"],4)}。两端均负的 {h["both_negative"]} 例中，{h["interior_only"]} 例出现中间超支。这个强度推导只适用于给定入场状态下去掉平流的一期。

![八种方程的符号交集和中间强度超支的一个实例](wave10_figures/drive_switches.png)

[推导和例子](../docs/WAVE10_DRIVE_SWITCHES.md) · [全部符号频数](wave10_archive/crossing/patterns.csv) · [各项开关](wave10_archive/crossing/truth.csv) · [外力强度](wave10_archive/crossing/amplitudes.csv)。"""


def crossing(a):
    folder=a/"crossing"
    if not (folder/"summary.json").is_file():
        return ""
    v=read(folder/"summary.json")
    require((v["blocks"],v["starts_per_block"],v["paths"],v["trials_per_period"],v["branches_per_trial"],
             v["interval_denominator"],v["bootstrap"],v["seed"],v["events"],v["groups"])==
            (32,64,24576,20,3,2048,20000,20261217,576,24),"Incomplete physics replay")
    grid=lookup(rows(folder/"interventions.csv"),"env scheme policy timing law endpoint")
    checks=rows(folder/"checks.csv")
    require(len(grid)==576 and len(checks)==24 and sum(int(r["passed"]) for r in checks)==v["passed"]
            and sum(int(r["selected"]) for r in checks)==v["periods"],"Incorrect physics replay sizes")
    def at(r,k):return int(r[k])
    for r in grid.values():
        require(at(r,"assigned")==2048>=at(r,"eligible")==at(r,"valid")+at(r,"invalid") and
                at(r,"eligible")==at(r,"both")+at(r,"invalid_pair") and
                at(r,"full_positive")==at(r,"removed")+at(r,"persisted") and
                at(r,"positive")==at(r,"introduced")+at(r,"persisted") and
                at(r,"clear_reversed")<=at(r,"clear_removed")<=at(r,"clear_full")<=at(r,"full_positive"),
                "Unpaired sign inventory")
    switches={"AV":"去外力","VF":"去平流","AF":"去黏性","A":"仅平流","V":"仅黏性","F":"仅外力","none":"全去","AVF":"完整"}
    def fraction(r,k):
        q={k:int(r[k])/2048,k+"_lo":r[k+"_lo"],k+"_hi":r[k+"_hi"]}
        return ci(q,k,1,100)
    overview,detail,clock=[],[],[]
    for e in FLOWS:
        for src in SOURCES:
            arm=src+"_veto"
            title=[NAMES[e],LABELS[src]]
            def get(time,law,kind="paid",mode="fine"):return grid[e,mode,arm,time,law,kind]
            for s in SCHEMES:
                ref=get("first","AVF",mode=s)
                strict=get("strict","AVF",mode=s)
                require(at(strict,"eligible")<=at(ref,"eligible"),"Wrong first-stage intersection")
                counts=[]
                for time in ("first","strict"):
                    for law in ("AV","VF"):
                        rr=[get(time,law,k,s) for k in ("free","paid")]
                        require(rr[0]["eligible"]==rr[1]["eligible"],"Inconsistent endpoints")
                        counts.append(" / ".join(r["clear_removed"] for r in rr))
                overview.append([*title,SCHEME_NAMES[s],ref["eligible"],strict["eligible"],*counts])
            for law,label in switches.items():
                x=get("strict",law)
                detail.append([*title,label,x["both"],x["clear_full"],x["clear_removed"],x["clear_reversed"],
                               x["clear_persisted"],x["near"],x["clock_disagrees"],fraction(x,"clear_removed")])
                if law in ("AV","VF","AF"):
                    t=get("50",law)
                    clock.append([*title,label,t["eligible"],t["invalid"],t["full_positive"],t["removed"],
                                  t["introduced"],t["positive"],t["new_veto"],t["new_accept"]])
    def peak(suffix):
        return max((float(r[k]) for r in checks for k in r if k.endswith(suffix) and r[k]),default=None)
    linear,inviscid=peak("_linear_max"),peak("_inviscid_max")
    def matched(time, law, field="paid", task="turb"):
        return grid[task,"fine","contrast_veto",time,law,field]
    r=matched("strict","AV")
    fixed=matched("50","AV")
    removed="、".join(f'{int(matched("strict",law)["clear_removed"]):,}' for law in ("AV","VF","AF"))
    free=matched("strict","AV","free")
    jets_n=matched("first","AV",task="jets")["eligible"]
    jets_strict=matched("strict","AV",task="jets")["eligible"]
    return f"""### 在同一对入场状态上逐项改变方程

[一期物理干预](../docs/WAVE10_CROSSING_PROTOCOL.md)从已记录的控制历史和未控历史恢复两个场，保持原提案不变，改变平流、黏性或外力。每次分别计算未控场自由演化的代价、受控历史不再施加动作的代价，以及受控历史施加原提案并计费的代价。然后重新比较给定动作和零动作，允许执行选择改变。每种设置都从相同的两个入场状态出发。

沿用 4,096 个初态。24,576 条策略与离散化组合产生 {v['periods']:,} 次时点选择，其中 {v['passed']:,} 次通过原始状态与代价核查。分别选择首次实际付费超过全程未控的阶段和固定第 50 期。两者可能重合。“严格”只保留原历史满足长期严格反转的首次超额阶段。下表每格的两个数字依次为无动作、重新否决后的超额稳健消失数。稳健消失要求完整方程在原步长和减半步长下均超出容差，干预后两者都不再超出。每个计数的分母均为 2,048，未入选者不计为消失。

{table(["任务","提案","设置","首次","严格","首次去外力","首次去平流","严格去外力","严格去平流"],overview)}

以下是 42 阶半步下严格反转子集重新否决后的结果。“有效”要求两套步长下完整方程和干预方程均可比较。“变负”是稳健消失中两套都低于负容差的子集。“维持”要求干预前后都稳健超额。“近零”指干预后两者都在容差内。“符号分歧”指干预后两个步长对是否严格大于零的判断不同。各列有重叠。“消失 %”以全部指定初态为分母。

{table(["任务","提案","保留或删除","有效","原超额","消失","变负","维持","近零","符号分歧","消失 %"],detail)}

固定第 50 期不根据代价顺序选样。下面按同一设置的原步长报告，不加符号容差。新否决和新接受均以原提案为准，是否超额另行计算。

{table(["任务","提案","干预","入选","无效","原超额","消失","新增","现超额","新否决","新接受"],clock)}

**首次超支与固定期回答不同问题。** 以 42 阶半步的 Turb、C 为例，{int(r["eligible"]):,} 次严格反转中，去掉外力、平流或黏性后首次实际超支分别消失 {removed} 次。按全部 2,048 个指定起点计，严格反转且去外力消除首次超支的比例（%）为 {fraction(r,"clear_removed")}。对受控场不再施加动作时，去掉外力消除了 {int(free["clear_removed"]):,} 个自由演化超额。这部分变化独立于当期提案是否获准。第 50 期原有 {fixed["full_positive"]} 个实际超支，去外力使其中 {fixed["removed"]} 个消失，另有 {fixed["introduced"]} 个出现。Jets 的 C 有 {jets_n} 个首次超支，其中 {jets_strict} 个满足长期严格反转。

![指定时点删除一项物理机制对单期超支的影响](wave10_figures/crossing.png)

去掉平流后与逐模精确积分的最大代价差为 {linear if linear is not None else '—'}。仅保留平流时自由演化的最大守恒偏差为 {inviscid if inviscid is not None else '—'}。这些干预只解释已到达状态上的下一期，不能识别另一套方程下运行 500 期的闭环收益。首次超额与严格反转都有事后筛选。[所有组合和区间](wave10_archive/crossing/interventions.csv) · [误差及缺失](wave10_archive/crossing/checks.csv)。"""


INTERNAL=("ks",*FLOWS)
BASELINES=("zero","state","direct","fir")


def host_feedback(a):
    path=a/"host_feedback"
    if not (path/"audit.json").is_file():
        return ""
    stats=read(path/"audit.json")
    require((stats["jobs"],stats["starts"],stats["paired_decisions"],stats["primary_decisions"],
             stats["original_threshold"],stats["bootstrap_blocks"],stats["bootstrap_repeats"],stats["seed"])==
            (192,24576,480,384,26,32,20000,20261217),"Incomplete host feedback audit")
    records=lookup(rows(path/"paired.csv"),"environment left right")
    arms=lookup(rows(path/"alarms.csv"),"environment arm")
    require(len(records)==len(arms)==15,"Missing host comparisons")
    comparisons,alarms=[],[]
    changes,won,lost=0,0,0
    for e in INTERNAL:
        for arm in (*BASELINES,"majority"):
            rev=arm=="majority"
            r=records[e,"reversal" if rev else "contrast",arm]
            gpu,host,x,y,d=[int(r[k]) for k in ("gpu_wins","cpu_wins","gpu_only","cpu_only","threshold_changed")]
            require(0<=gpu-x==host-y<=min(gpu,host) and gpu+y<=32 and d==int((gpu>=26)!=(host>=26)) and
                    r["unit"]==("proportion" if rev else "pp"),"Unpaired CPU and accelerator results")
            changes+=d
            won+=y
            lost+=x
            desc="多数反转" if rev else "C 减 "+NAMES[arm]
            comparisons.append([NAMES[e],desc,gpu,host,x,y,"是" if d else "否",r["sign_changed"],
                                r["compared"],ci(r,"delta",6,100 if rev else 1,("_low","_high"))])
        for name in ("zero","contrast","state","direct","fir"):
            z=arms[e,name]
            flags=[int(z[k]) for k in ("gpu_bad","cpu_bad","new_bad","lost_bad")]
            require(int(z["starts"])==8192 and flags[0]+flags[2]==flags[1]+flags[3],
                    "Changed alarm or validity accounting")
            alarms.append([NAMES[e],NAMES[name],z["identical_actions"],z["sign_changed"],
                           z["undefined_gpu"],z["undefined_cpu"],*flags])
    require((changes,won,lost)==(stats["rule_changes"],stats["wins_gained"],stats["wins_lost"]),
            "Wrong total number of flips")
    return f"""### 换成 CPU 后，闭环反馈是否改变原决策

[平台复核](../docs/WAVE10_HOST_RESULTS.md)依照[冻结方案](../docs/WAVE10_HOST_FEEDBACK.md)重新运行 192 个原始批次，使用同一组输入与权重，保留各自完整的批量结构。每一步根据 CPU 演化出来的状态重新观测、计算和执行动作。三个任务共用原有 24,576 个初态。对照原加速器结果，重新算 12 个主比较和 3 个多数反转事件。每项仍有 32 个配对块，按原门槛 26 票检查。这里重放了 {stats['paired_decisions']} 个判断，CPU 新增 {won} 票、失去 {lost} 票，{changes} 项跨越门槛。它们不增加原有独立样本或检验数。

原列与 CPU 列是整块合格次数，单侧两列对应只在一个平台成立的块。“符号变化”按可比较初态计，包括从零变为非零或相反。多数反转对应每个初态是否同时有正的一步总节省和负的长期收益。末列为 CPU 减原平台的平均配对差，每个任务的前四行按收益百分点，多数反转按初态比例的百分点。区间以块重采样，缺失时不补值。

{table(["任务","比较","原","CPU","仅原","仅 CPU","跨门槛","符号变化","可比","平均差 pp"],comparisons)}

下表逐策略列出 32 个块中动作数组摘要完全相同的数量，其余各列按 8,192 个初态计。收益异号包括零。异常包含收益不可用或指定报警。新增与消失按两平台各自的联合异常集合求差，一个初态的报警时间改变不必然改变这个集合。零控制自身的有效收益恒为零。

{table(["任务","策略","同动作块","收益异号","原缺失","CPU 缺失","原异常","CPU 异常","新增","消失"],alarms)}

[区组票数](wave10_archive/host_feedback/blocks.csv) · [逐策略异常](wave10_archive/host_feedback/arm_blocks.csv) · [复核记录](wave10_archive/host_feedback/audit.json)。结果只涉及本次两种计算路径的对比。同一平台上复原命令、跨平台逐轨迹一致和原统计判定稳定是三个不同要求。"""


def scientific(x):
    return "—" if x in (None,"") else f"{float(x):.2e}"


def actuation(a):
    path=a/"actuation"
    if not (path/"audit.json").is_file():
        return ""
    primary,secondary="accelerator_plant","host_plant"
    meta=read(path/"audit.json")["observations"]
    commands=lookup(rows(path/"commands.csv"),"plant env arm precision")
    fields=lookup(rows(path/"plant.csv"),"plant env quantity")
    require(len(commands)==60 and len(fields)==30 and set(meta)=={primary,secondary},"Replay group missing")
    costs,actions=[],[]
    for source,location in ((primary,"原平台"),(secondary,"CPU 先导")):
        v=meta[source]
        target=(327,759,159232000,97152000) if source==primary else (6,12,3072000,1536000)
        require((v["jobs"],v["policies"],v["charges"],v["decisions"])==target,"Wrong audit scope")
        for e in INTERNAL:
            line=[location,NAMES[e]]
            group=[fields[source,e,k] for k in ("field","effort","cost","cumulative","physical_flag")]
            require(len({x["values"] for x in group})==1,"Mismatched replay ledgers")
            costs.append([*line,group[0]["values"],*(x["different"] for x in group),
                          group[3]["nonfinite"],group[3]["class_changed"],scientific(group[3]["max_abs"])])
            if source!=primary:
                continue
            for arm in ("contrast","state","direct","fir"):
                r,h,w=(commands[source,e,arm,mode] for mode in ("native","host","wide"))
                require(int(r["decisions"])==int(r["fits"])*256*500 and
                        int(r["finite_equal"])+int(r["finite_different"])+int(r["nonfinite_equal"])+
                        int(r["nonfinite_different"])==int(r["decisions"]),"Unaccounted command")
                actions.append([NAMES[e],NAMES[arm],r["fits"],r["equal_digests"],r["finite_equal"],
                                r["finite_different"],r["nonfinite_equal"],r["nonfinite_different"],
                                scientific(r["max_abs"]),h["over_1e6"],w["over_1e6"]])
        require(sum(int(r["values"]) for (m,e,k),r in fields.items() if m==source and k=="field")==v["charges"]
                and sum(int(r["decisions"]) for (m,e,k,mode),r in commands.items()
                        if m==source and mode=="native")==v["decisions"],"Incorrect sum of command or cost counts")
    return f"""### 从原始测量和权重重新计算动作

[执行审计](../docs/WAVE10_ACTUATION_AUDIT.md)读入 327 个原批次的稀疏观测配置、外力、初值、噪声、权重及实际动作。保持原批量大小和顺序，固定执行记录中的动作，重建含噪观测和延迟动作输入。对 759 个主策略拟合重新算出 97,152,000 个八维动作。这里只核对已访问历史上的映射，重新算出的命令没有替换原控制输入。

“同摘要”按完整动作数组计。随后四列把每个动作分到互斥的四类，即全部有限且相等、全部有限且不同、含非有限值且逐项一致、含非有限值且不同。同位置的 NaN 和同号无穷分别视为一致。最大差取有限坐标对的绝对误差。最后两列将同一组加速器传感器读数分别送入 CPU 单精度和显式双精度读出，统计任一有限坐标差超过 10⁻⁶ 的动作数。

{table(["任务","策略","拟合","同摘要","有限同","有限异","非有限同","非有限异","最大差","CPU 超限","双精度超限"],actions)}

逐期成本核查包括零动作和同批其他策略。原平台每个量有 159,232,000 个记录位置。另取名单开头六个批次，在 CPU 上固定动作重新积分。下表前五列差异均按策略、初态和时刻的组合计。累计代价非有限位置及非有限类别变化另列，末列为累计代价在有限位置的最大绝对差。

{table(["积分","任务","位置","场项差","费用差","当期差","累计差","报警差","累计非有限","类别差","最大差"],costs)}

[动作逐组核查](wave10_archive/actuation/commands.csv) · [成本逐组核查](wave10_archive/actuation/plant.csv) · [原始计数](wave10_archive/actuation/replay.json.gz)。同平台的一致性检验复用原积分器，不能排除两次运行共有的实现错误。"""


def platform(a):
    path=a/"actuation"
    if not (path/"platform.json").is_file():
        return ""
    union=read(path/"platform.json")
    data=[]
    for e in INTERNAL:
        stats=union[e]
        field=stats["field_1pct"]
        alarm=stats["alarm_changed"]
        invalid=stats["invalid_changed"]
        for item in (field,alarm,invalid):
            require(0<=item["starts"]<=256 and item["starts"]<=item["slots"]<=500*item["starts"],
                    "Incorrect union of mask entries")
        data.append([NAMES[e],field["starts"],fmt(field["median_first"],1),alarm["slots"],alarm["starts"],
                     fmt(alarm["first"],0),fmt(alarm["median_first"],1),invalid["slots"],invalid["starts"]])
    return f"""### 固定动作跨平台回放时，多少条初态的报警改变

六批先导中每个任务的两批共用同一组 256 个初态。下表在同一初态和时刻上对所有策略取并集，包括非主策略。场项差超过原值绝对值与 1 中较大者的 1% 记为超限。报警差与累计代价非有限状态差均比较两台设备在同一时刻的指示量。时点数按初态与时刻计，轨迹数按不同初态计。时刻的中位数只使用确有差异的初态。

{table(["任务","场超限轨迹","首次中位","报警差时点","报警差轨迹","最早报警差","首次中位","无效差时点","无效差轨迹"],data)}

这些先导由任务顺序决定，不能外推到整个样本。[逐策略统计](wave10_archive/actuation/platform.csv) · [逐初态记录](wave10_archive/actuation/differences.csv)。"""


def _paired_outcomes(path,pooled,pairs,delta):
    """Audit all four joint alarm strata before describing the post hoc gain transitions."""
    from collections import Counter
    fields="environment arm dataset training_label"
    cells=lookup(rows(path/"transitions.csv"),fields+" fixed_alarm online_alarm")
    means=lookup(rows(path/"by_seed.csv"),fields+" mode horizon")
    require((len(cells),len(means))==(1560,5850),"Incomplete matched strata")
    out=[]
    names=("ok","loss","undefined")
    neural=("211","223","227","229","233","239","241","251")
    for e in INTERNAL:
        for arm in ("zero","contrast","state","direct","fir"):
            changes=Counter()
            worse=0
            for ds in ("310017","310019","310031","310043","310049"):
                within=Counter()
                for label in {"zero":("0",),"fir":("42",)}.get(arm,neural):
                    key=(e,arm,ds,label)
                    group=Counter()
                    for l in ("0","1"):
                        for r in ("0","1"):
                            row=cells[(*key,l,r)]
                            split={(l,r,a,b):int(row[a+"_to_"+b]) for a in names for b in names}
                            require(sum(split.values())==int(row["paths"]) and min(split.values())>=0,
                                    "Bad stratum counts")
                            group.update(split)
                    require(sum(group.values())==256,"Incomplete start bank")
                    for j,mode in enumerate(("fixed","online")):
                        v=means[(*key,mode,"500")]
                        actual=[sum(n for k,n in group.items() if k[j]=="1"),
                                sum(n for k,n in group.items() if k[j+2]!="ok"),
                                sum(n for k,n in group.items() if k[j+2]=="undefined")]
                        require(int(v["paths"])==256 and actual==[int(v[t]) for t in
                                ("physical_count","adverse_count","undefined_gain")],"Changed seed totals")
                    within.update(group)
                worse+=sum(n*(int(a=="ok")-int(b=="ok")) for (_,_,a,b),n in within.items())>0
                changes.update(within)
            tag=(e,arm,"all")
            flags=pairs[(*tag,"fixed","500","physical")]
            first=pooled[(*tag,"fixed","500")]
            last=pooled[(*tag,"online","500")]
            left,right=[int(z["adverse_count"]) for z in (first,last)]
            total=sum(changes.values())
            for i,field in enumerate(("neither","online_only","reference_only","both")):
                require(int(flags[field])==sum(n for (l,r,_,_),n in changes.items() if 2*int(l)+int(r)==i),
                        "Mismatched alarm pair")
            require(left==sum(n for (_,_,a,_),n in changes.items() if a!="ok") and
                    right==sum(n for (_,_,_,b),n in changes.items() if b!="ok"),"Wrong adverse margins")
            diff=delta[(*tag,"fixed","500","adverse")]
            require(total==int(diff["paths"]) and int(diff["undefined"])==0 and
                    abs(float(diff["delta"])-(right-left)/total)<1.e-12,"Bad adverse difference")
            if e=="turb" and arm!="zero":
                moved=[sum(n for (l,r,a,b),n in changes.items() if
                           int(l=="1" or r=="1")==flag and (a=="ok")==start_ok and (b=="ok")!=start_ok)
                       for flag in (0,1) for start_ok in (True,False)]
                interval=ci(dict(x=diff["delta"],x_lo=diff["low"],x_hi=diff["high"]),"x",3,100)
                out.append([NAMES[arm],left,right,*moved,right-left,interval,worse])
    return out


def feedback_pair(a):
    path=a/"feedback_pair"
    if not (path/"audit.json").is_file():
        return ""
    x=read(path/"audit.json")
    require((x["panels"],x["recomputations"],x["bootstrap"],x["seed"],x["distinct_starts_per_task"],
             x["pilot_included_in_all"])==(135,270,20000,20261217,1280,True),"Incomplete crossed replay")
    p=lookup(rows(path/"endpoints.csv"),"environment arm scope mode horizon")
    q=lookup(rows(path/"discordance.csv"),"environment arm scope reference horizon event")
    d=lookup(rows(path/"differences.csv"),"environment arm scope reference horizon metric")
    require((len(p),len(q),len(d))==(450,720,1500),"Incomplete replay comparison")
    def number(e,arm,scope):
        return 256 if scope=="pilot" else 1280*(8 if arm in ("contrast","state","direct") else 1)
    def rate(k,event):
        r=q[(*k,event)]
        n=number(*k[:3])
        both,first,last,neither=[int(r[t]) for t in ("both","reference_only","online_only","neither")]
        require(n==int(r["paths"])==both+first+last+neither and min(both,first,last,neither)>=0,
                "Pair counts changed")
        if k[1]!="any_control":
            for m,num in ((k[3],first+both),("online",last+both)):
                v=p[(*k[:3],m,k[4])]
                require(int(v["paths"])==n and int(v[event+"_count"])==num and
                        abs(float(v[event])-num/n)<1.e-12,"Event margins changed")
            v=d[(*k,event)]
            require(int(v["paths"])==n and int(v["undefined"])==0 and
                    abs(float(v["delta"])-(last-first)/n)<1.e-12,"Difference changed")
        return [first,both,last]
    def interval(r,units=1):
        return ci(dict(x=r["delta"],x_lo=r["low"],x_hi=r["high"]),"x",3,units)
    summary,flow=[],[]
    for k in q:
        if k[-1]=="physical":
            for event in ("physical","invalid_cost"):
                rate(k[:-1],event)
    for e in INTERNAL:
        for arm in ("zero","contrast","state","direct","fir"):
            tag=(e,arm,"all")
            gpu,fixed,online=[p[(*tag,m,"500")] for m in ("accelerator","fixed","online")]
            deltas=[interval(d[(*tag,m,"500","gain_pct")]) for m in ("fixed","accelerator")]
            summary.append([NAMES[e],NAMES[arm],number(*tag),
                            *[fmt(v["gain_pct"]) for v in (gpu,fixed,online)],*deltas,
                            *[v["invalid_cost_count"] for v in (gpu,fixed,online)]])
    for scope,name in (("pilot","先导"),("all","全部")):
        for arm in ("zero","contrast","state","direct","fir","any_control"):
            key=("turb",arm,scope,"fixed","500")
            diff=interval(d[(*key,"physical")],100) if arm!="any_control" else "—"
            flow.append([name,NAMES.get(arm,"四臂并集"),number(*key[:3]),
                         *rate(key,"physical"),diff,*rate(key,"invalid_cost")])
    changes=_paired_outcomes(path,p,q,d)
    return f"""### 相同初态换回反馈后，哪些告警仍在

在[原交叉研究的 135 个批次](../docs/WAVE10_FIXED_FEEDBACK.md)上，CPU 分别作两种计算。固定组执行原加速卡命令，闭环组每期根据 CPU 上的观测重新执行控制器。每个输入批次中，CPU 两种计算的未控场摘要、动作、累计成本和首次异常必须相同。加速卡和 CPU 的收益分别使用各自的未控轨迹。固定命令只用于回放。

下表在 H500 报告收益百分比及闭环减两个参照的配对差，单位为百分点。末三列计累计代价非有限的轨迹，顺序与三列收益相同。缺一条也不计算整体均值。每个任务有 1,280 个不同初态，三种神经策略的每个初态对应八个训练标签。零控制和 FIR 各只计一次。

{table(["任务","组","记录数","加速卡","固定","闭环","闭环减固定","闭环减加速卡","卡无效","固定无效","闭环无效"],summary)}

六批先导中有两批属于 Turb，共 256 个起点。下表将先导和包含它的全集分别列出。前三个计数列按 H500 前是否曾有物理告警配对，差为闭环减固定的告警率百分点。末三列按累计成本非有限配对。四臂并集先在每个初态上合并训练标签和策略，再比较两种回放。剩余起点在两边都没有该事件。

{table(["范围","组","记录数","仅固定","均报警","仅闭环","报警率差","仅固定无效","均无效","仅闭环无效"],flow)}

下面事后拆分 Turb 的 H500 配对。负收益或收益未定义均计为不良。按这两次 CPU 运行是否都未报警分层，“新增”指从非负转为不良，“恢复”指反向转变。两层的新增之和减恢复之和等于净增数。报警与否受运行方式影响，分层统计只用于核账。末列在每个数据集内合并原有训练标签后计数，五个数据集共享训练标签。未追加检验。[完整转移表](wave10_archive/feedback_pair/transitions.csv) · [按起点解释](../docs/WAVE10_HOST_RESULTS.md)。

{table(["组","固定不良","闭环不良","均未报警新增","均未报警恢复","有报警新增","有报警恢复","净增","不良率差（百分点）","净增数据集数 / 5"],changes)}

区间是 20,000 次配对重采样的逐项描述。训练标签在数据集间交叉，轨迹在数据集内抽取。先导区间只重采样原有起点。未见事件给出的零宽区间不能证明总体风险为零。反馈使之后整段命令和物理历史都可能变化。此对比无法区分哪种浮点轨迹更接近真解，也不增加独立重复数。[逐批结果](wave10_archive/feedback_pair/by_seed.csv) · [五个期限](wave10_archive/feedback_pair/endpoints.csv) · [成对事件](wave10_archive/feedback_pair/discordance.csv) · [全部差值和区间](wave10_archive/feedback_pair/differences.csv) · [命令指纹](wave10_archive/feedback_pair/actions.csv)。"""


def stream_inventory(a):
    directory=a/"streams"
    meta=read(directory/"streams.json")
    fits=meta["fits"]
    require((meta["epoch_pairs"],meta["shared_160_orders"],fits["later_fits_prior_internal"],
             fits["later_fits_prior_external"])==(472,295,96,60),"Wrong epoch overlap")
    require(meta["possible_vote_changes"]=={"external":2,"any":4} and
            meta["separated"]["prior_overlaps"]==0 and meta["original"]["prior_overlaps"]==472 and
            [(x["entries"],x["distinct_state_count"]) for x in meta["screen"]]==[(64,49),(64,64),(64,64)],
            "Incorrect seed inventory")
    checks=lookup(rows(directory/"exposed_votes.csv"),"scope env first second")
    require(len(checks)==108,"Incomplete sensitivity bounds")
    table_rows=[]
    for (scope,e,x,y),r in checks.items():
        if scope!="any" or not int(r["possible_change"]):
            continue
        b=checks["external",e,x,y]
        name={**NAMES,"ph.fixed":"固定增益 pH"}
        table_rows.append([NAMES[e],name[x],name[y],r["original"],b["low"]+"–"+b["high"],r["low"]+"–"+r["high"]])
    require(len(table_rows)==4,"Incomplete sensitive directions")
    return f"""### 初态不重复仍可能共享训练随机数

[生成器审计](../docs/WAVE10_CG_EPOCHS.md)发现两处跨用途或跨研究的复用。两者都发生在训练阶段。没有观察到这两条路径把测试状态送入训练。它们限制了可以主张的独立性。重新抽样本身也会改变训练结果，因而前后差不能解释为依赖关系的净因果效应。

- Turb 早期反馈开发组在 32 批中共启动 64 次生成器，但只有 49 个不同初始状态。前 15 批的外力与后 15 批的抽样和噪声复用了初始状态。两份[预先规定的修正](../docs/WAVE10_STREAM_REPAIR.md)分别只改其中一侧。八个候选使用相同的训练批次。
- ControlGym 后一轮的 32 个块在每个任务内没有轮次种子重叠，但其中 8 个标签与早期内部训练标签正好相差 1,000。每个标签有 59 轮共用种子。其中 5 个标签还与前一轮 ControlGym 重叠。重建 160 项的采样次序确认了 295 对相同排列。数据本身不同。96 次随机动力学拟合受影响，C、S、D、FIR 及确定性线性模型不使用这些轮次。

允许涉及这些拟合的方向在受影响块上任意改变投票。表中列出所有可能跨过 26 票的方向。每项原分母都是 32。各区间是逐方向的逻辑范围，不能同时任意取值。

{table(["任务","比较方","参照","原胜数","仅 5 块","全部 8 块"],table_rows)}

两组技术复算保留原始结果，不增加独立样本、正式检验或原研究作业数。[种子清单](wave10_archive/streams/generator_ranges.csv) · [修正清单](wave10_archive/streams/generator_repaired.csv) · [逐轮配对](wave10_archive/streams/epoch_overlaps.csv) · [54 个方向的范围](wave10_archive/streams/exposed_votes.csv)。"""


def epoch_replay(a):
    d=a/"cg_epochs"
    if not (d/"summary.json").exists():
        return ""
    meta=read(d/"summary.json")
    require((meta["jobs"],meta["train"],meta["eval"],meta["original_votes"],meta["original_threshold"],
             meta["draws"],meta["seed"],meta["added_tests"])==(216,96,120,1728,26,20000,20261217,0),
             "Incomplete epoch check")
    labels={**NAMES,"ph.fixed":"固定增益 pH","lowrank":"低秩"}
    decisions=lookup(rows(d/"decisions.csv"),"env first second")
    pairs=lookup(rows(d/"paired.csv"),"env arm horizon objective scope metric")
    require(len(decisions)==54 and len(pairs)==1320,"Incomplete external comparisons")
    x=y=flips=added=lost=0
    moves=[]
    for (e,left,right),r in decisions.items():
        n,m,g,l,lo,hi=(int(r[k]) for k in ("original","revised","gained","lost","low","high"))
        require(n+g-l==m and lo<=m<=hi and lo<=n<=hi and
                ((m>=26)!=(n>=26))==bool(int(r["threshold_changed"])),"Incompatible counts")
        x+=n>=26
        y+=m>=26
        flips+=(m>=26)!=(n>=26)
        added+=g
        lost+=l
        if g+l or lo<26<=hi:
            moves.append([NAMES[e],labels[left],labels[right],n,g,l,m,"是" if (n>=26)!=(m>=26) else "否"])
    require((x,y,flips,added,lost)==tuple(meta[k] for k in ("original","revised","changed","gained","lost")),
            "Wrong revised decisions")
    def diff(r):
        return ci(r,"change",3,suffix=("_low","_high"))
    panel=[]
    for e in ("cg_burgers","cg_ac","cg_ks"):
        for name in meta["arms"]:
            def pick(obj,scope,k):
                return pairs[e,name,"100",obj,scope,k]
            z=pick("project","affected","gain")
            panel.append([NAMES[e],labels[name],fmt(z["original"]),fmt(z["revised"]),diff(z),
                          diff(pick("project","all","gain")),diff(pick("native","affected","gain")),
                          fmt(pick("project","affected","adverse")["change"],3,100)])
    selection=lookup(rows(d/"validation.csv"),"env dataset label method")
    picked=[v for (e,ds,t,method),v in selection.items() if e=="cg_ks" and method=="ph"]
    require(len(selection)==96 and len(picked)==8 and
            all(r["original_epoch"]==r["revised_epoch"]=="60" for r in picked),
            "Wrong number of matched training histories")
    def ks(h,k):
        return pairs["cg_ks","ph",h,"project","affected",k]
    short=ks("20","gain")
    long=ks("100","gain")
    tail=ks("100","cvar10")
    return f"""### 更换重叠的训练轮次后

对所有受影响的训练配置重新拟合。96 个拟合和 120 个控制评测共用原数据、初始化、验证准则、控制预算和测试输入。只改变每个受影响训练的前 59 个轮次种子。其余块和方法沿用原结果。按原 26 票门槛，原先有 {x}/54 个方向达到门槛，复算后有 {y}/54 个。其中 {flips} 个方向改变判定。1,728 个逐块方向中增加 {added} 票、失去 {lost} 票。下表列出票数具有理论跨线可能或实际发生过投票变化的全部方向。

{table(["任务","比较方","参照","原票数","增加","失去","复算票数","判定变化"],moves)}

下表为 H100。原收益和复算收益针对 8 个受影响块，以项目成本计算。收益差为复算减原结果，单位为百分点。方括号为整块配对重采样的 95% 逐项区间。32 块统计包括 24 个原样复用的块。原生目标单列，最后一列是 8 个受影响块中不良率的百分点变化。

{table(["任务","控制器","原收益","复算收益","8 块收益差","32 块收益差","8 块原生差","不良率差"],panel)}

**投票结论对部分大幅变化不敏感。** 事后查看 ControlGym KS 的 pH，8 个受影响块两次都选择第 60 轮，验证损失的相对变化绝对值都不到 3%。H20 平均收益变化 {diff(short)} 个百分点，H100 变化 {diff(long)} 点，后者的最差 10% 变化 {diff(tail)} 点。训练标签 1233 单块的 H100 收益变化为 −206.80 点，分数仍全部有限。全体 96 个配对拟合中有 {sum(r["original_epoch"]!=r["revised_epoch"] for r in selection.values())} 个改变了验证集选出的轮次。各自沿用原选择规则。[全部验证记录](wave10_archive/cg_epochs/validation.csv)。

![外部 KS 的八个 pH 拟合及早晚收益变化](wave10_figures/cg_epochs.png)

本次复算没有独立的新测试初态，保留原投票作为预先指定的分析。差值同时含有随机改变训练顺序的影响。[216 项记录](wave10_archive/cg_epochs/ledger.csv) · [逐块成本和风险](wave10_archive/cg_epochs/by_block.csv) · [全部 H20、H100 区间](wave10_archive/cg_epochs/paired.csv) · [逐票核对](wave10_archive/cg_epochs/events.csv) · [全部判定](wave10_archive/cg_epochs/decisions.csv)。"""


def dev_replay(a):
    d=a/"dev_streams"
    if not (d/"summary.json").exists():
        return ""
    meta=read(d/"summary.json")
    require((meta["jobs"],meta["original"],meta["starts"],meta["methods"],meta["draws"],meta["seed"],
             meta["blocks"],meta["added_tests"])==(16,8,32,8,20000,20261217,1,0),
            "Incomplete development sensitivity")
    names="objective coverage scale horizon rule metric"
    stats,delta,switch=[lookup(rows(d/(f+".csv")),names) for f in ("endpoints","changes","discordance")]
    require((len(stats),len(delta),len(switch))==(5760,3840,2240),"Incomplete stream summaries")
    for key,x in delta.items():
        y,z=stats[key],stats[(*key[:4],"original",key[-1])]
        if not y["estimate"] or not z["estimate"]:
            require(not x["estimate"],"Filled missing contrast")
        else:
            require(math.isclose(float(x["estimate"]),float(y["estimate"])-float(z["estimate"]),
                                 rel_tol=2.e-8,abs_tol=1.e-10),"Unpaired change")
        if key in switch:
            count=switch[key]
            require(int(count["original"])+int(count["new"])==int(count["revised"])+int(count["resolved"]) and
                    abs(32*float(x["estimate"])-int(count["new"])+int(count["resolved"]))<1.e-10,
                    "Unpaired development counts")
    def interval(r):
        return ci(dict(x=r["estimate"],x_lo=r["low"],x_hi=r["high"]),"x")
    table_rows=[]
    signs=[]
    for arm in ("original","drive","sample"):
        sign=[]
        for h in ("20","50","100","200","500"):
            keys=[k for k in stats if k[3:]==(h,arm,"gain")]
            require(len(keys)==32 and all(stats[k]["estimate"] and
                    not float(stats[(*k[:-1],"failure")]["estimate"]) for k in keys),
                    "Development count or alarm changed")
            sign.append(sum(float(stats[k]["estimate"])>0 for k in keys))
            if h in ("200","500"):
                require(all(float(stats[k]["estimate"])<0 for k in keys),"Long signs changed")
            if h=="500":
                require(all(float(stats[(*k[:-1],"adverse")]["estimate"])>.5 for k in keys),
                        "Adverse minority")
        signs.append(sign)
    require(signs==[[32,31,2,0,0],[32,32,2,0,0],[32,31,2,0,0]],"Development signs changed")
    summaries=[]
    for (rule,name) in (("drive","外力"),("sample","抽样和噪声")):
        subset=[k for k in delta if k[3]=="500" and k[4]==rule and k[5]=="gain"]
        require(len(subset)==32,"Missing H500 arm")
        changes=[float(delta[k]["estimate"]) for k in subset if delta[k]["estimate"]]
        adverse=[switch[(*k[:-1],"adverse")] for k in subset]
        prev,curr,n,r=(sum(int(z[field]) for z in adverse)
                        for field in ("original","revised","new","resolved"))
        span=fmt(min(changes))+" 至 "+fmt(max(changes)) if changes else "无可用差值"
        summaries.append(f"仅改变{name}的 32 个配置中有 {len(changes)} 个可计算 H500 收益差，范围为 {span} 个百分点。1,024 组配置与初态配对中，负收益从 {prev} 组变为 {curr} 组，新增 {n} 组，转为非负 {r} 组。")
        for k in subset:
            if k[2]!="0.5":
                continue
            g=k[:-1]
            orig=stats[(*k[:4],"original","gain")]
            c=delta[(*g,"cvar10")]
            risk=delta[(*g,"adverse")]
            table_rows.append([name,k[0],k[1],fmt(orig["estimate"]),interval(delta[k]),
                               interval(c),fmt(risk["estimate"],2,100)])
    chosen=[k for k,x in delta.items() if k[3]=="500" and k[-1]=="gain" and
            float(x["low"])*float(x["high"])>0]
    largest=max((k for k in delta if k[3]=="500" and k[-1]=="cvar10"),
                key=lambda k:abs(float(delta[k]["estimate"])))
    only=("contrast","joint8","0.25","500","drive","gain")
    require(chosen==[only] and largest==("direct","onpolicy","0.5","500","sample","cvar10"),
            "Development contrast summary changed")
    return f"""### Turb 开发筛选对改变训练批次的敏感性

复用开发数据 42 和训练标签 101，在 32 个共同起点上比较 8 种估计器、4 档部署幅度和 5 个期限。外力修正只换前 15 批的外力，抽样修正只换末 15 批的训练样本索引及噪声。两种方案各保留 64 次原始分配中的 49 次。

三种训练方案下，H20 的 32 个配置均获得正平均收益。H50 为 31、32、31 个，H100 各剩 2 个，H200 和 H500 全为负。H500 每个配置都有过半起点损失，所有代价有效且没有告警。{"".join(summaries)}

64 个 H500 平均收益差的逐项区间中，仅外力修正下 contrast/joint8、幅度 0.25 的区间排除零，差值为 {interval(delta[only])} 个百分点。尾部变化绝对值最大的是抽样修正下 direct/onpolicy、幅度 0.5，差值为 {interval(delta[largest])} 个百分点。两项均为事后描述，区间没有做多重校正。换批次也引入了通常的拟合波动，不能把差异全部归因于随机数复用。

![开发筛选的收益反转及尾部变化](wave10_figures/dev_streams.png)

下表统一使用训练时的幅度 0.5。列出 H500 平均收益、收益差、最差 10% 条件均值差和不良率差。差值均为复算减原结果，以百分点计。区间只在同一组 32 个起点上配对重采样，不能表示重新训练的不确定性。配置之间共享初态，失败总数不代表不同初态数。

{table(["改变项","目标","覆盖方案","原收益","收益差","尾部差","不良率差"],table_rows)}

[执行记录](wave10_archive/dev_streams/ledger.csv) · [全部配置](wave10_archive/dev_streams/endpoints.csv) · [全部差和区间](wave10_archive/dev_streams/changes.csv) · [首次事件](wave10_archive/dev_streams/first_events.csv) · [事件变化](wave10_archive/dev_streams/discordance.csv)。"""


def technical(a):
    path=a/"checks/summary.json"
    if not path.exists():
        return ""
    record=read(path)
    devices=record["devices"]
    groups=record["groups"]
    require(record["complete"] and record["new_independent_tests"]==0 and
            (record["checks"],devices["cpu"]["jobs"],devices["cuda"]["jobs"])==(2075,1020,1055),
            "Technical assignment error")
    names={"inspection":"输入、权重、动作及成本核对","mask":"先导逐步差异定位",
           "host_pilot":"固定命令 CPU 先导","actuation":"原设备逐步重放",
           "independent_host":"独立块在 CPU 重新闭环","crossed_fixed":"交叉组 CPU 固定命令",
           "crossed_online":"交叉组 CPU 重新闭环","cg_epochs":"外部训练轮次修正",
           "dev_streams":"Turb 开发流修正","crossing":"首次超支与固定时刻干预","separation":"场距离与自由演化",
           "panel_width":"Jets 评测批量和策略位置复核","rehearsal":"匿名代码重建 Jets 首块",
           "field_flux":"真场提案的通量积分","field_gradient":"选中起点的梯度形式积分"}
    require(set(names)==set(groups),"Missing technical costs")
    data=[]
    for name,label in names.items():
        r=groups[name]
        data.append([label,("CPU" if r["device"]=="cpu" else "加速卡"),r["jobs"],fmt(r["seconds"]/3600,3)])
    return f"""### 单列复核成本

下列 2,075 项技术复核复用原实验的输入或拟合，包括逐步重放和训练随机数敏感性。它们在 41,928 项研究作业之外，没有新增独立检验。按成功执行记录内的计时窗口，CPU 共 {fmt(devices["cpu"]["process_hours"],1)} 进程小时，加速卡共 {fmt(devices["cuda"]["process_hours"],1)} 进程小时。

{table(["用途","设备","项数","进程小时"],data)}

同卡并行时会重复计算经过的时间，进程小时不能换算成独享卡时、费用或能耗。首轮 6 个输入检查因噪声帧数校验错误而中止，修正后检查全部 501 帧，控制器按时间只接收前 500 帧。失败尝试没有计入这些时长。[计时范围](../docs/WAVE10_TECHNICAL_INDEX.md) · [逐项记录](wave10_archive/checks/assignments.csv) · [历史检查与失败](wave10_archive/checks/inspections.json)。"""


def multiplicity(a):
    path=a/"all_families"
    if not (path/"vote_changes.csv").is_file():
        return ""
    names={"replication":"内部复核","phase":"相位与幅值","return":"上一动作反馈",
           "cg_blocks":"ControlGym","ks_blocks":"KS 历史","signed_replay":"正负动作"}
    sizes=dict(zip(names,(53,32,16,54,32,4),strict=True))
    data=lookup(rows(path/"vote_changes.csv"),"family environment event_or_left right")
    truth=lookup(rows(path/"sensitivity.csv"),"family environment event_or_left right")
    require(len(data)==191 and data.keys()==truth.keys() and {k[0] for k in data}==set(names),
            "Missing directional event")
    def boundary(f):
        return next(i for i in range(33) if 20*f*sum(math.comb(32,j) for j in range(i,33))<=2**32)
    pooled=boundary(191)
    totals=[0,0]
    tests=[]
    for f,n in sizes.items():
        threshold=boundary(n)
        panel=[(k,r) for k,r in data.items() if k[0]==f]
        require(len(panel)==n,"Directional family size changed")
        accepted=kept=fragile=original=0
        for k,r in panel:
            v=int(r["wins"])
            t=truth[k]
            require(0<=v<=32 and all(r[s]==t[s] for s in ("wins","passes","all_passes","changes")) and
                    (int(r["blocks"]),int(r["original_size"]),int(r["all_size"]))==(32,n,191) and
                    (int(r["threshold"]),int(r["all_threshold"]))==(threshold,pooled),
                    "Incorrect threshold or votes")
            for i,(b,p) in enumerate(((threshold,""),(pooled,"all_"))):
                success=int(v>=b)
                require(int(r[p+"passes"])==success and int(r[p+"flips"])==
                        (v-b+1 if success else b-v),"Changed vote distance")
                totals[i]+=success
            accepted+=v>=threshold
            kept+=v>=pooled
            original+=v==threshold
            fragile+=v==pooled
        tests.append([names[f],n,threshold,accepted,original,kept,fragile])
    curve=lookup(rows(path/"shared_failures.csv"),"correction labels_changed")
    require(len(curve)==10,"Incorrect shared failure panel")
    table_rows=[]
    counts=totals.copy()
    for j in range(5):
        cells=[j]
        for i,kind in enumerate(("registered","191")):
            r=curve[kind,str(j)]
            separate,common=int(r["per_test_min"]),int(r["common_min"])
            prefix="" if not i else "all_"
            check=sum(int(y[prefix+"passes"]) and int(y[prefix+"flips"])>j for y in data.values())
            require(int(r["initial"])==totals[i] and len(set(r["affected"].split()))==j and
                    check==separate<=common<=counts[i] and (j>0 or common==totals[i]),
                    "Invalid label sensitivity")
            counts[i]=common
            cells.extend([common,separate])
        table_rows.append(cells)
    return f"""### 哪些结论依赖校正范围或个别训练块

从[各组的观测记录](../paper/wave10/review/MULTIPLICITY.md)重算 191 个方向的 6,112 次块判定。各研究依照自己的方案分别校正时，合计 {totals[0]} 个方向通过。事后把全部方向一起做 Bonferroni 校正，门槛统一为 32 块中至少 {pooled} 块，保留 {totals[1]} 项。两列“刚通过”均指再有一个胜块变成负块就不通过的检验数。

{table(["研究","方向数","原门槛","原通过","原刚通过","统一后通过","统一后刚通过"],tests)}

下面做确定性压力测试。假设在所有研究中合计至多有指定数量的训练标签不可信，涉及的块一律判负，分母仍为 32。共用标签时，一处错误同时影响该标签上的全部比较。逐项挑选时，允许每个检验都挑对自己最不利的标签，得到更保守的下限。两组数字都是最少保留的通过数。

{table(["出错标签数","原校正共用","原校正逐项","统一校正共用","统一校正逐项"],table_rows)}

内部复核和上一动作反馈共用训练标签，另外四组各有自己的标签集合。共同校准、求解器缺陷和更改实验设计可能同时影响很多标签。这个敏感性分析无法为这些风险估计概率，也不能消除看到早期结果后再设计后续实验造成的选择影响。检验通过数不衡量控制器的总体胜率或效应大小。[逐项判定与翻转数](wave10_archive/all_families/vote_changes.csv) · [共用标签的最坏情形](wave10_archive/all_families/shared_failures.csv)。"""



def precision_short(a):
    where = a/"jets_precision/validation.json"
    if not where.is_file():
        return "仅凭这组证据无法判断风险是否低于 1%。"
    p = read(where)["precision"]
    status = "低于" if p["below_one_percent"] else "未低于"
    return (f"新抽 320 块后，五策略联合失败 {p['failures']:,}/81,920，"
            f"假设块间独立，单侧 95% 上界 {p['upper95']*100:.4f}%，{status} 1%。")


def precision(a):
    folder = a/"jets_precision"
    if not (folder/"validation.json").is_file():
        return ""
    report = read(folder/"validation.json")
    p = report["precision"]
    require((report["assignments"], report["blocks"], report["starts"], report["bootstrap_draws"],
             report["bootstrap_seed"], report["new_pairwise_tests"]) == (640,320,81920,20000,20261217,0)
            and p["blocks"] == 320 and p["starts"] == 81920 and p["alpha"] == .05 and
            report["periods"] == (320-report["numerical_aborts"])*640000, "Unverified Jets study")
    counts = lookup(rows(folder/"counts.csv"), "horizon arm")
    policy = lookup(rows(folder/"policy.csv"), "horizon arm metric")
    paired = lookup(rows(folder/"paired.csv"), "horizon left right metric")
    require(len(counts)==30 and len(policy)==350 and len(paired)==650 and
            all(v["blocks"]=="320" for v in (*counts.values(), *policy.values(), *paired.values())),
            "Incomplete precision summary")
    times = ["20","50","100","200","500"]
    names = ("zero","contrast","state","direct","fir","union")
    data, effects = [], []
    for name in names:
        label = "任一策略" if name=="union" else NAMES[name]
        last = counts["500",name]
        data.append([label, *(counts[h,name]["failure"] for h in times),
                     *(last[k] for k in ("failure_blocks","physical","latent","nonfinite","unavailable"))])
        if name != "union":
            line = [point(policy["500",name,k]) for k in ("cost","gain","cvar10")]
            adverse = point(policy["500",name,"adverse"],4,100)
            delta = "—" if name == "contrast" else point(paired["500","contrast",name,"gain_pp"])
            effects.append([label,*line,adverse,delta])
    group = [r for r in rows(folder/"risk_blocks.csv") if r["arm"]=="union" and r["horizon"]=="500"]
    x = [int(r["failure"]) for r in group]
    prod = math.prod(256-y for y in x)
    require(len(x) == 320 and [int(g["block"]) for g in group]==list(range(320)) and
            sum(x)==p["failures"]==int(last["failure"]) and sum(y>0 for y in x)==p["affected"] and
            str(prod)==p["ordered_survivor_product"] and
            p["below_one_percent"]==(prod*100**320>20*(256*99)**320), "Wrong decision on the union")
    commentary = ""
    if (a/"evidence/refit_inputs.json").is_file():
        from scripts.check_wave10_refit_inputs import checked
        require(len(checked(a))==320,"Unlinked input regeneration")
        h = lambda comparator,metric,t="500":paired[t,"contrast",comparator,metric]
        tail = h("direct","cvar10_change")
        diff = h("direct","cvar10_delta")
        adverse_counts = [round(float(policy["500",k,"adverse"]["mean"])*81920)
                          for k in ("contrast","state","direct","fir")]
        commentary=f"""

**收益取决于评价期限和对照。** C 比 S 的平均收益差在 20 期为 {point(h("state","gain_pp","20"),3)} 个百分点，200 期为 {point(h("state","gain_pp","200"),3)}，500 期为 {point(h("state","gain_pp"),3)}。对直接反馈 D，500 期 C 的收益差为 {point(h("direct","gain_pp"),3)} 个百分点，原始代价节省为 {point(h("direct","savings"),3)}。在全部起点中 C 严格胜过 D 的占比为 {point(h("direct","strict_win_all"),2,100)}%。C、S、D、FIR 各有 {adverse_counts[0]}、{adverse_counts[1]}、{adverse_counts[2]}、{adverse_counts[3]} 个起点收益为负或不可用。

两个尾部量的含义不同。分别取 C 和 D 各自最差的十分之一，再相减，得到 {point(tail,3)} 个百分点。先在相同起点算 C 减 D，再取这个差值最差的十分之一，得到 {point(diff,3)} 个百分点。前者可对应两组不同起点，后者描述换成 C 时相对 D 损失最大的那些起点。两项都按块内排序、块间等权计算。不能凭平均差值宣称 C 在所有情形下或在其他任务上更好。

[独立输入重建](wave10_archive/evidence/refit_inputs.json)匹配了 1,600 个划分、320 组评测输入和 2,560 组教师输入。[详细结果](../docs/WAVE10_JETS_PRECISION_RESULTS.md)列出全部期限与检查范围。"""
    return f"""### 新数据上的 Jets 联合失败率

**{precision_short(a)}** [追加方案](../docs/WAVE10_JETS_PRECISION.md)看过原组结果后另行锁定，没有复用那 32 个拟合块。在同一多跳变模拟器、相同观测和标称时钟下，每块重新生成训练数据，重训 C、S、D，重新拟合 FIR。把四个策略和零控制放进同一批次。清查了全部 337,920 条新初态指纹及早先的 76,488 个指纹。相同起点有多项报警也只计一次。因数值问题无法执行的整块有 {report['numerical_aborts']} 个，每个整块按 256 次失败计。

下表前五列数值是各期末前至少失败一次的起点数，分母均为 81,920。其余列统计到 500 期。各类报警可能重叠。收益不可用也计作失败，有限代价照常进入总计。

{table(["策略","20","50","100","200","500","涉及块","物理","潜态","非有限","收益不可用"],data)}

唯一带置信保证的量是第 500 期五策略的联合失败风险。设每块失败比例为 $X_b$，上界为 $1-(0.05\\prod_b(1-X_b))^{{1/320}}$。它允许块内任意相关，在各块独立的假设下也覆盖每个单独策略的边际风险。这里按块均匀抽取一个起点。整块出现任意一次报警的概率、原 pH 控制器、其他求解器和其他扰动不在保证内。

第 500 期的收益和尾部按每块 256 条路径计算后等权平均。最差十分之一使用小数权重。方括号是 20,000 次整块重采样的描述性区间，最后一列是 C 减该行策略。没有给原来的 191 项方向比较增加检验。

{table(["策略","代价","收益 %","最差十分之一 %","负收益或无效 %","C 差值（百分点）"],effects)}{commentary}

![新拟合的失败风险、长期收益与配对差](wave10_figures/jets_precision.png)

[统计摘要](wave10_archive/jets_precision/validation.json) · [首次报警](wave10_archive/jets_precision/first.csv) · [逐块计数](wave10_archive/jets_precision/risk_blocks.csv) · [逐块代价和尾部](wave10_archive/jets_precision/policy_blocks.csv) · [全部配对](wave10_archive/jets_precision/paired.csv) · [独立复核](../paper/wave10/review/REFITS.md)。"""


def width(a):
    d=a/"panel_width"
    if not (d/"validation.json").is_file():
        return ""
    meta=read(d/"validation.json")
    original=read(a/"jets_precision/validation.json")
    require((meta["blocks"],meta["starts"],meta["pairs"],meta["new_independent_tests"])==(320,81920,16,0)
            and meta["periods"]==1664000*(320-meta["numerical_aborts"])
            and meta["numerical_aborts"]==original["numerical_aborts"],"Incomplete numerical regrouping")
    counts=lookup(rows(a/"jets_precision/counts.csv"),"horizon arm")
    risks=lookup(rows(d/"risk.csv"),"horizon")
    prefix=lookup(rows(d/"prefix.csv"),"left right arm horizon metric")
    series=lookup(rows(d/"trace.csv"),"left right arm signal")
    require((len(risks),len(prefix),len(series))==(5,400,80),"Missing panel comparison")
    risk=[]
    for h in ("20","50","100","200","500"):
        r=risks[h,]
        require(r["P"]==counts[h,"union"]["failure"] and r["P_blocks"]==counts[h,"union"]["failure_blocks"]
                and r["starts"]=="81920" and r["blocks"]=="320","Different parent union")
        line=[h,*[r[k]+" / "+r[k+"_blocks"] for k in ("P","R","NF")]]
        for left,right in (("P","R"),("P","NF"),("R","NF")):
            add,loss=[r[k+"_"+left+"_"+right] for k in ("added","lost")]
            require(int(r[left])+int(add)-int(loss)==int(r[right]),"Unpaired risk change")
            line.append(add+" / "+loss)
        risk.append([*line,r["zero_disagree"]])
    track=[]
    labels={"PR":("zero","contrast","state","direct","fir"),
            "RN":("zero","contrast","state","direct"),
            "RF":("zero","fir","contrast","state"),"NF":("zero","contrast","state")}
    for pair,names in labels.items():
        for name in names:
            key=(*pair,name)
            parts=[series[key+(k,)] for k in ("action","field","effort","cumulative","alarm")]
            require(all(x["starts"]=="81920" and int(x["missing"])==meta["numerical_aborts"]*256 and
                        sum(int(x[q]) for q in ("same_bytes","different_bytes","missing_blocks"))==320
                        for x in parts),"Wrong denominator")
            ends=[prefix[key+("500",k)] for k in ("paid","reference","gain")]
            track.append([pair[0]+"→"+pair[1],NAMES[name],*(x["changed"] for x in parts),
                          *(x["changed"] for x in ends),fmt(ends[-1]["max_abs"],4)])
    return f"""#### 同一批 Jets 模型改变并行分组后的差异

[技术复核](../docs/WAVE10_PANEL_WIDTH.md)在读取新控制结果前确定。P 是原来的五策略评测，R 在同一复核进程中重复五策略，N 同时执行零控制、C、S、D，F 同时执行零控制、FIR、C、S。每块的三次调用顺序循环轮换。合并组取 N 的 C、S、D 和 F 的 FIR。各自沿用同次计算的零控制，任一零控制失败均计入合并组。训练中止的 {meta['numerical_aborts']} 块全部计失败，缺失轨迹不计作一致。

前三个结果列为失败起点数 / 涉及块数，后三个比较列为后者相对前者新增 / 不再失败的起点数。最后一列是 N 与 F 的零控制失败状态不同的起点数。每行分母都是 81,920 个起点和 320 块。原风险上限只使用 P。

{table(["期数","P","R","合并组","P→R","P→合并组","R→合并组","零控制不一致"],risk)}

以下各列均比较相同起点。前五列数字统计到第 500 期至少有一次记录值不同的起点。随后三列统计第 500 期总成本、零控制分母和收益的差异数。末列为收益差绝对值的最大值，单位为百分点。有任何一侧缺失时不报最大值。P→R 检查重算，R→N 和 R→F 同时涉及批次宽度及可能的位置变化，N→F 保持同一宽度。

{table(["对照","策略","动作","场代价","动作代价","累计","报警","末期代价","分母","收益","最大差"],track)}

相同的记录值不能证明未记录网格场逐位相同。字节比较另列，可区分数值相等但位型不同的记录。这些结果只覆盖本平台和指定的策略排列。[时序与指纹](wave10_archive/panel_width/trace.csv) · [首次差异](wave10_archive/panel_width/timing.csv) · [各期成本与收益](wave10_archive/panel_width/prefix.csv) · [按块失败](wave10_archive/panel_width/risk_blocks.csv) · [独立复算](../paper/wave10/review/REFITS.md)。"""


def rehearsal(a):
    root = a/"rehearsal"
    if not (root/"assignment.json").is_file():
        return ""
    from scripts import check_wave10_rehearsal as check
    expected = check.check(a)
    recorded = rows(root/"comparison.csv")
    require(len(expected)==len(recorded)==30, "Missing CPU horizon or policy")
    def matches(actual,target):
        if target is None:
            return actual==""
        if isinstance(target,float):
            return float(actual)==target
        return actual==str(target)
    for truth,row in zip(expected,recorded,strict=True):
        # The union has no cost or gain of its own. Its other columns are empty.
        require(set(row)==set(expected[0]) and all(matches(row[k],truth.get(k)) for k in row),
            "Unverified CPU reconstruction table")
    r=lookup(recorded,"horizon policy")
    info=read(root/"assignment.json")
    effects=[]
    for key in check.ref.s.ARMS:
        x=r["500",key]
        effects.append([NAMES[key],x["cost_changed"],x["gain_changed"],
                        x["gain_invalid_published"],x["gain_invalid_cpu"],
                        *(fmt(x["gain_"+k],4) for k in ("published","cpu","delta")),
                        x["added"],x["lost"]])
    u=r["500","union"]
    gaps=[]
    for tag in ("gain_published","gain_cpu"):
        pair=[r["500",name][tag] for name in ("state","direct")]
        gaps.append(fmt(float(pair[0])-float(pair[1]),3) if all(pair) else "未定义")
    return f"""### 匿名代码从头重建一个真实拟合块

在看到 320 块的控制结果之前，[指定第 0 块](../docs/WAVE10_REFIT_REHEARSAL.md)做软件复验。Linux 单线程 CPU 从种子生成训练数据、八组教师输入和评测输入，逐项匹配后，按每个神经策略 800 次更新重训并重拟合 FIR。匿名程序独立跑完 256 个起点和 500 期后才接触原先的评测结果。该次复验耗时 {fmt(info["runtime"]/60,1)} 分钟，保留 {len(info["earlier_attempts"])} 次更早的工程失败。

下表比较第 500 期存储的代价和收益，变化数按数值完全相等核算，同一位置的两个 NaN 视为相同。收益沿用各自的零控制，直接读取单精度记录，差值为 CPU 减原评测。若任一所需收益无效，相应均值留空。新增与消失分别统计仅 CPU 和仅原评测判失败的起点。

{table(["策略","代价变化数","收益变化数","原无效","CPU 无效","原收益 %","CPU 收益 %","差（百分点）","新增","消失"],effects)}

五策略联合失败从 {u["published"]}/256 变为 {u["cpu"]}/256，新增 {u["added"]} 个，消失 {u["lost"]} 个。S 减 D 的平均收益差从 {gaps[0]} 变为 {gaps[1]} 个百分点。输入相同并不固定不同设备上的训练小批次、掩码与随机噪声，教师输出、训练和评测数值都可能不同。单个预定块不能证明跨平台等效，也不增加独立样本或改写原风险界。[五个期限逐项对照](wave10_archive/rehearsal/comparison.csv) · [程序和输入核对](wave10_archive/rehearsal/receipt.json) · [复算方法](../paper/wave10/review/SIMULATION.md)。"""


def block_risk(a):
    d=read(a/"evidence/risk_design.json")
    single,pair=(d["pairs"][i] for i in ("0","1"))
    require(d["observations_used"]==0 and d["alpha"]=="1/20" and d["scale"]==10**18 and
            single["upper"]<d["scale"]//100 and pair["common_upper"]<d["scale"]//100<pair["lower"] and
            d["first_change_concentrated"]==51 and d["first_change_spread"]==57,
            "Unexpected design sensitivity")
    def percentage(x):
        return f'{100*x/d["scale"]:.6f}%'
    data=lookup(rows(a/"evidence/block_risk.csv"),"env arm")
    require(len(data)==15,"Wrong number of risk targets")
    body=[]
    for e in ("ks","jets","turb"):
        group=[data[e,k] for k in ("contrast","state","direct","fir","zero")]
        r=group[0]
        for x in group:
            require((x["blocks"],x["starts"])==("32","8192") and
                    all(r[k]==x[k] for k in ("invalid","failed","affected","rate","upper95","upper15")) and
                    int(x["failed"])==int(x["affected"])==int(x["invalid"])==int(e=="turb") and
                    int(x["alarms"])==int(e=="turb" and x["arm"]=="zero"),"Unmatched marginal risk")
        body.append([NAMES[e],r["failed"],r["affected"],fmt(r["rate"],4,100),
                     fmt(r["upper95"],3,100),fmt(r["upper15"],3,100)])
    return f"""### 零次失败能否证明风险小于 1%

独立复核中，按各策略自身报警或收益无效的并集计失败。不同策略的计数和界限在每个环境内恰好相同，下表每行代表 C、S、D、FIR 和零控制各自的 8,192 条记录。Turb 的一次无效来自共同分母，只有零控制在这里报警。没有把五个策略的记录合并。

{table(["环境","每策略失败数","涉及块数","实测 %","单项上界 %","15 项同时上界 %"],body)}

**原始 32 块中 Jets 达到样本内目标，仅凭这组数据无法证明重新拟合后的失败率低于 1%。** 每块 256 条路径共享拟合。假设 1% 的训练块会让全部起点失败，其余块全部成功，则 32 个独立块完全无失败的概率仍有 72.50%。在不约束块内相关性的情况下，若全为零失败，单项 95% 上界要低于 1% 至少需 299 个独立块。这个结论针对每个块均匀抽一个起点的边际风险。

上界由各块无失败路径比例的乘积计算，允许块间风险不同。另一个问题是整块胜出的检验功效。若块胜出概率均为 75%，32 块中至少 26 次胜出的概率只有 27.79%。胜出概率为 85% 时才达到 80.53%。未过门槛不足以说明两个策略等效。[推导、适用条件和功效](../docs/WAVE10_BLOCK_RISK.md) · [全部 15 项](wave10_archive/evidence/block_risk.csv)。

**假设 320 块全无失败，结论对独立性有多敏感？** 在读取新增 Jets 终点前，我们计算了这个假想情形。若块间独立，五策略并集的单侧 95% 上界为 {percentage(single["upper"])}。若其中两块可以任意相关，其余独立，等风险时为 {percentage(pair["common_upper"])}，允许风险不同则为 {percentage(pair["upper"])}。两块高度相关且风险异常高就可能改变结论。输入指纹能排查完全重复，不能证明独立性。恢复独立假设后，从全无失败出发，假设漏报集中在一块，51 个起点就会超过门槛。尽量分散时需要 57 个。这里没有推断实际存在相关或漏报。[推导与反例](../docs/WAVE10_RISK_SENSITIVITY.md) · [整数核验](wave10_archive/evidence/risk_design.json)。"""


def native_checks(a):
    d = a/"cg_veto"
    if not (d/"validation.json").is_file():
        return ""
    meta = read(d/"validation.json")
    require(meta["jobs"]==576 and meta["blocks"]==96 and meta["assigned_starts"]==24576
            and meta["resamples"]==20000 and meta["seed"]==20261217 and meta["shared_f32"]==2
            and meta["historically_disjoint"] is False and meta["native_replays"]==2304,
            "Wrong external audit")
    policies = lookup(rows(d/"policies.csv"),"task proposal rule horizon objective")
    details = lookup(rows(d/"checks.csv"),"task proposal rule horizon objective")
    links = rows(d/"links.csv")
    joint = lookup(rows(d/"matching.csv"),"task proposal")
    require(len(joint)==18 and len(policies)==216 and len(details)==72 and len(links)==2 and
            {int(q["seed"]) for q in links}=={4258148171,4268248023},"Missing external outcomes")
    gain,events = [],[]
    def interval(row,key,n=2,mult=1):
        return ci(row,key,n,mult)
    for env in ("cg_burgers","cg_ac","cg_ks"):
        for m,name in (("contrast","C"),("state","S"),("direct","D"),("fir","FIR"),
                       ("adaptive_linear","KF"),("field","全场")):
            label = [NAMES[env],name]
            changes,hits = [],[]
            for rule in ("project","native"):
                key = env,m,rule,"100",rule
                r,z = policies[key],details[key]
                before = policies[env,m,"raw","100",rule]
                count,clean,valid = (int(z[k]) for k in ("reversals","clean_reversals","checked"))
                require(z["starts"]==r["starts"]==before["starts"]=="8192" and
                        0<=clean<=count<=valid==8192-int(r["invalid"]) and int(z["violations"])==0
                        and int(z["majority"])<=32 and int(z["clean_majority"])<=int(z["majority"])
                        and 0<=int(z["disagree_at_end"])<=8192 and
                        (rule!="native" or z["nonzero_final"]=="0"),"Invalid external check")
                if not int(r["invalid"]):
                    require(math.isclose(float(r["gain"]),float(z["local"])+float(z["history"]),
                                         abs_tol=1.e-8,rel_tol=1.e-9),"Different history contribution")
                else:
                    require(r["gain"]==z["local"]==z["history"]=="","Incomplete cases hidden")
                changes.extend((fmt(before["gain"]),fmt(r["gain"]),interval(r,"gain_over_raw")))
                hits.extend((f"{count} / {clean}",interval(z,"reversal_rate",2,100),z["majority"]))
            gain.append([*label,*changes])
            events.append([*label,*hits])
            pair = joint[env,m]
            both,p,n,neither = (int(pair[k]) for k in ("both","project_only","native_only","neither"))
            require(pair["horizon"]=="100" and pair["starts"]=="8192" and min(both,p,n,neither)>=0 and
                    both+p+n+neither==8192 and
                    both+p==int(details[env,m,"project","100","project"]["reversals"]) and
                    both+n==int(details[env,m,"native","100","native"]["reversals"]) and
                    0<=int(pair["both_majority"])<=int(pair["separate_majorities"])<=32 and
                    0<=int(pair["linked_both"])<=int(pair["linked"])==(2 if env=="cg_ks" else 0) and
                    math.isclose(both/8192,float(pair["both_rate"]),abs_tol=1.e-10),"Inconsistent cross-tab")
            cuts = [int(pair[f"both_over_{b}bp"]) for b in (10,100,500,1000)]
            require(both>=cuts[0]>=cuts[1]>=cuts[2]>=cuts[3]>=0 and
                    0<=int(pair["both_all_scores"])<=both and 0<=int(pair["score_incomplete"])<=8192,
                    "Inconsistent paired severity")
    common = joint["cg_ks","fir"]
    changed = {key:sum(int(common["p_"+key+"_"+k]) for k in ("new","removed"))
               for key in ("rescore","path")}
    return f"""### 在三个外部系统中逐步核对同一状态的动作

[方案](../docs/WAVE10_CG_VETO_PROTOCOL.md)在前两轮外部研究之后确定，使用原 32 组拟合，每个任务再分配 8,192 个初态。初次核对在闭环前遇到 KS 初态重复。[逐项回查](../docs/WAVE10_CG_VETO_INPUT_AUDIT.md)找到两组单精度完全相等的场，分别对应其他块的训练集、测试集。双精度均有区别。保留全部起点，撤回 KS 初态与所有历史场不重合的说法。该项不增加原外部方向检验的次数。

项目代价按动作后的状态计，原生代价按动作前的状态计。只看当期原生代价会拒绝每个非零动作。原生规则因此再看下一期零动作对应的状态费用，执行后重新决策，最后一期选零。项目规则和原生规则的动作定价也不同。两者都依赖真实模拟器。“全场”进一步将真实场投影后送进相同的控制读出。KF 为原自适应线性估计的半幅动作。每个任务在每种执行规则下，均对第一个起点以独立原生实例重放实际命令。共核对 2,304 次。

下表按各自目标给出 H100 原策略与检查后的平均收益及配对差，单位为百分点。每次在全部对照中配对重抽 32 个完整拟合块，20,000 次。区间为描述性的逐项 95% 分位区间。存在无效分子或分母时保留缺失。

{table(["任务","提案","项目原","项目检查","配对差","原生原","原生检查","配对差"],gain)}

每项反转都要求局部比较全部通过、局部总节省为正，且全程代价高于从起点一直用零动作。每列按全部 8,192 个起点计算，同时列出没有控制与参考报警的反转数。多数块要求 256 个起点中至少 129 个反转。平均收益为正和个别轨迹反转可以同时出现。

{table(["任务","提案","项目总数 / 无报警","反转率 %","多数块","原生总数 / 无报警","反转率 %","多数块"],events)}

事后按相同起点做[交叉统计](wave10_archive/cg_veto/matching.csv)。ControlGym KS 上，FIR 在两种规则下都反转的有 {int(common['both']):,} 个，占 {interval(common,"both_rate",2,100)}%，在 {common["both_majority"]}/32 个拟合块中达到多数。另有 {common["project_only"]} 个只在项目规则下反转，{common["native_only"]} 个只在原生规则下反转。两处历史重复中有 {common["linked_both"]} 个共同反转。两条受控轨迹可以不同。该交集不构成跨规则的多数保证，也没有新增验证性检验。详见[外部结果](../docs/WAVE10_CG_VETO_RESULTS.md)。

**损失有多大。** FIR 在两种口径下同时超支 1% 和 5% 的反转各有 {int(common["both_over_100bp"]):,} 和 {int(common["both_over_500bp"]):,} 个。固定项目规则的受控轨迹改用原生评分，{changed["rescore"]} 个起点的超支判定改变。固定项目评分，改用原生规则实际生成的轨迹，改变 {changed["path"]} 个。把动作价格和状态计费时点交叉形成四种评分，仍有 {int(common["both_all_scores"]):,} 个共同反转在两条轨迹的所有计分下都超支。换算只针对总成本，没有为混合计价重新跑控制器。

![两种时点下的局部节省、实际收益及反转](wave10_figures/cg_veto.png)

[全部时点与目标组合](wave10_archive/cg_veto/policies.csv) · [逐块配对](wave10_archive/cg_veto/blocks.csv) · [局部节省、历史项与规则分歧](wave10_archive/cg_veto/checks.csv) · [首次失效](wave10_archive/cg_veto/failures.csv) · [独立读表程序](../paper/wave10/review/NATIVE.md)。H20 保留当时执行的动作，按前 20 期截断计费。其末期原生动作可以有费用，下一期场不再进入该前缀。"""
