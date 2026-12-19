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

效用实验使用半步积分和同一批观测历史的生成规则。W、E、G、L 的倍数在裁剪投影之前使用。G 和 L 分别为递归与八帧线性负载估计。C 与 F 分别为递归和八帧线性当前场读出，缩放在限幅后执行。后五项检验使用 W 的 0.9g⋆。要胜过一组参照，候选必须干净且正收益、所有相关轨迹均通过有效性与报警检查，并且平均收益差对每个参照都严格为正。

{table(["策略","Jets 收益 %","负或无效 %","尾部 %","Turb 收益 %","负或无效 %","尾部 %"],utility(data))}

尾部使用最差 10% 的分数权重均值。区间是对整块配对抽样的点态 95% 区间。各组使用各自实际积分得到的零动作代价。不能跨求解器直接相减而假设分母相同。[逐块记录](wave10_archive/return/by_block.csv) · [成对差值](wave10_archive/return/effects.csv) · [逐次标定](wave10_archive/return/poles.csv) · [全部事件](wave10_archive/return/tests.csv) · [数值复核](wave10_archive/return/validation.csv)。"""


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
                                  fmt(one["mean"]),fmt(later["mean"]),fmt(stage(*arm,"accepted")["mean"],1,100),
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
    return f"""### 每一步都否决昂贵动作，长期结果怎样

在[预定的独立求解器](../docs/WAVE10_VETO_PROTOCOL.md)中，每期从同一状态分别模拟候选动作和零动作。否决器能看到真实后继代价和当前隐藏外力，反馈历史接收实际执行的动作。它是特权诊断。全场提案将真实场代入名义目标，也不能代表已求得当前或长期最优动作。

每任务重新抽取 32 块各 64 个初态。控制时钟不变，投影到相同的初始频带。每个闭环完整运行三次，依次使用 64 方格的 21 阶截断、128 方格的 42 阶截断，以及 42 阶截断再减半时间步。高精度指场及代价使用双精度，提案仍是单精度。逐步核对了 {meta['verified_veto_decisions']:,} 个否决决策。以下先列 42 阶半步的 H500 结果。配对差是加入否决后减去原提案的收益。即时和后续两项合计为否决策略相对全程零动作的收益，均以同一初态的零动作代价归一化。

{table(["任务","提案","原收益 %","否决后 %","配对差 pp","即时 pp","后续 pp","接受 %","报警或无效数"],gains)}

严格反转须满足三条条件，每一期动作都不比同一状态的零动作贵，累计即时节省严格为正，全程却比从未控制更贵。下面前三列计数各以 2,048 个初态为分母。“三者都有”按初态求交集。“缺失”是至少一种离散化无法比较的初态数。只有三者均完整且共同反转超过半数的块才计入末列。比例区间以 32 个完整配对块为单位，属于描述性分析。

{table(["任务","提案","21 阶","42 阶","42 阶半步","三者都有","缺失","交集 %","多数块数"],certificates)}

![每期严格检查与长期反转](wave10_figures/veto.png)

对 C 和全场提案另外保留两种撤控时刻、首个昂贵阶段的能量收支。此处“首期”指第一次实际阶段代价超过全程未控轨迹的对应阶段代价。此前的场能量顺序有利或持平，此时两个零输入后继的顺序已经相反。计入稳健数需要阶段差额超过预定舍入门槛。外力、黏性和二者同时为负，指在严格反转的首个昂贵阶段，两条自由路径中未控路径的相应做功减去已受控路径的做功为负。它们会重叠，只描述沿途贡献。

{table(["任务","提案","设置","严格数","稳健数","外 / 黏 / 两者","0→50","50→250","250→500"],prefixes)}

最后三列为逐次延长控制前缀对 H500 收益的影响，单位为百分点。[首期顺序](../docs/WAVE10_STAGE_ORDER.md) · [区组](wave10_archive/veto/policy_blocks.csv) · [全部对照](wave10_archive/veto/paired.csv) · [撤控](wave10_archive/veto/withdrawal.csv) · [时刻分布](wave10_archive/veto/first_counts.csv) · [总做功](wave10_archive/veto/work.csv)。"""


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

分歧率在两条历史各自的到达状态上计算，分母为前 499 个决策。末两列仅在预见路径的同一状态比较两种备选动作，分别为多付的当期代价和少付的两期代价，相对零控制的 500 期成本计。它们与两个完整闭环的收益差分开报告。[原始区组](wave10_archive/margin/policy_blocks.csv) · [配对差](wave10_archive/margin/paired.csv) · [全部前缀](wave10_archive/margin/windows.csv) · [三组求交](wave10_archive/margin/window_joint.csv)。"""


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
    dates,work=[],[]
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

两式未归一化的最大绝对闭合误差依次为 {fmt(doc['distance_error'],6)} 和 {fmt(doc['cost_error'],6)}。[各设置及区间](wave10_archive/separation/paired.csv) · [首次时刻](wave10_archive/separation/timing.csv) · [复核与定义](../docs/WAVE10_SEPARATION_REPLAY.md)。"""
