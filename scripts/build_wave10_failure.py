#!/usr/bin/env python3
"""Build the CPU E4 reproduction, replay evidence and trajectory plots from public archives."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.records import Group, read_records


TASKS = [("ks", "stationary"), ("jets", "multi_jump"), ("jets", "drift"),
         ("turb", "multi_jump"), ("turb", "drift")]
TASK_NAMES = ("KS", "Jets · jumps", "Jets · drift", "Turb · jumps", "Turb · drift")
LABEL = {"ph": "pH", "gru": "GRU", "linear": "Linear"}
COLORS = {"ph":"#ad3f23", "gru":"#04766e", "linear":"#344977", "zero":"#778292"}
HORIZONS = (20, 50, 100, 200, 500)


def fmt(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.2f}"


def ci(x):
    if x["estimate"] is None:
        return "—"
    return fmt(x["estimate"]) + (" [" + ", ".join(map(fmt,x["ci95"])) + "]" if x["ci95"] else "")


def records(root):
    evidence = json.load(gzip.open(root/"wave10_archive/failure/aligned.json.gz"))
    runs = {r["experiment_id"]:r for r in read_records(root, ["e4"])}
    if len(evidence["checks"]) != 105 or len(evidence["replay"]) != 90:
        raise ValueError("Incomplete trace extraction")
    for eid in (*evidence["original"], *evidence["interventions"]):
        row = evidence["original"].get(eid) or evidence["interventions"][eid]
        if row["config"] != runs[eid]["configuration"] or row["pair_id"] != runs[eid]["metrics"]["pair_id"]:
            raise ValueError("Trace identity changed")
    return evidence, runs


def build(root, B):
    ev, runs = records(root)
    controls, detail, examples = {}, {}, {}
    for eid, row in ev["original"].items():
        c = row["config"]
        key = c["env"], c["schedule"], c["method"]
        controls.setdefault(key, Group()).add(42, c["seed"], runs[eid]["metrics"], eid)
        detail.setdefault(key, []).append((row, runs[eid]["metrics"]))
        if eid in ev["examples"]:
            examples[key] = ev["examples"][eid]
    result = {}
    for (env,s), task in zip(TASKS,TASK_NAMES):
        info = {}
        for meth in LABEL:
            key = env,s,meth
            g = controls[key]
            assert len(g.rows[42]) == (1 if meth=="linear" else 3)
            pp = [item["per_trajectory"] for item,_ in detail[key]]
            events = [z for v in pp for z in v["first"] if z]
            def average(name):
                return np.mean([x for v in pp for x in v["prefix_mean"][name]])
            t = [z["step"] for z in events]
            all_t = [n for _,m in detail[key] for n in m["first_nonfinite"]]
            seed_table = {}
            for item, m in detail[key]:
                pts = item["per_trajectory"]
                spectral = np.asarray(pts["late_k0_k1"],float).mean(0)
                r = m["by_horizon"]["500"]
                seed_table[str(item["config"]["seed"])] = dict(
                    mean_gain=r["mean_gain"], n_invalid=r["n_nonfinite"], n_bad_zero=r["n_zero_invalid"],
                    k0_k1=[float(v) if np.isfinite(v) else None for v in spectral],
                    sat=float(np.mean(pts["prefix_mean"]["saturation"])))
            alarms = {}
            for name in ("first_physical","first_latent"):
                times = [(i,j) for _,m in detail[key] for i,j in zip(m[name],m["first_nonfinite"])]
                alarms[name] = dict(n=sum(i>0 for i,j in times), before=sum(0<i<j for i,j in times),
                                    simultaneous=sum(0<i==j for i,j in times))
            info[meth] = dict(seeds=seed_table, alarms=alarms, modules=dict(Counter(z["module"] for z in events)),
                              finite_at_event=sum(z["finite_action"] for z in events),
                              first_steps=all_t,
                              q10_50_90=np.quantile(t,[.1,.5,.9]).tolist() if t else None,
                              count=len(all_t), saturation=average("saturation"),
                              longest_half_saturation=np.mean([n for v in pp for n in v["saturation_streak"]]),
                              increments=[average("dH_prop"),average("dH_assim")],
                              scores={str(h):g.horizon(h,32).summarize(B) for h in HORIZONS})
        info["interventions"] = {}
        for eid, r in ev["interventions"].items():
            c = r["config"]
            if (c["env"], c["schedule"]) != (env,s):
                continue
            name = (c["method"] if c["method"] != "ph" else
                    f"step / {c['refine']}" if "refine" in c else
                    f"act × {c['scale']}" if "scale" in c else
                    f"plan {c['length']}" if "length" in c else c["mode"])
            m = runs[eid]["metrics"]
            info["interventions"][name] = {k:m["by_horizon"]["500"][k] for k in
                                         ("mean_gain", "mean_cost", "n_nonfinite", "physical_failures",
                                          "n_zero_invalid", "negative_or_nonfinite")}
            if eid in ev["examples"]:
                examples[(env,s,name)] = ev["examples"][eid]
        info["ph_vs_gru"] = controls[env,s,"ph"].horizon(500).compare(controls[env,s,"gru"].horizon(500), B)
        info["ph_vs_linear"] = controls[env,s,"ph"].horizon(500).compare(controls[env,s,"linear"].horizon(500), B)
        info["replay"] = {}
        for k in [(1,1.),(2,1.),(4,1.),(1,.25),(1,.5),(1,.75)]:
            rows = [a for a in ev["replay"] if (a["refine"],a["scale"])==k and
                    (runs[a["source"]]["configuration"]["env"],runs[a["source"]]["configuration"]["schedule"]) == (env,s)]
            if len(rows) != 3:
                raise ValueError("Incomplete replay cohort")
            for a in rows:
                if runs[a["id"]]["metrics"]["original_action_sha256"] != runs[a["source"]]["metrics"]["action_sha256"]:
                    raise ValueError("Replay action mismatch")
            info["replay"][str(k)] = dict(nonfinite=sum(i>0 for r in rows for i in r["nonfinite"]),
                                         physical=sum(i>0 for r in rows for i in r["physical"]),
                                         median_prefix=float(np.median([i for r in rows for i in r["valid"]])))
        result[task] = info
    bounds = [runs[eid]["metrics"]["openloop"] for eid, r in ev["original"].items() if r["config"]["method"]=="ph"]
    quality = {k:sum(r[k] for r in ev["checks"]) for k in ("finite_match","nan_pair","inf_to_null")}
    quality.update(identity_replays=sum(a["matched"] for a in ev["replay"]),
                   bound_steps=sum(b["observed_steps"] for b in bounds),
                   bound_ratio=max(b["max_ratio"] for b in bounds),
                   violations=sum(b["bound_violations"] for b in bounds),
                   nonfinite_prediction_steps=sum(b["nonfinite_prediction_steps"] for b in bounds),
                   parseval=max(r["max_spectral_identity_error"] for r in ev["original"].values()),
                   increments=max(r["max_energy_change_error"] for r in ev["original"].values()))
    return dict(validation=quality, groups=result), examples


def plot(result, examples, output):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.labelcolor":"#23344b", "xtick.color":"#465267", "ytick.color":"#465267",
                         "axes.edgecolor":"#a0a9b6","axes.titlecolor":"#172b46","figure.facecolor":"#ffffff"})
    output.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(2, 5, figsize=(14.4,5.9), gridspec_kw={"hspace":.34,"wspace":.35})
    for i, task in enumerate(TASK_NAMES):
        group = result["groups"][task]
        top, bottom = axes[:, i]
        top.set_title(task, fontweight="bold", loc="left")
        top.axhline(0, color="#8894a4", lw=.8, ls=":")
        for key in LABEL:
            m = group[key]
            mean = np.array([m["scores"][str(h)]["mean_gain_pct"]["estimate"] for h in HORIZONS],float)
            top.plot(HORIZONS, mean, "o-", ms=4, lw=1.5, c=COLORS[key], label=LABEL[key])
            events = np.array(m["first_steps"])
            survival = ((events[:,None] < 0) | (events[:,None] > np.arange(501)[None,:])).mean(0)
            bottom.step(np.arange(501),survival,where="post",c=COLORS[key],lw=1.6)
        for a in (top, bottom):
            a.grid(axis="y",lw=.5,color="#dae0e8")
        top.set_xscale("log")
        top.set_xticks(HORIZONS, map(str,HORIZONS))
        top.minorticks_off()
        top.tick_params(axis="x", labelsize=8)
        bottom.set_xlim(0,500)
        bottom.set_ylim(-.035,1.04)
        bottom.set_xticks([0,100,250,400,500])
        bottom.set_xlabel("Physical control step")
        if i == 0:
            top.set_ylabel("Unconditional mean gain (%)")
            bottom.set_ylabel("Fraction without numerical event")
    fig.subplots_adjust(left=.06,top=.815,bottom=.14,right=.985)
    fig.suptitle("A finite trajectory can still be expensive", x=.055, ha="left",y=.969,fontsize=17,
                 fontweight="bold", color="#172b46")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.975,.98),ncol=3,frameon=False)
    fig.text(.055,.028,"CPU E4 rerun  /  32 shared starts per training label  /  Missing means include invalid zero-control references. "
             "Survival counts first numerical events in the tested path only.",color="#465267")
    fig.savefig(output/"e4_survival.png",dpi=175)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(11.6,8.3),sharex="col")
    fig.subplots_adjust(left=.094,right=.96,bottom=.115,top=.83,hspace=.23,wspace=.25)
    for col, (e,s,name,ref) in enumerate([("ks","stationary","KS","act × 0.25"),
                                         ("jets","multi_jump","Jets · jumps","projection")]):
        trial = examples[(e,s,"ph")]
        alt = examples[(e,s,ref)]
        n = 500 if e=="ks" else 150
        for data, label, color in ((trial,"pH",COLORS["ph"]),(alt,ref,COLORS["gru"])):
            def series(key):
                return np.array(data[key][:n], float)
            axes[0,col].plot(np.arange(1,n+1), series("field"), c=color,label=label,lw=1.1)
            axes[1,col].plot(np.arange(1,n+1), series("action_norm"),c=color,lw=1.)
            series_name = "rel_l2" if e=="ks" else "courant"
            axes[2,col].plot(np.arange(1,n+1), series(series_name), c=color,lw=1.)
        axes[0,col].plot(np.arange(1,n+1),np.asarray(trial["zero"],float)[:n],c=COLORS["zero"],ls="--",lw=1.,label="Zero")
        axes[0,col].set_yscale("log")
        axes[0,col].set_title(name,loc="left",fontweight="bold",pad=9)
        axes[0,col].legend(frameon=False,ncol=3,loc="upper right",bbox_to_anchor=(1.,1.19),fontsize=8)
        axes[0,col].set_ylabel("Energy" if e=="ks" else "Enstrophy")
        axes[1,col].set_ylabel("Action norm")
        axes[2,col].set_ylabel("Posterior relative L2" if e=="ks" else "Courant proxy")
        axes[2,col].set_xlabel("Control step")
        for a in axes[:,col]:
            a.grid(axis="y",lw=.5,color="#dae0e8")
            a.set_xlim(0,n)
            if trial["first_event"] > 0:
                a.axvline(trial["first_event"],color="#ad3f23",lw=.9,ls=":")
        if e=="jets":
            axes[2,col].set_yscale("log")
            axes[0,col].text(.76,.60,f"First event at step {trial['first_event']}",ha="right",
                             transform=axes[0,col].transAxes,color=COLORS["ph"])
    fig.suptitle("Two failure mechanisms on the same controller",x=.075,y=.96,ha="left",fontsize=16,
                 fontweight="bold",color="#172b46")
    fig.text(.075,.896,"Training seed 42, trajectory 0. Time windows are 500 steps for KS and the first 150 steps for Jets.",
             color="#465267",fontsize=10)
    fig.text(.075,.035,"Green shows a smaller executed action on KS and privileged state projection on Jets. "
             "The Courant proxy is descriptive, with no assumed instability threshold.",color="#465267")
    fig.savefig(output/"e4_examples.png",dpi=175)
    plt.close(fig)


def report(result):
    q = result["validation"]
    groups = result["groups"]
    B = groups["KS"]["ph"]["scores"]["500"]["design"]["B"]
    lines = [f"""# Wave 10 长时闭环失效诊断

## 哪些现象复现了

我们从原生成参数重新生成 CPU 数据，在相同新权重上对照旧评测器和逐步记录器。历史加速器权重缺失，因此只比较失效方向和量级。[历史数据修订](../results/wave9_corrected_analysis_report.md)独立保存。两批数据不合并，也不把 CPU 数字当作历史原值。

| 问题 | 观察 | 改变一项条件后的结果 | 能推出什么 |
|---|---|---|---|
| KS 长期负收益 | pH 没有数值事件，成本持续偏高 | 固定种子 42，执行幅度降到四分之一恢复正收益，积分步长降到四分之一仍为负 | 反馈幅度很重要。单纯积分误差不足以解释 |
| Jets 最早的非有限值 | 两种日程各 96/96 失效 | 细化后逐条回放有限动作前缀无非有限值，在线重规划仍大量失败 | 对已执行轨迹存在显著数值敏感性。闭环会改变后续输入 |
| Turb 多次跳变 | 三个 pH 种子都亏损 | 真状态投影初始规划在种子 42 恢复正收益，单独缩放仍亏损 | 状态信息与策略有交互，部署条件下未解决 |
| Turb 漂移 | 无控制解自身有一条无效路径 | 固定周期的细步长重跑使零参考可用，pH 仍亏损 | 原始无条件百分比收益无法识别，细步长另列 |

### 一致性和口径

- 测试数据种子 42，扰动种子 9600，32 个共同初值。pH 与 GRU 各有 42、43、44 三次训练，Linear 只有一次。历史初始化可能改变 POD，不能从这些差异单独识别动力学贡献。后续共享锚点实验独立报告。
- 五种任务条件、35 个闭环运行在 H20、100、500 的 3,360 个单元里，{q['finite_match']:,} 对有限收益逐值相等，{q['nan_pair']} 对为 NaN，另有 {q['inf_to_null']} 个无穷值按无效写入。90 个回放中 {q['identity_replays']} 个原步长原幅度场代价序列逐位相同，含 NaN 位置。核验没有排除失败。
- 在决策 k，观测、先验、后验和误差均对齐 x(k)。动作 a(k) 之后记 x(k+1) 的 KS 均方能量或 NS 的半均方涡量，再加 0.01 倍动作均方。每步累计。全频谱按 Parseval 归一化，原闭环有限前缀的最大归一化残差 {q['parseval']:.3g}。后验能量的传播和同化分解最大归一化残差 {q['increments']:.3g}。
- 先检查观测、潜变量传播、同化、规划预测、梯度和动作，再检查 PDE 输出及累计代价，记录首个触发模块。物理报警条件为 PDE 输出或累计成本非有限，或场代价超过 100 × max(1, 初始场代价)。潜变量报警为后验非有限或任一分量绝对值超过 100。这两项是经验报警阈值。它们、数值有限性、连续系统稳定性及控制收益须分别解释。
- 逐轨迹收益为 100 × (J₀ − J)/J₀。只要一条被控成本或零参考无效，就用破折号表示未定义的无条件收益。区间对训练标签和共享初值交叉配对重采样 {B:,} 次，只有一个数据集，无法衡量跨数据变异。所有干预均为诊断性分析。

![收益和首次非有限事件生存曲线](../results/wave10_figures/e4_survival.png)

## 累计收益与风险

单位为百分比。物理及潜变量列给出 H500 的报警计数。J 和 J₀ 分别统计，零参考计数以 32 个独立初值为分母。

| 条件 | 模型 | H20 | H50 | H100 | H200 | H500 和 95% 区间 | J | J₀ | 物理 | 潜变量 | 零参考无效 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"""]
    for task, g in groups.items():
        for method, name in LABEL.items():
            rec = g[method]
            a = rec["scores"]["500"]
            scores = [fmt(rec["scores"][str(h)]["mean_gain_pct"]["estimate"]) for h in HORIZONS[:-1]]
            lines.append(f"| {task} | {name} | {' | '.join(scores)} | {ci(a['mean_gain_pct'])} | "
                         f"{fmt(a['mean_cost']['estimate'])} | {fmt(a['mean_zero_cost']['estimate'])} | "
                         f"{rec['alarms']['first_physical']['n']}/{a['n']} | "
                         f"{rec['alarms']['first_latent']['n']}/{a['n']} | {a['invalid_zero_denominators']}/32 |")
    lines += ["""
## 事件和时间顺序

步号从 1 开始。分位数只描述发生首次数值事件的记录。所有未触发记录在 H500 右删失。物理和潜变量提前报警数指严格早于同一条记录首次非有限的次数。首发模块存在同一步并发时按实现的检查顺序归类，不能把首个数值错误等同于上游策略缺陷。

| 条件 | 模型 | 首次事件数 | 模块计数 | P10 / P50 / P90 | 此时动作有限 | 提前物理报警 | 提前潜变量报警 |
|---|---|---:|---|---|---:|---:|---:|"""]
    for task, g in groups.items():
        for method, name in LABEL.items():
            a = g[method]
            numbers = a["q10_50_90"]
            display = " / ".join(f"{x:g}" for x in numbers) if numbers else "—"
            modules = ", ".join(f"{k} {v}" for k,v in a["modules"].items()) or "—"
            lines.append(f"| {task} | {name} | {sum(a['modules'].values())}/{a['count']} | {modules} | "
                         f"{display} | {a['finite_at_event']} | {a['alarms']['first_physical']['before']} | "
                         f"{a['alarms']['first_latent']['before']} |")
    lines += ["""
Jets 合计 192 个事件中，164 个首先出现在 PDE 输出，22 个在代价，6 个在规划预测。186 个首发时动作仍然有限。没有在同化、梯度或动作生成首先出现的样本。有限的动作仍可能把物理状态带进数值困难区域。Courant 代理仅描述步长和局部速度，不能作求解器稳定性证书。

## 固定动作前缀与重规划

下表每格为同一批 96 条 pH 已执行记录的「数值事件数 / 物理报警数」。回放遇到原始首个非有限动作即截断，不补零。积分细化将内部步长除以 r，内部步数乘以 r，每次决策的物理时长及 forcing 保持一致。只有原始有限动作前缀的暴露时间可比。

| 条件 | 有限前缀中位步数 | 原样 | r=2 | r=4 | ×0.25 | ×0.5 | ×0.75 |
|---|---:|---:|---:|---:|---:|---:|---:|"""]
    for task, g in groups.items():
        replay = list(g["replay"].values())
        items = " | ".join(f"{a['nonfinite']} / {a['physical']}" for a in replay)
        lines.append(f"| {task} | {replay[0]['median_prefix']:g} | {items} |")
    lines += ["""
对照下表在线闭环，每个条件均有 32 条轨迹，除固定基线外使用 pH 训练种子 42。格内为 H500 收益百分比及括号内无效收益数。零参考失效也会使收益无效。动作倍率只修改执行值，之后使用实行动作更新滤波器，热启动仍移位原计划。真状态投影具有特权。DMDc 重新拟合，未与历史 pH 共用相同的随机 POD。

| 改变条件 | """+" | ".join(groups)+" |\n|---|"+"---:|"*len(groups)]
    for key in ("original", *groups["KS"]["interventions"]):
        labels = []
        for g in groups.values():
            a = g["ph"]["seeds"]["42"] if key=="original" else g["interventions"][key]
            labels.append(f"{fmt(a['mean_gain'])} ({a.get('n_invalid',a.get('n_nonfinite'))})")
        lines.append(f"| {key} | "+" | ".join(labels)+" |")
    lines += ["""
固定前缀数值失效在 Jets 的细步长下消失。继续重规划到 500 步，在 r=4 下仍有 29/32 和 27/32 无效。四分之一执行幅度也各有 30/32 无效。每一步使用真状态投影时两组都有效。这些干预同时改变下一时刻的状态分布，不能把改善分摊成互相独立的百分比。真动力学三步规划和 Free 对照在共享锚点开发批次完成，未移植到历史权重。

![同一预定行的闭环干预](../results/wave10_figures/e4_examples.png)

## 潜空间与物理频谱

前缀均值先在每条轨迹首次事件前计算，再等权求均值。初始化时传播增量按零计。饱和是单个动作通道绝对值达到 1.2 的份额，连续步数统计至少半数通道饱和的最长区间。不同模型的潜空间坐标可能不同。
""", "| 条件 | pH 饱和比例 | 最长连续步数均值 | 平均 ΔH 传播 | 平均 ΔH 同化 |",
        "|---|---:|---:|---:|---:|"]
    for task, g in groups.items():
        a = g["ph"]
        lines.append(f"| {task} | {a['saturation']:.3f} | {a['longest_half_saturation']:.1f} | "
                     f"{a['increments'][0]:+.4f} | {a['increments'][1]:+.4f} |")
    lines += [f"""
将真场投影得到的初值和原动作前缀送入无同化的 pH 传播，在 {q['bound_steps']:,} 个有限输入步上，预测非有限 {q['nonfinite_prediction_steps']} 次，能量超界 {q['violations']} 次，观测到的能量与理论上界最大比值为 {q['bound_ratio']:.5f}。检验容差 1e−4。该上界随累计输入增长，且不包含同化。传播和同化的符号均值相反不能推出任意时刻的稳定性。

KS 末 100 个决策前状态逐时刻计算频谱占比，再对时刻和轨迹取平均。k=1 包含正负频率。不同训练标签之间的差异表明单一模式解释不充分。频谱和饱和率是关联诊断，尚无对模态进行因果操纵的证据。

| KS | 种子 | H500 收益 | 饱和比例 | k=0 | k=1 |
|---|---:|---:|---:|---:|---:|"""]
    for method,name in LABEL.items():
        for seed, a in groups["KS"][method]["seeds"].items():
            lines.append(f"| {name} | {seed} | {fmt(a['mean_gain'])} | {a['sat']:.3f} | "
                         f"{a['k0_k1'][0]:.3f} | {a['k0_k1'][1]:.3f} |")
    lines += ["""
## 在出现非有限值之前，哪一步发生了异常增长

以每个控制周期内外力与执行器所能提供的最大涡量均方根增量为上界，另留 1% 余量。Jets 的 192 条 pH 记录都在首次非有限前突破上界，其中 166 条早于物理报警。相同判据也标出 101 条 GRU 和 31 条 Linear 记录。Turb 原始闭环中仅 pH 有 1 条。这里的上界以无外力时不产生拟能为前提，不能直接认作连续解在有限网格上的误差界。

把这 325 个区间分别固定在原始起点，保持外力、实际动作和控制周期不变，重新计算全场。原步长逐位一致。减半后，325 个区间的增长全部低于该步实际输入允许量。包含干预和回放在内的 1,338 个区间中，只有 1 个在半步长下仍高于实际允许量，四分之一步长下为 0 个。按区间计算，原始闭环时间离散项贡献中位数为净拟能变化的 116.72%，黏性项中位数为 −18.50%。计算细节、反例及证据见[条件单步重算](WAVE10_TIME_DISCRETIZATION.md)。这项干预只针对进入同一步的流场，提前改变积分方法会同时改变后续观测与动作。

![同一流场下的积分干预](../results/wave10_figures/step_intervention.png)

## 审计入口

- [逐事件与样本前缀](../results/wave10_archive/failure/aligned.json.gz)包含首次事件、各项物理与潜空间诊断、固定样本时间序列、输入干预、回放和旧评测器比对。
- [完整汇总](../results/wave10_archive/failure/summary.json)包含分位数、所有报警步号、H500 对 GRU 与 Linear 的配对差和尾部风险。[E4 逐轨迹代价](../results/wave10_archive/records/e4.jsonl.gz)可独立重算均值及风险。
- 原始张量由 scripts/extract_wave10_traces.py 在计算节点提取。公开结果用 python scripts/build_wave10_failure.py 重建。共同状态规划预算见[决策诊断](../results/wave10_archive/decision/README.md)，离散能量条件见[理论说明](WAVE10_THEORY.md)。
"""]
    return "\n".join(lines).strip()+"\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT/"results")
    ap.add_argument("--docs", type=Path, default=ROOT/"docs")
    args = ap.parse_args()
    result, examples = build(args.results, 20000)
    plot(result, examples, args.results/"wave10_figures")
    path = args.results/"wave10_archive/failure/summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    args.docs.mkdir(exist_ok=True, parents=True)
    (args.docs/"WAVE10_FAILURE_DIAGNOSIS.md").write_text(report(result), encoding="utf-8")
    print(result["validation"])


if __name__ == "__main__":
    main()
