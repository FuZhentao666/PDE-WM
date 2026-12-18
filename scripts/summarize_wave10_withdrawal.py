#!/usr/bin/env python3
"""For a frozen policy, compare each additional prefix with a matched zero-action tail.

All costs run to the same 500-step horizon. Public data are paired summaries.
This analysis never changes a deployed action or launches a simulation.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# On Windows, recipe("switch") imports PyTorch. Avoid loading two OpenMP
# runtimes when NumPy is also backed by MKL. Honour any explicit user choice.
if sys.platform == "win32" and __name__ == "__main__":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.recipes import recipe
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED, _replicates
from pde_wm.wave10.study import Book, digest, write_csv

DATA, SEEDS = (42, 202709), (101, 102, 103)
ENVS = {"ks":"KS", "jets":"Jets", "turb":"Turb"}
ARMS = {"Contrast":"contrast_extended_0.25_history", "State":"state_extended_0.25_history",
        "Offline":"contrast_offline_0.25_history"}
N, H = 64, 500
CUTS = (0, 10, 50, 100, 250, H)
BLOCKS = tuple(zip(CUTS, CUTS[1:]))
CHECKS = (20, 50, 100, 200, H)
MATCH = (50, 100)
STEMS = ["dev_ks", "dev_jets", "dev_turb"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def vector(x, label):
    v = np.asarray(x, dtype=float)
    require(v.shape == (N,), f"Wrong number of paired trajectories for {label}")
    require(np.isfinite(v).all(), f"{label} has an undefined value. The unconditional contrast is unavailable.")
    return v


def check_replay(cfg, metrics, source):
    """Check all public prefix checkpoints and the full-work decomposition per trajectory."""
    target = cfg["target"]
    rows = metrics["rows"]
    cuts = {str(v) for v in CUTS}
    require(tuple(cfg["cuts"]) == CUTS and set(rows) == cuts and set(metrics["immediate"]) == cuts,
            "Withdrawal keys must cover the registered intervals exactly")
    zero, full = source["rows"]["zero"], source["rows"][target]
    require(zero["pair_id"] == full["pair_id"], "Mismatched untreated reference")
    require(metrics["source_id"] == source["observer"][target]["state_id"], "Wrong checkpoint")
    require(all(metrics[k] == source[k] for k in ("input_id", "zero_id", "evaluation_seed")),
            "The replay used different exogenous inputs or a different zero path")
    require(metrics["validated_steps"] == N*sum(CUTS), "Incomplete prefix validation")
    actions = metrics["source_actions"]
    require(isinstance(actions,str) and len(actions) == 64 and all(q in "0123456789abcdef" for q in actions),
            "Missing source action digest")
    if "action_sha256" in full:
        require(actions == full["action_sha256"], "Source action digest changed")
    common = ("input_id", "pair_id", "evaluation_seed", "n", "offset", "horizon", "period", "pde_dt", "pde_substeps")
    require(full["horizon"] == H and full["n"] == N and full["offset"] == 0, "Invalid original panel")
    for c in CUTS:
        m = rows[str(c)]
        require(all(m[k] == full[k] == zero[k] for k in common), "Mismatched trajectory IDs or physics")
        require(m["input_id"] == metrics["input_id"] and m["evaluation_seed"] == metrics["evaluation_seed"],
                "Wrong input ID or evaluation seed")
        final_effort = vector(m["by_horizon"][str(H)]["action_cost"], "total effort")
        if c == 0:
            require(not final_effort.any(), "Withdrawal before the first action incurred effort")
        for h in CHECKS:
            e, z, ref = (p["by_horizon"][str(h)] for p in (m, zero, full))
            j, j0 = vector(e["raw_cost"], "cost"), vector(e["zero_cost"], "zero cost")
            require(e["n"] == N and (j0 > 0).all() and np.array_equal(j0,z["raw_cost"])
                    and np.array_equal(j0,ref["zero_cost"]), "Zero cost or denominator changed")
            require(np.allclose(100.*(j0-j)/j0, vector(e["gain"],"gain"), rtol=1.e-5, atol=1.e-5),
                    "Inconsistent gain against the stored denominator")
            if not c or h <= c:
                expected = ref if c else z
                require(all(np.array_equal(e[k],expected[k]) for k in ("raw_cost","action_cost","state_cost")),
                        f"Replay differs from its source at cut {c}, step {h}")
            state, effort = vector(e["state_cost"],"field"), vector(e["action_cost"],"effort")
            require(np.allclose(j,state+effort,rtol=1.e-5,atol=1.e-6), "Inconsistent accumulated cost")
            if h >= c:
                require(np.allclose(e["action_cost"], final_effort, rtol=1.e-5, atol=1.e-8),
                        "Recorded effort kept changing after withdrawal")
        for name in ("physical","nonfinite"):
            first = vector(m["first_"+name],name)
            require(np.all((first == -1) | ((first >= 1) & (first <= H))), "Bad event timing")
            if name == "physical":
                for h in CHECKS:
                    require(int(((first > 0) & (first <= h)).sum()) == m["by_horizon"][str(h)]["physical_failures"],
                            "Physical failure count mismatch")
    imm = np.stack([vector(metrics["immediate"][str(b)], "immediate") for b in CUTS])
    require(not imm[0].any(), "Nonzero immediate saving at zero actions")
    audit = full["audit"]
    delta = vector(audit["saving"], "full immediate")
    parts = sum(vector(audit[k],k) for k in ("magnitude","clipping","estimation","drift","response"))
    require(np.allclose(delta, parts, atol=1.e-11, rtol=1.e-11), "Five-term source identity failed")
    gap = float(np.max(np.abs(imm[1:].sum(axis=0) - H*delta)))
    require(gap < 1.e-9, "Segment sums disagree with the same-state reference")
    return imm[1:], gap


def register(results):
    work = list(recipe("work_audit", ENVS, DATA, SEEDS))
    switches = list(recipe("switch", ENVS, DATA, SEEDS))
    require(len(work) == 18 and len(switches) == 54, "Changed benchmark design")
    book = Book(results, STEMS, work+switches)
    for spec in work:
        for label, target in ARMS.items():
            book.add((spec["env"],label,"source"), spec, arm=target)
    tags = {v:k for k,v in ARMS.items()}
    segments, provenance = {}, []
    for spec in switches:
        env, ds, seed = spec["env"],spec["ds"],spec["seed"]
        label = tags[spec["target"]]
        job = book.raw[spec["experiment_id"]]
        parent = book.raw[spec["source"]]
        cfg = parent["configuration"]
        require(cfg["work_audit"] and all(cfg[k] == spec[k] for k in
                ("env", "ds", "seed", "schedule", "device", "n", "horizon", "protocol")),
                "Incompatible source configuration")
        m, src = job["metrics"], parent["metrics"]
        require(m["evaluation_seed"] == 740000+ds, "Evaluation seed differs from registered bank")
        objective,coverage,_,_ = spec["target"].split("_")
        obs = src["observer"][spec["target"]]
        require(obs["objective"] == objective and obs["coverage"] == coverage and obs["updates"] == 800,
                "Mislabeled observer")
        immediate, gap = check_replay(spec, m, src)
        segment_id = (env,label,ds,seed)
        require(segment_id not in segments, "Duplicate treatment and scenario")
        segments[segment_id] = immediate
        for c in CUTS:
            book.add((env,label,c),spec,arm=str(c))
        for k in ("input_id","zero_id","evaluation_seed"):
            book.checked((k,env,ds),m[k])
        book.checked(("pair_id",env,ds),m["rows"]["0"]["pair_id"])
        provenance.append(dict(env=env, arm=label, dataset=ds, training=seed, schedule=spec["schedule"],
                               experiment_id=job["experiment_id"], source=spec["source"],
                               switch_sha256=job["source_sha256"], source_sha256=parent["source_sha256"],
                               switch_payload=digest([spec,m]), source_payload=digest([cfg,src]),
                               pair_id=m["rows"]["0"]["pair_id"], zero_id=m["zero_id"], input_id=m["input_id"],
                               checkpoint=m["source_id"], actions=m["source_actions"], max_sum_error=gap,
                               source_action_digest_available="action_sha256" in src["rows"][spec["target"]],
                               validated_prefix_steps=m["validated_steps"]))
    require(len({r["pair_id"] for r in provenance}) == len(ENVS)*len(DATA), "Repeated input panels")
    for k in ("switch_sha256","source_sha256"):
        require(len({r[k] for r in provenance}) == 1, f"Mixed code versions for {k}")
    panels = {}
    for group in book.groups:
        book.align(group,[H,*MATCH],DATA,SEEDS)
        for h in [H,*MATCH]:
            p = book.inputs[f"{group}/h{h}"]
            require(np.isfinite(p.J).all() and (p.J0>0).all(), "Unconditional estimate undefined")
            panels[group+(h,)] = p
    return panels,segments,provenance


def decompose(j, immediate, zero):
    """Rows indexed by cut for J, or by (a,b] for immediate. Last three axes are D,S,N."""
    require(j.shape[0] == len(CUTS) and immediate.shape == j[1:].shape, "Wrong interval shape")
    require(np.isfinite(j).all() and np.isfinite(immediate).all(), "Nonfinite interval")
    require(np.array_equal(j[0],np.broadcast_to(zero,j[0].shape)) and (zero>0).all(),
            "Zero path does not match the no-control arm")
    lengths = np.diff(CUTS).reshape((-1,)+(1,)*(j.ndim-1))
    net = j[:-1]-j[1:]
    after = net-immediate
    prefix = j[:1]-j[1:]
    block = dict(net=net, local=immediate, continuation=after)
    result = dict(block)
    for name,x in block.items():
        result[name+"_per_action"] = x/lengths
        result[name+"_per_horizon_step"] = x/H
        result[name+"_pp"] = 100*x/zero
    result.update(prefix_cost=j[1:], prefix_gain_pct=100*prefix/zero, prefix=prefix,
                  marginal_win=(net>0).astype(float), reversal=((immediate>0)&(net<0)).astype(float),
                  marginal_loss=(net<0).astype(float))
    require(np.allclose(net.cumsum(0),prefix,atol=1.e-10,rtol=1.e-11), "Broken telescoping")
    require(np.allclose((immediate+after).sum(0),j[0]-j[-1],atol=1.e-10,rtol=1.e-11),
            "Continuation accounting failed")
    return result


def assemble(panels,segments,env,label):
    def get(c,h=H):
        return panels[env,label,c,h]
    src = get("source")
    for c in CUTS:
        p = get(c)
        require(p.pairs == src.pairs and np.array_equal(p.J0,src.J0), "Scenario mismatch across cuts")
    j = np.stack([get(c).J for c in CUTS])
    require(np.array_equal(j[-1],src.J), "500-step path changed")
    immediate = np.stack([[segments[env,label,d,s] for s in SEEDS] for d in DATA]).transpose(2,0,1,3)
    z = src.J0
    data = decompose(j,immediate,z)
    effort = np.stack([get(c).action for c in CUTS])
    require((np.diff(effort,axis=0)>=-1.e-8).all(), "Negative additional effort")
    data["added_effort"] = np.diff(effort,axis=0)
    data["field_saving"] = -np.diff(np.stack([get(c).field for c in CUTS]),axis=0)
    split = data["field_saving"]-data["added_effort"]
    data["abs_split_error"] = np.abs(data["net"]-split)
    data["split_sign_change"] = ((split<0) != (data["net"]<0)).astype(float)
    data["physical_rate"] = np.stack([get(c).physical for c in CUTS[1:]]).astype(float)
    data["numerical_rate"] = np.stack([get(c).numerical for c in CUTS[1:]]).astype(float)
    result = {f"{a}-{b}":{k:x[i] for k,x in data.items()} for i,(a,b) in enumerate(BLOCKS)}
    for h in MATCH:
        idx = CUTS.index(h)
        prefix = get(h,h)
        before = prefix.J0-prefix.J
        after = j[0]-j[idx]-before
        result[f"stop{h}"] = dict(prefix_gain_short_pct=prefix.gain, prefix_gain_pct=100.*(before+after)/z,
                                   before_stop=before, after_stop=after, before_pp=100.*before/z,
                                   after_pp=100.*after/z)
    result["all"] = dict(net=j[0]-j[-1], local=immediate.sum(0), continuation=data["continuation"].sum(0),
                         net_per_horizon_step=(j[0]-j[-1])/H, local_per_horizon_step=immediate.sum(0)/H,
                         continuation_per_horizon_step=data["continuation"].sum(0)/H, gain_pct=src.gain,
                         zero_cost=np.broadcast_to(z,src.J.shape), baseline_physical=get(0).physical.astype(float))
    return result


def infer(arms, B=DEFAULT_B, seed=DEFAULT_SEED):
    """Every column uses the same crossed dataset, training and within-bank draws."""
    require(B > 0, "Positive number of draws required")
    cols = {(arm,period,k):v for arm,p in arms.items() for period,stats in p.items()
            for k,v in stats.items()}
    matrix = np.stack(list(cols.values()),axis=-1).astype(float)
    require(np.isfinite(matrix).all(), "Unconditional inference requires a complete panel")
    draws = _replicates(matrix, (), B, seed)
    values = dict(zip(cols, np.vstack([matrix.mean((0,1,2)), draws]).T))
    # Subtract only matched draws. Each pair shares all three resampling levels.
    for ref in ("State","Offline"):
        for period,stats in arms["Contrast"].items():
            for k in stats:
                values["Contrast-"+ref,period,k] = values["Contrast",period,k] - values[ref,period,k]
    result = {}
    for (label,period,k),x in values.items():
        score = dict(estimate=float(x[0]), ci95=np.quantile(x[1:], [.025,.975]).tolist())
        if k == "net_pp":
            tail = .025/len(BLOCKS)
            score["bonferroni5"] = np.quantile(x[1:],[tail,1-tail]).tolist()
        result.setdefault(label,{}).setdefault(period,{})[k] = score
    return result


def by_seed(arms, env):
    """Rows retain pairing across the five blocks. They are not independent draws."""
    rows = []
    for label,p in arms.items():
        for i,d in enumerate(DATA):
            for j,s in enumerate(SEEDS):
                for a,b in BLOCKS:
                    stats = p[f"{a}-{b}"]
                    rows.append(dict(env=env, arm=label, dataset=d, training=s, start=a, stop=b,
                                     n=N, **{k:float(x[i,j].mean()) for k,x in stats.items()}))
    return rows


def build(results, B=DEFAULT_B, seed=DEFAULT_SEED):
    panels,segments,sources = register(results)
    schedules = {s["env"]:s["schedule"] for s in sources}
    require(schedules == {"ks":"stationary","jets":"multi_jump","turb":"multi_jump"},
            "Unexpected development condition")
    summary = dict(design=dict(B=B, seed=seed, H=H, n=N, cuts=list(CUTS), labels=ARMS,
                               datasets=list(DATA), training=list(SEEDS), schedules=schedules,
                               paired="same exogenous trajectory across all cuts, policies and training labels",
                               units=dict(net="J(a) minus J(b), costs accumulated through time 500",
                                          local="same-state saving on the full-policy path in [a,b)",
                                          continuation="net minus local, including effects within [a,b)",
                                          pp="100 times contribution / each trajectory's J(0)",
                                          per_action="divide by (b-a)", per_horizon_step="divide by 500"),
                               uncertainty="crossed resampling, pointwise percentile intervals",
                               family="bonferroni5 is restricted to net_pp across five blocks per env and label"),
                   sources=sources, tasks={})
    rows = []
    for env in ENVS:
        arms = {label:assemble(panels,segments,env,label) for label in ARMS}
        for label in ARMS:
            p,q = panels[env,label,0,H], panels[env,"Contrast",0,H]
            require(p.pairs == q.pairs and np.array_equal(p.J,q.J), "Arms have different evaluation paths")
            require(np.array_equal(p.physical,q.physical), "Arm-specific baseline flag")
        summary["tasks"][env] = infer(arms,B,seed)
        rows.extend(by_seed(arms,env))
    return summary,rows


def check_work(summary, work):
    """Compare independently archived inputs, endpoints and bootstrap limits."""
    original = {x["experiment_id"]:x for x in work["sources"]}
    require(set(original) == {x["source"] for x in summary["sources"]}, "Wrong work archive")
    require(summary["design"]["B"] == work["design"]["bootstrap_draws"] and
            summary["design"]["seed"] == work["design"]["bootstrap_seed"], "Different bootstrap")
    for x in summary["sources"]:
        old = original[x["source"]]
        require(all(old[k] == x[k] for k in ("env","schedule","source_sha256","input_id","pair_id","zero_id"))
                and old["checkpoint_ids"][ARMS[x["arm"]]] == x["checkpoint"]
                and old["configuration_metrics_sha256"] == x["source_payload"],
                "Archived source changed")
    for env,task in summary["tasks"].items():
        for label in ARMS:
            old = work["tasks"][env]["arms"][label]
            new = task[label]["all"]
            for left,right in (("net","net_per_horizon_step"), ("local","local_per_horizon_step"),
                               ("history","continuation_per_horizon_step"), ("gain500_pct","gain_pct")):
                for field in ("estimate","ci95"):
                    require(np.allclose(old[left][field],new[right][field],rtol=1.e-10,atol=1.e-10),
                            f"500-step {env} {label} disagrees with work audit for {field} of {left}")


def write_tables(out, summary, rows):
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    scores = []
    for env,task in summary["tasks"].items():
        for label,periods in task.items():
            for period,metrics in periods.items():
                for k,v in metrics.items():
                    lo,hi = v.get("bonferroni5",(None,None))
                    scores.append(dict(env=env,label=label,period=period,metric=k,estimate=v["estimate"],
                                       lo95=v["ci95"][0],hi95=v["ci95"][1],lo5=lo,hi5=hi))
    write_csv(out/"intervals.csv",scores)
    write_csv(out/"per_seed.csv",rows)
    write_csv(out/"provenance.csv",summary["sources"])


def value(score, digits=2):
    return f"{score['estimate']:+.{digits}f}"


def ci(score, digits=2):
    lo,hi = score["ci95"]
    return f"{value(score,digits)} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def blocks(task, arm):
    return [task[arm][f"{a}-{b}"] for a,b in BLOCKS]


def figure(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(3,3,figsize=(13.4,9.15),dpi=150)
    colors = {"Contrast":"#00477B","State":"#B64A1C","Offline":"#467353"}
    idx = np.arange(len(BLOCKS))
    ticks = [str(b) for _,b in BLOCKS]
    for col,(env,title) in enumerate(ENVS.items()):
        task = summary["tasks"][env]
        for row,ax in enumerate(axes[:,col]):
            ax.axhline(0,color="#626E7C",lw=.9)
            ax.grid(axis="y",color="#DEE5EC",lw=.65)
            ax.set_axisbelow(True)
            ax.spines[["right","top","left"]].set_visible(False)
            ax.spines["bottom"].set_color("#A4AEB9")
            ax.tick_params(labelsize=9,length=0,pad=4)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_xlim(-.5,4.5)
            ax.set_xticks(idx,ticks if row==0 else [f"{a}–{b}" for a,b in BLOCKS])
            ax.set_xlabel("Actions before withdrawal" if not row else "Additional action interval",fontsize=9)
            ax.margins(y=.16)
        axes[0,col].set_title(title,fontsize=13,weight="bold",pad=10)
        for row,k in enumerate(("prefix_gain_pct","net_pp","local_pp")):
            ax = axes[row,col]
            for i,arm in enumerate(ARMS):
                scores = [v[k] for v in blocks(task,arm)]
                y = np.array([v["estimate"] for v in scores])
                lo,hi = np.array([v["ci95"] for v in scores]).T
                x = idx+.21*(i-1)
                ax.vlines(x,lo,hi,color=colors[arm],lw=1.5)
                ax.scatter(x,y,marker=["o","s","^"][i],color=colors[arm],s=29,
                           edgecolors="white",linewidths=.5,zorder=3,label=arm)
    for row,label in enumerate(("Gain at H = 500 (%)","Net contribution (pp)","Same-state contribution (pp)")):
        axes[row,0].set_ylabel(label,fontsize=10,labelpad=7)
    fig.align_ylabels(axes[:,0])
    fig.subplots_adjust(left=.10,right=.985,bottom=.115,top=.857,wspace=.22,hspace=.50)
    fig.text(.06,.952,"How much does a longer controlled prefix save?",fontsize=17,weight="bold",color="#192D48")
    fig.text(.06,.914,"After withdrawal every action is zero. Higher values indicate lower cost.",
             fontsize=10,color="#394F66")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.99,.979),
               ncol=3,frameon=False,handletextpad=.2,columnspacing=1.2)
    fig.text(.06,.037,"Mean and pointwise 95% crossed bootstrap interval. Each trajectory uses its own zero-control "
             "cost at H = 500. Interval widths vary.",fontsize=9,color="#394F66")
    fig.savefig(out/"withdrawal.png",facecolor="white")
    plt.close(fig)


def report(summary, rows):
    design = summary["design"]
    tasks = summary["tasks"]
    src = summary["sources"]
    count = len(src)
    hashes = sum(s["source_action_digest_available"] for s in src)
    n = len(DATA)*len(SEEDS)*N
    text = [
        "# 停用反馈后，先前动作的影响持续了多久？", "",
        "KS 使用平稳条件，Jets 和 Turb 使用多次跳变外力。三个开发任务共享停用点 "
        "0、10、50、100、250 和 500。每条轨迹都积分到第 500 步。"
        "在同一条初态和外力路径上执行控制器前 $b$ 个动作，随后把每个动作置零。"
        "三个控制器使用相同的动作比例 0.25。Contrast 和 State 都在扩展数据上训练，"
        "Offline 用原始离线数据训练同一 Contrast 目标。", "",
        "![各任务停止时间、边际净贡献和同状态贡献](withdrawal.png)", "",
        "## Turb 的前缀与零动作尾段", "",
        "下表使用每条样本自身的无控制代价。第一列增益只评估到停用时刻，"
        "分母是该短时域的无控制代价。其余三列的分母都是 500 步无控制代价。"
        "前段与尾段的贡献相加，得到整条停用路径对无控制的增益。", "",
        "| 模型 | 停用步 | 截至停用时增益 % | 停用前贡献 pp | 停用后贡献 pp | 第 500 步增益 % |",
        "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        for h in MATCH:
            z = tasks["turb"][arm][f"stop{h}"]
            text.append(f"| {arm} | {h} | {ci(z['prefix_gain_short_pct'])} | {ci(z['before_pp'],3)} | "
                        f"{ci(z['after_pp'])} | {ci(z['prefix_gain_pct'])} |")
    text.extend(["",
        "前段比较前 $h$ 步执行策略和全零两条路径。尾段比较两条路径各自从第 $h$ 步状态出发、"
        "随后都施加零动作的成本。只有 50 和 100 这两个内部停用点同时有对应的短时域累计遥测。", "",
        "## 每多执行一段反馈，净代价如何变化？", "",
        r"记第 $b$ 个动作结束即停用的 500 步总成本为 $J^{(b)}$。第 $t$ 个零基动作的同状态节省为 "
        r"$\delta_t=\ell_t(x_t,0)-\ell_t(x_t,u_t)$。这里 $\ell$ 含推进后的场代价和本步动作代价，"
        "两次推进使用相同初始状态和同一实际外力。对每个区间 $[a,b)$ 计算", "",
        r"$$A_{ab}=J^{(a)}-J^{(b)},\qquad D_{ab}=\sum_{t=a}^{b-1}\delta_t,\qquad C_{ab}=A_{ab}-D_{ab}.$$", "",
        r"若 $V^0_{t+1}$ 是固定后续外力、余下动作全零的剩余代价，则在精确算术下", "",
        r"$$C_{ab}=\sum_{t=a}^{b-1}\left[V^0_{t+1}(F_t(x_t,0))-V^0_{t+1}(F_t(x_t,u_t))\right].$$", "",
        r"这是把相邻单步停用差 $J^{(t)}-J^{(t+1)}$ 展开后求和的恒等式。"
        "中间未保存的单步停用代价相互抵消。延续项包含本段内部及之后经状态传递的代价影响。"
        "它无法单独衡量停用后才出现的影响。两条比较路径在第 $b$ 步之后都没有反馈，"
        "因此这里也无法回答只跳过中间一段动作再恢复反馈会怎样。", "",
        "表内贡献统一为 500 步增益的百分点，正值表示节省。最后两列依次给出该段的净节省"
        "为正的数据与训练组合数，以及到该停用点的整条路径增益。", "",
        "| 任务 | 模型 | 增加的动作段 | 同状态 pp | 延续 pp | 净贡献 pp | 正向组合 | 累积增益 % |",
        "|---|---|---:|---:|---:|---:|---:|---:|"])
    for env,title in ENVS.items():
        for arm in ARMS:
            for (a,b),z in zip(BLOCKS,blocks(tasks[env],arm)):
                cells = [r for r in rows if (r["env"],r["arm"],r["start"]) == (env,arm,a)]
                pos = sum(r["net_pp"]>0 for r in cells)
                text.append(f"| {title} | {arm} | {a}–{b} | {ci(z['local_pp'],4)} | {ci(z['continuation_pp'],3)} | "
                            f"{ci(z['net_pp'],3)} | {pos}/{len(cells)} | {value(z['prefix_gain_pct'])} |")
    text.extend(["","## 配对比较", "",
        "比较同一时段内延长反馈的净贡献。正值表示 Contrast 在该段的边际节省相对更大。"
        "两种策略的初态与外力一致，先前动作和进入该段时的状态可以不同。"
        "这些比较无法把效果归因于任一单独网络参数。", "",
        "| 任务 | 区间 | Contrast − State，pp | Contrast − Offline，pp |",
        "|---|---:|---:|---:|"])
    for env,title in ENVS.items():
        for a,b in BLOCKS:
            ds = [ci(tasks[env]["Contrast-"+label][f"{a}-{b}"]["net_pp"],3) for label in ("State","Offline")]
            text.append(f"| {title} | {a}–{b} | {ds[0]} | {ds[1]} |")
    text.extend(["","## 全时域对账", "",
        "各段净节省相加后得到 $J^{(0)}-J^{(500)}$。下表把求和后的量除以 500，"
        "单位是各任务的每步原始代价。第一、二列相加等于第三列。"
        "最后一列先逐轨迹除以完整无控制代价，再求均值。不同任务的原始代价尺度不同。", "",
        "| 任务 | 模型 | 同状态 | 延续 | 净节省 | 总增益 % |",
        "|---|---|---:|---:|---:|---:|"])
    for env,title in ENVS.items():
        for arm in ARMS:
            x = tasks[env][arm]["all"]
            text.append(f"| {title} | {arm} | {ci(x['local_per_horizon_step'],6)} | "
                        f"{ci(x['continuation_per_horizon_step'],5)} | {ci(x['net_per_horizon_step'],5)} | "
                        f"{ci(x['gain_pct'])} |")
    max_error = max(s["max_sum_error"] for s in src)
    flags = {k:sum(round(x[k]["estimate"]*n) for task in tasks.values() for arm in ARMS
                   for x in blocks(task,arm)) for k in ("physical_rate","numerical_rate","split_sign_change")}
    text.extend(["", "## 复核与限制", "",
        f"- 读取 {count} 个停用任务及 {len({s['source'] for s in src})} 个配套的一步审计任务。"
        f"每个任务环境和控制器有 2 个数据种子 × 3 个训练标签 × {N} 个场景，共 {n} 行。"
        "同一数据种子的训练标签共用相同的 64 个初态与外力。每个环境只有 128 条不同评估场景。",
        f"- 回放时逐步比对动作、场代价和累计成本，检查停用后动作全零。"
        f"非空前缀共有 {sum(s['validated_prefix_steps'] for s in src):,} 个轨迹步，"
        "另对完整无控制路径逐步检查。公开记录提供回放动作哈希，"
        f"{hashes}/{count} 个源任务与目标臂组合另有可复核的原动作哈希。"
        "公开记录仅含汇总，无法单靠这些记录重建完整动作字节。",
        f"- 本地逐轨迹复核配对、所有可用前缀检查点、零动作尾段的累计动作代价、"
        f"一步审计五项恒等式及分段加和。区间即时总和与原始一步审计差的最大绝对值为 {max_error:.3g}。"
        f"原始累计成本采用 FP32。独立求和场与动作代价后，{flags['split_sign_change']} 个边际净贡献"
        "改变负值判定。延续项包含两种累加方式的数值差。",
        f"- 所有非空停用点合计 {count*N*len(BLOCKS):,} 条回放中，"
        f"物理阈值报警 {flags['physical_rate']} 次，数值报警 {flags['numerical_rate']} 次。"
        "同一前缀上的事件可被多次计入。没有按是否成功剔除样本。",
        f"- 方括号为逐项 95% 百分位区间。使用 {design['B']:,} 次交叉自助重采样，"
        f"随机种子 {design['seed']}。数据与训练标签分别有放回抽样。每次抽到某数据种子时，"
        "其 64 个场景独立重采样一次，所有训练标签、策略与停用点共享这批索引。"
        "配对差和区间加和使用相同抽样。区间端点不能直接相加。只有两个开发数据种子，"
        "区间不能保证对新数据、其他传感器布局或留出评估的覆盖率。",
        "- [区间明细](intervals.csv) 含原始量、每个增加的动作对应的均值、"
        "每个全程步对应的贡献，以及统一分母的百分点贡献。五段长度不同，"
        "每动作均值需用段长加权。`lo5` 和 `hi5` 是同一环境与同一控制器或配对比较下"
        "五段 `net_pp` 的 Bonferroni 百分位界限，未校正跨任务或跨模型的多重查看。",
        "- [逐种子结果](per_seed.csv) 和 [任务来源](provenance.csv) 保留组合与输入标识。"
        "[完整汇总](summary.json) 还含数值复核、停用前后拆分及配对差。"
        "在仓库根目录执行 `python scripts/summarize_wave10_withdrawal.py` 可重建本目录。", ""])
    return "\n".join(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path, default=ROOT/"results/wave10_archive/withdrawal")
    p.add_argument("--work", type=Path, default=ROOT/"results/wave10_archive/work/summary.json")
    args = p.parse_args()
    summary,rows = build(args.results)
    check_work(summary,json.loads(args.work.read_text(encoding="utf-8")))
    write_tables(args.out,summary,rows)
    figure(args.out,summary)
    (args.out/"README.md").write_text(report(summary,rows),encoding="utf-8")
    print("Verified 54 withdrawals against 18 work panels. Wrote",args.out)


if __name__ == "__main__":
    main()
