#!/usr/bin/env python3
"""Audit local action savings and full closed-loop performance on the registered dev panel.

No GPU, checkpoints, trajectory replay or new physical interventions are used.
Read checked, per-trajectory public summaries. The 500-step cumulative cost is
stored in FP32. Its difference from local savings also includes roundoff.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.records import read_records
from pde_wm.wave10.recipes import recipe
from pde_wm.wave10.statistics import DEFAULT_B, DEFAULT_SEED, _replicates

ENVS = {"ks": "KS", "jets": "Jets", "turb": "Turb"}
DATA, TRAIN = (42, 202709), (101, 102, 103)
N, H, S = 64, 500, .25
PERIODS = (20, 50, 100, 200, H)
LABELS = {"State": "state_extended_0.25_history", "Contrast": "contrast_extended_0.25_history",
          "Direct": "direct_extended_0.25_history", "Offline": "contrast_offline_0.25_history",
          "NoAct": "contrast_noact_0.25_history"}
PAIRS = [("Contrast", x) for x in ("State", "Direct", "Offline", "NoAct")] + [("Direct", "State")]
TERMS = dict(D="magnitude", L="clipping", E="estimation", T="drift", R="response",
             local="saving", weighted_error="weighted_error", clip_rate="saturation_before_scale",
             saturation="saturation_after_scale", residual="absolute_residual")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def vector(values, name):
    x = np.asarray(values, dtype=np.float64)
    check(x.shape == (N,), f"{name} does not contain exactly {N} trajectories")
    check(np.isfinite(x).all(), f"Undefined {name}. Cannot form a full-panel estimate.")
    return x


def numbers(m, zero):
    """One arm x one job. Keep the paired trajectory order, never sort by performance."""
    x = {name: vector(m["audit"][k], k) for name, k in TERMS.items()}
    x["proxy"] = x["D"] + x["L"] + x["E"]
    x["free_proxy"] = x["proxy"] + x["T"]
    check(np.max(np.abs(x["local"] - x["free_proxy"] - x["R"])) < 1.e-11,
          "D+L+E+T+R does not match local saving")
    check(0 <= x["residual"].min() and x["residual"].max() <= m["audit_max_error"] < 1.e-11,
          "Invalid stepwise identity residual")
    check(x["D"].min() >= 0 and x["weighted_error"].min() >= 0 and x["L"].min() >= -1.e-8,
          "Incorrect magnitude, estimation loss or clipping sign")
    check(0 <= x["clip_rate"].min() <= x["clip_rate"].max() <= 1 and not x["saturation"].any(),
          "Inconsistent saturation with post-clip scale .25")

    for h in PERIODS:
        item, ref = m["by_horizon"][str(h)], zero["by_horizon"][str(h)]
        check(item["n"] == ref["n"] == N, "Reported denominator disagrees with panel size")
        j, j0 = (vector(item[k], k) for k in ("raw_cost", "zero_cost"))
        check(np.all(j0 > 0) and np.array_equal(j0, ref["raw_cost"]) and np.array_equal(j0, ref["zero_cost"]),
              f"Invalid or unpaired zero costs at {h}")
        gain = 100.*(j0-j)/j0
        check(np.allclose(gain, vector(item["gain"], "gain"), atol=1.e-5, rtol=1.e-6),
              f"Inconsistent saved gains at {h}")
        x[f"gain{h}_pct"] = gain
    # All of the following quantities have the same 500-step denominator.
    x["net"] = (j0-j)/H
    x["history"] = x["net"] - x["local"]
    x["zero"] = j0/H
    x["cost"] = j/H
    x["effort"] = vector(item["action_cost"], "action_cost")/H
    x["field"] = vector(item["state_cost"], "state_cost")/H
    check(np.allclose(x["cost"], x["field"]+x["effort"], rtol=1.e-5, atol=1.e-6),
          "State and action costs disagree with accumulated cost")
    # Independent reduction of field and effort traces, separate from the FP32
    # recurrent cumulative-cost update. Keep the original J for inference.
    zero_field = vector(ref["state_cost"], "zero state cost")/H
    check(not vector(ref["action_cost"], "zero action cost").any(), "Zero action incurred effort")
    x["field_saving"] = zero_field-x["field"]
    x["net_split"] = x["field_saving"]-x["effort"]
    x["split_difference"] = np.abs(x["net_split"]-x["net"])
    x["split_sign_change"] = (x["net_split"]<0) != (x["net"]<0)
    x["local_pct"] = 100.*x["local"]/x["zero"]
    x["history_pct"] = 100.*x["history"]/x["zero"]
    x["positive_local"] = x["local"] > 0
    x["negative_net"] = x["net"] < 0
    x["reversal"] = x["positive_local"] & x["negative_net"]
    for k in ("physical", "latent", "nonfinite"):
        flag = vector(m["first_"+k], "first_"+k)
        check(np.all((flag == -1) | ((flag > 0) & (flag <= H))), "Invalid failure time")
        x[k+"_rate"] = flag > 0
    for k in ("physical", "latent"):
        check(int(x[k+"_rate"].sum()) == item[k+"_failures"], "Failure count mismatch")
    return {k: np.asarray(v, dtype=float) for k, v in x.items()}


def collect(results):
    """Verify the archive, registered arms, checkpoint metadata and paired exogenous inputs."""
    expected = {c["experiment_id"]: c for c in recipe("work_audit", ENVS, DATA, TRAIN)}
    cells, sources, shared = {}, [], {}
    for row in read_records(results, stems=["dev_jets", "dev_ks", "dev_turb"]):
        cfg = row["configuration"]
        if not cfg.get("work_audit"):
            continue
        eid = row["experiment_id"]
        check(row["status"] == "complete" and cfg == expected.pop(eid, None), f"Unexpected job {eid}")
        env, ds, seed = cfg["env"], cfg["ds"], cfg["seed"]
        metrics = row["metrics"]
        rows, obs = metrics["rows"], metrics["observer"]
        check(set(rows) == {"zero", *LABELS.values()} and set(obs) == set(LABELS.values()),
              "Missing or unexpected arm")
        zero = rows["zero"]
        key = (env, ds)
        identity = (metrics["input_id"], metrics["zero_id"], zero["pair_id"], metrics["evaluation_seed"],
                    zero["period"], zero["pde_dt"], zero["pde_substeps"], zero["by_horizon"],
                    tuple((obs[k]["stream_id"], obs[k]["anchor_id"]) for k in LABELS.values()))
        check(identity == shared.setdefault(key, identity), "Seed labels do not share scenarios or training sets")
        check(metrics["evaluation_seed"] == 740000+ds, "Unregistered evaluation seed")
        check(len({v["anchor_id"] for v in obs.values()}) == 1, "Different representations")
        check(len({v["stream_id"] for v in obs.values() if v["coverage"] != "offline"}) == 1,
              "Matched objectives use different training streams")
        for m in rows.values():
            check(m["n"] == N and m["offset"] == 0 and m["horizon"] == H
                  and m["input_id"] == metrics["input_id"] and m["pair_id"] == zero["pair_id"]
                  and m["evaluation_seed"] == metrics["evaluation_seed"], "Unpaired run within job")
        check(max(zero["first_physical"]) == max(zero["first_nonfinite"]) == -1, "Zero trajectory failed")
        for arm, k in LABELS.items():
            o = obs[k]
            check((o["env"], o["ds"], o["seed"], o["sensors"], o["updates"]) == (env, ds, seed, "default", 800)
                  and k == f"{o['objective']}_{o['coverage']}_{S}_history", f"Wrong observer for {arm}")
            cells[env, ds, seed, arm] = numbers(rows[k], zero)
        payload = json.dumps([cfg, metrics], sort_keys=True, allow_nan=False, separators=(",", ":"))
        sources.append(dict(experiment_id=eid, env=env, ds=ds, seed=seed, schedule=cfg["schedule"],
                            evaluation_seed=metrics["evaluation_seed"], pair_id=zero["pair_id"], period=zero["period"],
                            input_id=metrics["input_id"], zero_id=metrics["zero_id"],
                            source_sha256=row["source_sha256"], configuration_metrics_sha256=hashlib.sha256(
                                payload.encode()).hexdigest(), checkpoint_ids={k: v["state_id"] for k,v in obs.items()},
                            max_residual=max(rows[k]["audit_max_error"] for k in LABELS.values()),
                            max_split_difference=max(float(cells[env,ds,seed,a]["split_difference"].max())
                                                     for a in LABELS)))
    check(not expected, f"Missing registered jobs {sorted(expected)}")
    check(len({s["source_sha256"] for s in sources}) == 1, "Mixed source versions")
    check(len({s["pair_id"] for s in sources}) == len(ENVS)*len(DATA), "Repeated data identifiers")
    return cells, sorted(sources, key=lambda r: r["experiment_id"])


def moments(d, l, e, t):
    """Recover mean coefficients for gains evaluated on frozen clipped readings."""
    a = d/(S*(2.-S))
    bx = a + (l+e)/(2.*S)
    bv = bx + t/(2.*S)
    return a, bx, bv


def curves(d, l, e, t):
    a, bx, bv = moments(d, l, e, t)
    check(np.all(a > 0), "All-zero sampled direction. Optimal scale is unidentified.")
    out = {"A": a}
    for key, b in [("x", bx), ("v", bv)]:
        s = np.clip(b/a, 0., 1.)
        out.update({f"B_{key}": b, f"scale_{key}": s, f"frozen_opt_{key}": 2*s*b-s*s*a,
                    f"frozen_half_{key}": b-.25*a})
    return out


def estimate(values):
    return dict(estimate=float(values[0]), ci95=np.quantile(values[1:], [.025, .975]).tolist())


def infer(panel, B=DEFAULT_B, seed=DEFAULT_SEED):
    """Use shared crossed draws for every metric, arm and paired difference."""
    features = {(arm, k): v for arm, x in panel.items() for k,v in x.items()}
    for a, b in PAIRS:
        features[a+"-"+b, "win"] = panel[a]["net"] > panel[b]["net"]
    matrix = np.stack(list(features.values()), axis=-1).astype(float)
    check(np.isfinite(matrix).all(), "Never silently omit undefined or failed observations")
    draws = _replicates(matrix, (), B, seed)
    point = matrix.mean((0, 1, 2))
    all_values = dict(zip(features, np.vstack([point, draws]).T))
    result, by_arm = {}, {}
    for arm, x in panel.items():
        z = {k: all_values[arm, k] for k in x}
        z.update(curves(*(z[k] for k in "DLET")))
        result[arm] = {k: estimate(value) for k, value in z.items()}
        by_arm[arm] = z
    contrasts = {}
    for a, b in PAIRS:
        key = a+"-"+b
        diff = {k: by_arm[a][k]-by_arm[b][k] for k in by_arm[a]}
        diff["win"] = all_values[key, "win"]
        contrasts[key] = {k: estimate(value) for k, value in diff.items()}
    return result, contrasts


def assemble(cells, env):
    return {arm: {name: np.stack([[cells[env,d,t,arm][name] for t in TRAIN] for d in DATA])
                  for name in cells[env,DATA[0],TRAIN[0],arm]} for arm in LABELS}


def cases(panel):
    """Count trajectories by how many training labels show the reversal."""
    out = {}
    for arm, x in panel.items():
        counts = x["reversal"].sum(axis=1).astype(int)
        out[arm] = dict(positive_local=int(x["positive_local"].sum()),
                        negative_net=int(x["negative_net"].sum()), reversal=int(x["reversal"].sum()),
                        by_reversing_labels=np.bincount(counts.ravel(), minlength=len(TRAIN)+1).tolist(),
                        physical=int(x["physical_rate"].sum()), latent=int(x["latent_rate"].sum()),
                        nonfinite=int(x["nonfinite_rate"].sum()),
                        all_six_positive_local=bool((x["local"].mean(-1)>0).all()),
                        all_six_negative_net=bool((x["net"].mean(-1)<0).all()))
    return out


def build(results, B=DEFAULT_B, seed=DEFAULT_SEED):
    cells, sources = collect(results)
    summary = dict(design=dict(cohort="dev", arms=LABELS, dataset_seeds=DATA, training_seeds=TRAIN,
                               trajectories=N, horizon=H, executed_scale=S, bootstrap_draws=B,
                               bootstrap_seed=seed, ci="pointwise 95% crossed percentile",
                               nesting="trajectory within dataset, training labels crossed over datasets",
                               paired_direction="first minus second, higher local and net favor the first",
                               units="per-step costs, percentage points for gain, fractions for rates",
                               local="500-step average of paired same-state one-step action saving",
                               net="(J0-J)/500", history="net-local"),
                   sources=sources, tasks={})
    rows = []
    for env in ENVS:
        p = assemble(cells, env)
        arms, comparisons = infer(p, B, seed)
        summary["tasks"][env] = dict(arms=arms, comparisons=comparisons, cases=cases(p))
        for (env_id, ds, training, arm), data in sorted(cells.items()):
            if env_id == env:
                means = {name: float(np.mean(x)) for name,x in data.items()}
                means.update(curves(*(means[k] for k in "DLET")))
                rows.append(dict(env=env, ds=ds, training=training, arm=arm, n=N, **means))
    p = assemble(cells, "turb")["Contrast"]
    points = [dict(ds=d, training=t, trajectory=k,
                   **{name: p[name][i,j,k] for name in ("local","net","history","gain500_pct")})
              for i,d in enumerate(DATA) for j,t in enumerate(TRAIN) for k in range(N)]
    return summary, rows, points


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def write_tables(out, summary, rows, points):
    out.mkdir(exist_ok=True, parents=True)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    write_csv(out/"per_seed.csv", rows)
    write_csv(out/"turb_contrast.csv", points)
    intervals = []
    for env, task in summary["tasks"].items():
        for kind in ("arms", "comparisons"):
            for arm, scores in task[kind].items():
                for k,v in scores.items():
                    intervals.append(dict(env=env, unit=kind, comparison=arm, metric=k, mean=v["estimate"],
                                          lower95=v["ci95"][0], upper95=v["ci95"][1]))
    write_csv(out/"intervals.csv", intervals)


def figure(out, summary, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, NullLocator

    ink, muted = "#192e40", "#496276"
    loss, gain = "#b24123", "#006d6b"
    colors = {"Contrast": gain, "Direct": "#5560a7", "State": loss,
              "Offline": "#717f8c", "NoAct": "#8b632a"}
    task = summary["tasks"]["turb"]
    data = task["arms"]
    cases_t = task["cases"]["Contrast"]
    local = np.asarray([p["local"] for p in points], float)
    net = np.asarray([p["net"] for p in points], float)
    check(np.count_nonzero((local>0) & (net<0)) == cases_t["reversal"], "Plot data disagree")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": muted, "axes.titlecolor": ink, "axes.titleweight": "bold",
                         "axes.titlepad": 12, "axes.titlesize": 12, "axes.spines.left": False,
                         "axes.spines.right": False, "axes.spines.top": False, "axes.spines.bottom": False,
                         "xtick.color": muted, "ytick.color": muted, "axes.axisbelow": True,
                         "xtick.major.size": 0, "ytick.major.size": 0, "axes.labelpad": 6}):
        fig = plt.figure(figsize=(12.6, 8.6), facecolor="white")
        grid = fig.add_gridspec(2, 2, height_ratios=[1.21, .91], left=.094, right=.966,
                                top=.818, bottom=.15, wspace=.30, hspace=.59)
        fig.text(.033, .945, "Turb   /   Positive one-step savings can coexist with higher total cost",
                 fontsize=16.3, weight="bold", ha="left")
        fig.text(.033, .902,
                 f"Contrast saved on average at its visited states in {cases_t['positive_local']} of {len(net)} runs. "
                 f"Full 500-step cost exceeded zero control in {cases_t['negative_net']} runs.",
                 fontsize=11, color=muted)
        ax = fig.add_subplot(grid[0,0])
        ax.set_title("A    Contrast across matched runs", loc="left")
        ax.grid(color="#deE5eb", lw=.65)
        ax.axhline(0, color=ink, lw=1)
        for mask, color in [(net<0,loss), (net>=0,gain)]:
            ax.scatter(local[mask], net[mask], s=17, color=color, alpha=.64, lw=.25,
                       edgecolor="white", zorder=3)
        ax.set_xlim(0., local.max()*1.08)
        ax.set_ylim(min(net.min()*1.1, -1.), max(1.,net.max()*1.1))
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.set_xlabel("Mean same-state saving per step")
        ax.set_ylabel("Net saving per step")
        ax = fig.add_subplot(grid[0,1])
        ax.set_title("B    Mean closed-loop gain vs zero control", loc="left")
        ax.grid(axis="y", color="#dee5eb", lw=.75)
        ax.axhline(0., color=ink, lw=1.)
        for arm, marker in (("State", "s"), ("Direct","^"), ("Contrast","o")):
            measures = [data[arm][f"gain{h}_pct"] for h in PERIODS]
            vals = [v["estimate"] for v in measures]
            if arm == "Contrast":
                ax.fill_between(PERIODS, *np.asarray([v["ci95"] for v in measures]).T,
                                color=colors[arm], alpha=.15, linewidth=0)
            ax.plot(PERIODS, vals, marker=marker, color=colors[arm], lw=2 if arm=="Contrast" else 1.6,
                    markersize=6, markeredgecolor="white", markeredgewidth=.6, label=arm)
        ax.set_xscale("log")
        ax.set_xticks(PERIODS, labels=list(map(str, PERIODS)))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Evaluation horizon (steps, log scale)")
        ax.set_ylabel("Mean gain (%)")
        ax.legend(frameon=False, fontsize=9.5, loc="lower left", borderaxespad=0.)
        for j, (key, title) in enumerate((("local","C    Same-state saving per step"),
                                           ("net","D    Net saving per step over 500 steps"))):
            ax = fig.add_subplot(grid[1, j])
            ax.set_title(title, loc="left")
            ax.grid(axis="x", color="#dee5eb", lw=.75)
            ax.axvline(0, color=ink, lw=.95)
            ax.set_yticks(range(len(LABELS)), labels=list(LABELS))
            ax.set_ylim(len(LABELS)-.45, -.55)
            for i, arm in enumerate(LABELS):
                score = data[arm][key]
                lo, hi = score["ci95"]
                val = score["estimate"]
                ax.hlines(i, lo, hi, color=colors[arm], lw=2)
                ax.vlines([lo, hi], i-.105, i+.105, color=colors[arm], lw=1.15)
                ax.scatter(val, i, color=colors[arm], edgecolor="white", lw=.8, s=50, zorder=4)
                ax.text(.992, i, f"{val:+.4f}" if j==0 else f"{val:+.3f}",
                        transform=ax.get_yaxis_transform(), ha="right", va="center",
                        color=colors[arm], fontsize=10, weight="bold" if arm=="Contrast" else "normal")
            if not j:
                ax.set_xlim(-.034, .036)
                ax.set_xticks([-.03,-.02,-.01,0.,.01,.02])
            else:
                ax.set_xlim(-3.05, .72)
                ax.set_xticks([-3., -2., -1., 0.])
        fig.text(.033, .067,
                 "Each dot in A represents one training label and one trajectory. Three labels share the same 128 scenarios.",
                 color=muted, fontsize=9.4)
        fig.text(.033, .039,
                 f"Development data  ·  Multiple forcing jumps  ·  Scale 0.25  ·  "
                 f"Contrast band in B and all whiskers show 95% intervals ({summary['design']['bootstrap_draws']:,} crossed draws).",
                 color=muted, fontsize=9.4)
        fig.savefig(out/"turb.png", dpi=175, facecolor="white")
        plt.close(fig)


def ci(score, digits=3, scale=1., signed=True):
    def fmt(v):
        return format(scale*v, ("+" if signed else "")+f".{digits}f")
    lo, hi = score["ci95"]
    return f"{fmt(score['estimate'])} [{fmt(lo)}, {fmt(hi)}]"


def report(summary, rows):
    tasks = summary["tasks"]
    turb = tasks["turb"]
    focus = turb["arms"]["Contrast"]
    rep = turb["cases"]["Contrast"]
    nt = len(DATA)*N
    n = nt*len(TRAIN)
    b, seed = (summary["design"][k] for k in ("bootstrap_draws","bootstrap_seed"))
    residual = max(r["max_residual"] for r in summary["sources"])
    split_diff = max(r["max_split_difference"] for r in summary["sources"])
    split_sign_change = round(sum(row["split_sign_change"]*N for row in rows))
    events = [sum(x[k] for t in tasks.values() for x in t["cases"].values())
              for k in ("physical", "latent", "nonfinite")]
    lines = [
        "# 一步能省下的代价，能否保留到第 500 步",
        "",
        "**Wave 10 · 开发集 · 固定增益 0.25 · 三种内部系统**",
        "",
        f"在 Turb 的多次外力跳变下，Contrast 的 {rep['positive_local']}/{n} 个模型与轨迹组合都有正的平均同状态一步节省，"
        f"其中 **{rep['reversal']} 个组合的全程代价反而高于零控制**。"
        f"反转比例为 {ci(focus['reversal'], 1, 100., False)}%。"
        f"按真实场景去重，{nt} 条轨迹中有 {rep['by_reversing_labels'][-1]} 条在三个训练种子上都反转。"
        "这里对每条轨迹的 500 次一步比较先取均值，不能推出每个时刻都节省。",
        "",
        "![Turb 中逐轨迹的平均一步节省与净节省，三个观察器的前缀增益，以及五个训练条件的配对区间。](turb.png)",
        "",
        "## 两种零动作参照",
        "",
        r"在受控轨迹的当前状态 $x_k$ 上，控制器先选定动作 $a_k$。"
        r"求解器随后用相同外力计算受控下一帧 $w_k=F_k(x_k,a_k)$ 与零动作下一帧 $v_k=F_k(x_k,0)$。"
        r"另从同一初场运行全程零控制，记下一帧为 $x^0_{k+1}$。"
        r"令 $q$ 为物理场代价，$r$ 为动作代价，$K=500$，尖括号表示时间平均。", "",
        "$$", r"\begin{aligned}",
        r"\text{同状态一步节省}\quad \Delta&=\langle q(v_k)-q(w_k)-r(a_k)\rangle,\\",
        r"\text{闭环净节省}\quad G&=(J_0-J)/K,\\",
        r"\text{历史状态差项}\quad C&=G-\Delta=\langle q(x^0_{k+1})-q(v_k)\rangle.",
        r"\end{aligned}", "$$", "",
        "三项单位均为每步代价。正值表示节省。差项比较不同历史所达状态继续执行零动作一步后的场代价，"
        "也等于[延续项之和除以时域](../../../docs/WAVE10_ACTUATOR_THEORY.md)。"
        "最后一个等号由消去共同受控代价得到。实际归档用 FP32 的累计值和 FP64 的局部差计算，差项含舍入误差。"
        "这个恒等式没有识别某一早期动作的独立因果效应。",
        "",
        f"Turb 的 Contrast 一步节省为 **{ci(focus['local'], 5)}**，差项为 **{ci(focus['history'])}**，"
        f"两者相加的净节省为 **{ci(focus['net'])}**。"
        f"平均每步动作代价仅 {focus['effort']['estimate']:.7f}，对应零控制和受控场代价分别为 "
        f"{focus['zero']['estimate']:.4f} 与 {focus['field']['estimate']:.4f}。"
        "负净收益主要来自两条轨迹的场代价差异。该结果本身不能解释场差异由何种流动结构造成。",
        "",
        "## 三个任务的完整配对结果", "",
        "State 用 POD 重建损失训练。Contrast 在相同输出头上训练执行器加权投影损失与 0.1 倍重建损失。"
        "Direct 直接预测执行器坐标。前三者共享延长训练流。Offline 使用原始短轨迹训练 Contrast。"
        "NoAct 使用延长训练流训练 Contrast，并在训练与评测中都移除历史动作输入。"
        "KS 使用固定外力设置，Jets、Turb 使用多次外力跳变。各任务的绝对代价量纲和控制周期不同。",
        "",
        "| 任务 | 方法 | 一步节省 Δ | 历史状态差项 C | 净节省 G | 相对零控制增益 (%) | Δ>0 且 G<0 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for env, task in tasks.items():
        for arm, scores in task["arms"].items():
            lines.append(f"| {ENVS[env]} | {arm} | {scores['local']['estimate']:+.5f} | "
                         f"{scores['history']['estimate']:+.4f} | {scores['net']['estimate']:+.4f} | "
                         f"{ci(scores['gain500_pct'], 2)} | {task['cases'][arm]['reversal']}/{n} |")
    lines += [
        "",
        r"相对增益对每个组合先计算 $100(J_0-J)/J_0$ 再取平均，分母因轨迹而异。"
        "只在相同任务和同一行内把 Δ 与 C 相加。区间端点也不能相加。表中方括号为逐项 95% 区间。",
        "",
        "### 哪个时间尺度出现反转", "",
        "下表为 Turb 在指定前缀上的累计相对增益，单位为百分比。一步节省仅保存了完整 500 步的轨迹均值。"
        "前缀比较不定位每条轨迹的首次反转时刻。",
        "",
        "| 已执行步数 | State | Contrast | Direct | Offline | NoAct |", "|---:|---:|---:|---:|---:|---:|",
    ]
    for h in PERIODS:
        values = [ci(turb["arms"][a][f"gain{h}_pct"], 2) for a in LABELS]
        lines.append(f"| {h} | " + " | ".join(values) + " |")
    lines += [
        "",
        "Turb 上 Contrast 的平均累计增益在第 50 步仍为正，到第 100 步已经为负。"
        "State 与 Direct 也出现这一路径。下表将 Contrast 的六组均值分开列出，每组 64 条轨迹。",
        "",
        "| 数据种子 | 训练种子 | Δ | C | G | 增益 (%) | 反转数 |", "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["env"] == "turb" and row["arm"] == "Contrast":
            lines.append(f"| {row['ds']} | {row['training']} | {row['local']:+.5f} | "
                         f"{row['history']:+.3f} | {row['net']:+.3f} | {row['gain500_pct']:+.2f} | "
                         f"{round(row['reversal']*N)} |")
    lines += [
        "", "## 同一批外部输入上的方法差异", "",
        "下表均按前者减后者计算。较高的节省和增益有利于前者，较低的加权投影误差有利于前者。"
        "各方法共享初场、外力、噪声和掩码，选取动作后各自访问不同的状态。"
        "这些局部差别包含访问分布变化。它们不能衡量两种方法在同一个固定状态上更换输出头的纯效应。",
        "",
        r"加权误差为限幅前读出相对真场投影的 $\|\hat p-p(x)\|_H^2$ 均值，用执行器矩阵 $H$ 加权。"
        "它不等同于执行后的代价损失。",
        "",
        "| 任务 | 配对 | 加权误差变化 | 一步节省差 | 净节省差 | 增益差 (百分点) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for env, task in tasks.items():
        for label in ("Contrast-State", "Contrast-Direct", "Direct-State"):
            z = task["comparisons"][label]
            lines.append(f"| {ENVS[env]} | {label.replace('-', ' − ')} | {ci(z['weighted_error'], 5)} | "
                         f"{ci(z['local'], 6)} | {ci(z['net'], 4)} | {ci(z['gain500_pct'], 2)} |")
    lines += [
        "",
        "相对 State，Contrast 在 Jets 的 500 步增益更高，在 Turb 的损失较小，KS 的增益差区间覆盖零。"
        "Contrast 与 Direct 的增益差区间在三个任务上都覆盖零。现有开发样本不足以确定它们的长期优劣，也没有验证等效性。"
        "若只报告相对 State 的改善，容易漏掉 Turb 三种方法都输给零控制的事实。",
        "",
        f"在 Turb 上，Contrast 相对 NoAct 提高 {ci(turb['comparisons']['Contrast-NoAct']['gain500_pct'], 2)} 个百分点，"
        f"相对 Offline 提高 {ci(turb['comparisons']['Contrast-Offline']['gain500_pct'], 2)} 个百分点。"
        "前一比较反映保留历史动作输入的净差异，无法单独识别教师信息的作用。"
        "后一比较同时改变训练轨迹覆盖、外力、控制行为及物理样本量。",
        "",
        "## 一步节省是如何产生的", "",
        r"沿用[执行器理论第 4 节](../../../docs/WAVE10_ACTUATOR_THEORY.md)的记号，"
        r"$\Delta=D+L+E+T+R$。$D$ 是动作幅度项，$L$ 是限幅交叉项，$E$ 是沿执行方向的有符号估计残差，"
        r"$T$ 是自由演化造成的方向变化，$R$ 是真实受控增量与执行器线性增量的差。"
        r"$D+L+E$ 是当前场上的即时代理节省。"
        "其中 E 使用观察到的真场标签，不能据此恢复给定可见历史的条件均值。L 也没有测量移除限幅会怎样。",
        "",
        "| 任务 | 方法 | D | L | E | T | R | 限幅前越界 (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for env, task in tasks.items():
        for arm,z in task["arms"].items():
            lines.append(f"| {ENVS[env]} | {arm} | " + " | ".join(f"{z[k]['estimate']:+.6f}" for k in "DLETR")
                         + f" | {100*z['clip_rate']['estimate']:.3f} |")
    lines += [
        "",
        f"Turb 的 Contrast 即时代理节省为 {ci(focus['proxy'], 5)}，真实响应项为 {ci(focus['R'], 6)}。"
        "从即时代理到同状态真实一步仍为正，符号反转出现在全程对照。"
        "KS 的限幅前越界比例明显更高。所有策略都先限幅至 ±1.2 再乘 0.25，实际动作绝对值最高 0.3，"
        "只看执行后是否达到 1.2 会掩盖这项差别。",
        "",
        "### Turb 的五项配对分解", "",
        "| 分项 | Contrast | Contrast − State | Contrast − Direct |",
        "|---|---:|---:|---:|",
    ]
    for k in "DLETR":
        vs_state, vs_direct = [turb["comparisons"]["Contrast-"+ref][k] for ref in ("State","Direct")]
        lines.append(f"| {k} | {ci(focus[k], 6)} | {ci(vs_state, 6)} | {ci(vs_direct, 6)} |")
    lines += [
        "",
        "相对 State，Contrast 的方向残差 E 较少抵消节省，但幅度项 D 也更小。相对 Direct，"
        "五项差异的逐项区间均覆盖零。这些项是对已执行动作的记账，不能把其中一项单独解释为训练目标造成的效应。",
        "",
        "## 固定已访问历史时的代理增益", "",
        r"令 $s_0=0.25$，对同一批记录先取各项均值，计算 "
        r"$A=\bar D/[s_0(2-s_0)]$、$B_x=A+(\bar L+\bar E)/(2s_0)$、$B_v=B_x+\bar T/(2s_0)$。"
        r"当 $A>0$ 时，固定限幅读出的平均代理节省为 $2sB-s^2A$，在 $[0,1]$ 内以 "
        r"$s^\star=\operatorname{clip}(B/A,0,1)$ 取最大值。"
        "每份自助样本都重新计算比值及限幅。下表用两种不同的线性增量起点，分别为当前场和自由演化后的一帧。",
        "",
        "| 任务 | 方法 | 当前场最优增益 | 自由演化后最优增益 |",
        "|---|---|---:|---:|",
    ]
    for env, task in tasks.items():
        for arm,z in task["arms"].items():
            lines.append(f"| {ENVS[env]} | {arm} | {ci(z['scale_x'], signed=False)} | "
                         f"{ci(z['scale_v'], signed=False)} |")
    lines += [
        "",
        "固定历史的两个代理都会建议增加 Turb Contrast 的动作幅度。改变增益后，真实响应和后续访问状态都会变化。"
        "这里只用已保存的统计量重建代理曲线，不能推断调大增益会改善长程收益。区间卡在 0 或 1 反映搜索边界。",
        "",
        "## 复核口径与限制", "",
        f"- 从[原始分片清单](../../wave10_manifest.json)读取 {len(summary['sources'])} 个完整面板，"
        f"共 {len(rows)*N:,} 个受控组合，{len(rows)*N*H:,} 个受控时间步。每个任务只有 {nt} 个外部场景。"
        "按作业核验协议、训练流、模型元数据、轨迹次序约定、输入哈希和零控制配对标识。",
        f"- 物理阈值、潜状态阈值和非有限记录分别出现 {events[0]}、{events[1]}、{events[2]} 次。"
        f"五项恒等式在任意单步上的最大绝对残差为 {residual:.3g}。使用全部轨迹，未按收益筛选。"
        "开发集未见数值失败不能证明总体风险为零。",
        f"- 用单独汇总的场代价和动作代价重算净节省，与逐步累计总代价相比，最大绝对差为每步 {split_diff:.3g}，"
        f"共 {split_sign_change} 个组合改变了净节省是否为负的判断。这一检查只比较两种求和顺序。",
        f"- 使用[仓库交叉自助法](../../../pde_wm/wave10/statistics.py)，随机种子 {seed}，重复 {b:,} 次。"
        "分别有放回抽取数据种子和训练标签，训练标签跨数据集共享。每次抽到数据集后在其内部有放回抽取轨迹，"
        "同一次轨迹抽样用于所有训练标签、所有臂及差值。每条轨迹内的 500 步不独立重采样。",
        "- 区间为逐项 95% 百分位数区间，未校正多重比较。仅两个数据种子、三个训练种子，"
        "区间不足以证明总体可重复性。分析属于开发集机制复核，未使用独立确认集。",
        "",
        "[完整结果与作业哈希](summary.json) · [逐项区间](intervals.csv) · [逐种子均值](per_seed.csv) · "
        "[图 A 数据](turb_contrast.csv) · [计算脚本](../../../scripts/summarize_wave10_work.py)",
        "",
        "从仓库根目录执行以下命令即可复核。", "",
        "~~~powershell", "python scripts/summarize_wave10_work.py",
        "python -m unittest tests.test_wave10_work_summary -v", "~~~", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    parser.add_argument("--out", type=Path, default=ROOT/"results/wave10_archive/work")
    args = parser.parse_args()
    summary, rows, points = build(args.results)
    write_tables(args.out, summary, rows, points)
    figure(args.out, summary, points)
    (args.out/"README.md").write_text(report(summary, rows), encoding="utf-8")
    print(f"Wrote {len(rows)} seed-level measurements from {len(summary['sources'])} jobs to {args.out}")


if __name__ == "__main__":
    main()
