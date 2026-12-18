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


def vector(x, label, missing=None):
    v = np.asarray(x, dtype=float)
    require(v.shape == (N,), f"Wrong number of paired trajectories for {label}")
    if missing is None:
        require(np.isfinite(v).all(), f"{label} has an unexpected undefined value")
    else:
        require(np.array_equal(~np.isfinite(v),missing), f"{label} disagrees with the numerical failure flags")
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
        timing = vector(m["first_nonfinite"],"numerical event time")
        if c == 0:
            require(not final_effort.any(), "Withdrawal before the first action incurred effort")
        for h in CHECKS:
            e, z, ref = (p["by_horizon"][str(h)] for p in (m, zero, full))
            missing = (timing>0)&(timing<=h)
            require(int(missing.sum()) == e["n_nonfinite"], "Wrong numerical failure count")
            require(not missing.any() or 0 < c < h, "Missing replayed prefix or endpoint")
            j, j0 = vector(e["raw_cost"], "cost",missing), vector(e["zero_cost"], "zero cost")
            require(e["n"] == N and (j0 > 0).all() and np.array_equal(j0,z["raw_cost"])
                    and np.array_equal(j0,ref["zero_cost"]), "Zero cost or denominator changed")
            require(np.allclose(100.*(j0-j)/j0, vector(e["gain"],"gain",missing), rtol=1.e-5, atol=1.e-5,
                                equal_nan=True),
                    "Inconsistent gain against the stored denominator")
            if not c or h <= c:
                expected = ref if c else z
                require(all(np.array_equal(e[k],expected[k]) for k in ("raw_cost","action_cost","state_cost")),
                        f"Replay differs from its source at cut {c}, step {h}")
            state, effort = vector(e["state_cost"],"field",missing), vector(e["action_cost"],"effort")
            require(np.allclose(j,state+effort,rtol=1.e-5,atol=1.e-6,equal_nan=True),
                    "Inconsistent accumulated cost")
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
    segments, provenance, events = {}, [], []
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
            row = m["rows"][str(c)]
            for i,(phys,num) in enumerate(zip(row["first_physical"],row["first_nonfinite"])):
                if phys>0 or num>0:
                    events.append(dict(env=env,arm=label,dataset=ds,training=seed,cut=c,index=i,
                                       schedule=spec["schedule"],experiment_id=spec["experiment_id"],
                                       first_physical=phys,first_nonfinite=num,first_module=row["first_module"][i],
                                       pde_dt=row["pde_dt"],pde_substeps=row["pde_substeps"],
                                       costs={str(h):row["by_horizon"][str(h)]["raw_cost"][i] for h in CHECKS},
                                       endpoints={str(t):m["rows"][str(t)]["by_horizon"][str(H)]["raw_cost"][i]
                                                  for t in CUTS}))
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
            require(np.array_equal(~np.isfinite(p.J),p.numerical) and (p.J0>0).all(), "Unexpected missing cost")
            panels[group+(h,)] = p
    return panels,segments,provenance,events


def decompose(j, immediate, zero, failures=None):
    """Rows indexed by cut for J, or by (a,b] for immediate. Last three axes are D,S,N."""
    require(j.shape[0] == len(CUTS) and immediate.shape == j[1:].shape, "Wrong interval shape")
    missing = np.zeros_like(j,dtype=bool) if failures is None else failures
    require(np.array_equal(~np.isfinite(j),missing) and np.isfinite(immediate).all()
            and not missing[[0,-1]].any(), "Nonfinite interval")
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
    def indicator(x):
        return np.where(np.isfinite(net), x.astype(float), np.nan)
    result.update(prefix_cost=j[1:], prefix_gain_pct=100*prefix/zero, prefix=prefix,
                  marginal_win=indicator(net>0), reversal=indicator((immediate>0)&(net<0)),
                  marginal_loss=indicator(net<0), unidentified=(~np.isfinite(net)).astype(float))
    complete = ~missing.any(0)
    require(np.allclose(net.cumsum(0)[:,complete],prefix[:,complete],atol=1.e-10,rtol=1.e-11),
            "Broken telescoping")
    require(np.allclose((immediate+after).sum(0)[complete],(j[0]-j[-1])[complete],atol=1.e-10,rtol=1.e-11),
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
    failures = np.stack([get(c).numerical for c in CUTS])
    data = decompose(j,immediate,z,failures)
    effort = np.stack([get(c).action for c in CUTS])
    require((np.diff(effort,axis=0)>=-1.e-8).all(), "Negative additional effort")
    data["added_effort"] = np.diff(effort,axis=0)
    data["field_saving"] = -np.diff(np.stack([get(c).field for c in CUTS]),axis=0)
    split = data["field_saving"]-data["added_effort"]
    data["abs_split_error"] = np.abs(data["net"]-split)
    data["split_sign_change"] = np.where(np.isfinite(split), ((split<0) != (data["net"]<0)).astype(float), np.nan)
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
    # Post-hoc bridge over the unavailable 100-stop. It uses only the two
    # observed endpoints and the intact same-state trajectory, on ALL cases.
    left,right = CUTS.index(50),CUTS.index(250)
    combined = j[left]-j[right]
    direct = immediate[left:right].sum(0)
    rest = combined-direct
    result["bridge50-250"] = dict(net=combined, local=direct, continuation=rest,
                                  net_pp=100*combined/z, local_pp=100*direct/z, continuation_pp=100*rest/z)
    coarse = np.stack((data["net"][0],data["net"][1],combined,data["net"][-1]))
    require(np.allclose(coarse.sum(0),j[0]-j[-1],atol=1.e-10,rtol=1.e-11),
            "Merged intervals must telescope on all trajectories")
    continuation = (j[0]-j[-1])-immediate.sum(0)
    result["all"] = dict(net=j[0]-j[-1], local=immediate.sum(0), continuation=continuation,
                         net_per_horizon_step=(j[0]-j[-1])/H, local_per_horizon_step=immediate.sum(0)/H,
                         continuation_per_horizon_step=continuation/H, gain_pct=src.gain,
                         zero_cost=np.broadcast_to(z,src.J.shape), baseline_physical=get(0).physical.astype(float))
    return result


def infer(arms, B=DEFAULT_B, seed=DEFAULT_SEED, *, incomplete=False, paired_mask=None):
    """Every column uses the same crossed dataset, training and within-bank draws."""
    require(B > 0, "Positive number of draws required")
    cols = {(arm,period,k):v for arm,p in arms.items() for period,stats in p.items()
            for k,v in stats.items()}
    matrix = np.stack(list(cols.values()),axis=-1).astype(float)
    if paired_mask is None:
        ok = np.isfinite(matrix).all((0,1,2))
        require(incomplete or ok.all(), "Unconditional inference requires a complete panel")
        # Exclude whole *columns*, never offending rows. Undefined quantities
        # remain unavailable for all draws, even if a draw misses the failure.
        kept = matrix[...,ok]
        scores = np.full((B+1,len(cols)),np.nan)
        scores[0,ok] = kept.mean((0,1,2))
        scores[1:,ok] = _replicates(kept, (), B, seed)
        n = int(np.prod(matrix.shape[:3]))
    else:
        require(paired_mask.shape == matrix.shape[:3] and paired_mask.dtype == bool
                and paired_mask.any() and np.isfinite(matrix[paired_mask]).all(), "Invalid common mask")
        # Sensitivity only. Estimand is the ratio sum(w*x)/sum(w), with w a
        # common complete-case indicator resampled together with each row.
        kept = np.concatenate((np.where(paired_mask[...,None],matrix,0.),paired_mask[...,None]),axis=-1)
        full = np.vstack([kept.mean((0,1,2)), _replicates(kept, (), B, seed)])
        require(np.all(full[:,-1]>0), "A draw has no jointly observed rows")
        scores = full[:,:-1]/full[:,[-1]]
        n = int(paired_mask.sum())
    values = dict(zip(cols,scores.T))
    # Subtract only matched draws. Each pair shares all three resampling levels.
    for ref in ("State","Offline"):
        for period,stats in arms["Contrast"].items():
            for k in stats:
                values["Contrast-"+ref,period,k] = values["Contrast",period,k] - values[ref,period,k]
    result = {}
    for (label,period,k),x in values.items():
        score = dict(estimate=None, ci95=[None,None],n=n)
        if np.isfinite(x).all():
            score.update(estimate=float(x[0]), ci95=np.quantile(x[1:], [.025,.975]).tolist())
        if k == "net_pp" and score["estimate"] is not None:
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
                                     n=N, **{k:float(x[i,j].mean()) if np.isfinite(x[i,j]).all() else None
                                             for k,x in stats.items()}))
    return rows


def completion_bound(event, panels):
    """One-sided finite-sample bounds under a fixed-prefix assumption.

    This does not restore the missing outcome. It applies to arithmetic
    completions keeping the last recorded finite cost and nonnegative fees.
    Reintegrating the PDE can change the prefix and is outside the bound.
    """
    c = event["cut"]
    idx = CUTS.index(c)
    def costs(stop):
        return panels[event["env"],event["arm"],stop,H].J
    z, observed = costs(0), costs(c)
    i = DATA.index(event["dataset"]),SEEDS.index(event["training"]),event["index"]
    require(np.isnan(observed[i]), "Completion bounds require an actual missing endpoint")
    if np.count_nonzero(~np.isfinite(observed)) != 1:
        return None
    h = max(t for t in CHECKS if t<event["first_nonfinite"] and event["costs"][str(t)] is not None)
    partial = event["costs"][str(h)]
    ok = np.isfinite(observed)
    upper = 100.*(1.-partial/z[i])
    bound = (np.sum(100.*(z[ok]-observed[ok])/z[ok])+upper)/observed.size
    out = dict(last_checkpoint=h,partial_cost=partial,max_single_gain_pct=float(upper),
               max_mean_gain_pct=float(bound))
    for position,key in ((idx-1,"max_preceding_net_pp"),(idx+1,"min_following_net_pp")):
        other = costs(CUTS[position])
        if np.isfinite(other).all():
            gain = np.mean(100.*(z-other)/z)
            out[key] = float(bound-gain if position<idx else gain-bound)
    return out


def build(results, B=DEFAULT_B, seed=DEFAULT_SEED):
    panels,segments,sources,events = register(results)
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
                               family="bonferroni5 is restricted to net_pp across five blocks per env and label",
                               missing="A failed endpoint leaves every dependent full-sample estimate undefined",
                               sensitivity="Ratio estimator restricted to pairs finite for all arms and cuts"),
                   sources=sources, tasks={}, events=events, sensitivity={}, checks={})
    rows = []
    for event in events:
        if event["first_nonfinite"]>0:
            event["fixed_prefix_bound"] = completion_bound(event,panels)
    for env in ENVS:
        arms = {label:assemble(panels,segments,env,label) for label in ARMS}
        for label in ARMS:
            p,q = panels[env,label,0,H], panels[env,"Contrast",0,H]
            require(p.pairs == q.pairs and np.array_equal(p.J,q.J), "Arms have different evaluation paths")
            require(np.array_equal(p.physical,q.physical), "Arm-specific baseline flag")
        complete = np.logical_and.reduce([np.isfinite(panels[env,label,c,H].J) for label in ARMS for c in CUTS])
        summary["tasks"][env] = infer(arms,B,seed,incomplete=not complete.all())
        if not complete.all():
            summary["sensitivity"][env] = infer(arms,B,seed,paired_mask=complete)
        signs = np.stack([arms[k][f"{a}-{b}"]["split_sign_change"] for k in ARMS for a,b in BLOCKS])
        summary["checks"][env] = dict(complete=int(complete.sum()), pairs=complete.size,
                                      finite_segments=int(np.isfinite(signs).sum()),
                                      split_sign_change=int((signs==1).sum()))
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
    for pop,filename in (("tasks","intervals.csv"),("sensitivity","finite_pairs.csv")):
        scores = []
        for env,task in summary[pop].items():
            for label,periods in task.items():
                for period,metrics in periods.items():
                    for k,v in metrics.items():
                        lo,hi = v.get("bonferroni5",(None,None))
                        scores.append(dict(env=env,label=label,period=period,metric=k,n=v["n"],
                                           identified=v["estimate"] is not None,estimate=v["estimate"],
                                           lo95=v["ci95"][0],hi95=v["ci95"][1],lo5=lo,hi5=hi))
        write_csv(out/filename,scores)
    write_csv(out/"per_seed.csv",rows)
    write_csv(out/"provenance.csv",summary["sources"])


def value(score, digits=2):
    if score["estimate"] is None:
        return "NA"
    return f"{score['estimate']:+.{digits}f}"


def ci(score, digits=2):
    if score["estimate"] is None:
        return "NA"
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
                y = np.array([v["estimate"] for v in scores],dtype=float)
                lo,hi = np.array([v["ci95"] for v in scores],dtype=float).T
                x = idx+.21*(i-1)
                ax.vlines(x,lo,hi,color=colors[arm],lw=1.5)
                ax.scatter(x,y,marker=["o","s","^"][i],color=colors[arm],s=29,
                           edgecolors="white",linewidths=.5,zorder=3,label=arm)
                for pos in x[~np.isfinite(y)]:
                    ax.text(pos,.035,"NA",color=colors[arm],fontsize=8,weight="bold",ha="center",
                            transform=ax.get_xaxis_transform(),
                            bbox=dict(facecolor="white",edgecolor="none",pad=.5))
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
    if summary["events"]:
        fig.text(.06,.015,"NA marks a missing full-panel estimate. One Turb replay failed after withdrawal "
                 "at step 100.",fontsize=9,color=colors["Contrast"])
    fig.savefig(out/"withdrawal.png",facecolor="white")
    plt.close(fig)


def highlights(tasks):
    stop = tasks["turb"]["Contrast"]["stop50"]
    return [
        "## 前 50 步的收益能否保持到第 500 步？","",
        f"Turb 的 Contrast 在只评估前 50 步时，平均增益为 {ci(stop['prefix_gain_short_pct'])}%。"
        f"将这 50 步的节省折算为全时域贡献，只有 {ci(stop['before_pp'],3)} 个百分点。"
        f"停用后 450 步的平均贡献为 {ci(stop['after_pp'],3)} 个百分点，"
        f"两者合计的全程增益为 {ci(stop['prefix_gain_pct'],3)}%。"
        "分母统一后，前段和尾段才可相加。各项独立四舍五入。", "",
        "两种计量方式下，尾段平均节省都为负。逐轨迹除以各自的无控制代价时，尾段贡献的逐项区间低于零。"
        f"保留原始代价单位时，尾段平均节省为 {ci(stop['after_stop'])}，区间包含零。"
        "两种统计量对高代价样本的相对权重不同。", "",
        "| 任务 | 前 50 步贡献 pp | 此后全部零动作的尾段贡献 pp | 总增益 % |",
        "|---|---:|---:|---:|"]


def missing_note(summary):
    events = [e for e in summary["events"] if e["first_nonfinite"]>0]
    if not events:
        return []
    require(len(events)==1 and (events[0]["env"],events[0]["arm"],events[0]["cut"]) ==
            ("turb","Contrast",100), "Review any change in the failure pattern before publishing")
    event = events[0]
    task = summary["tasks"]["turb"]
    matched = summary["sensitivity"]["turb"]
    size = summary["checks"]["turb"]
    q = task["Contrast"]["50-100"]["numerical_rate"]
    bound = event["fixed_prefix_bound"]
    n,complete = size["pairs"],size["complete"]
    lines = ["", "## 第 100 步停用后的求解器失败", "",
        f"Turb 只有一条 Contrast 路径在第 100 步停用后发散。数据种子 {event['dataset']}，"
        f"训练标签 {event['training']}，场景索引 {event['index']}（从 0 开始）。"
        f"物理阈值在第 {event['first_physical']} 步首次触发，求解器在第 "
        f"{event['first_nonfinite']} 步首次返回非有限量。原始积分步长 {event['pde_dt']}，"
        f"每个控制周期 {event['pde_substeps']} 个子步。"
        f"本组数值失败率为 1/{n}（{q['estimate']*100:.3f}%，"
        f"逐项区间 {100*q['ci95'][0]:.3f}% 至 {100*q['ci95'][1]:.3f}%）。"
        "同一场景其余五个停用点都完成了 500 步。单次异常无法区分物理解的行为与数值离散误差。", "",
        "全样本表用 NA 表示所有依赖该终点的统计量，包括第 100 步停用的全程增益、"
        "50–100 和 100–250 两段的净贡献与延续项，以及涉及它们的配对差。"
        "实际控制路径上的同状态节省、前 100 步的代价、其他停用点、"
        "完整控制与零控制的全程端点都可以计算。", "",
        "### 全样本的 50–250 合并段", "",
        r"发现缺失后增加这项描述性复核。直接计算 $J^{(50)}-J^{(250)}$，"
        f"保留全部 {n} 个配对。下面统一用全程增益的百分点，"
        "合并段没有纳入原五段的多重比较校正。", "",
        "| 控制器或配对差 | 同状态 pp | 延续 pp | 净贡献 pp |",
        "|---|---:|---:|---:|"]
    for label,stats in task.items():
        z = stats["bridge50-250"]
        lines.append(f"| {label} | {ci(z['local_pp'],3)} | {ci(z['continuation_pp'],3)} | "
                     f"{ci(z['net_pp'],3)} |")
    full = task["Contrast"]
    parts = [full[k]["net_pp"] for k in ("0-10","10-50","bridge50-250","250-500")]
    lo,hi = parts[-1]["bonferroni5"]
    lines.extend(["",
        f"Contrast 的四个完整区间依次贡献 {'、'.join(value(z,3) for z in parts)} 个百分点，"
        f"全程增益 {ci(full['all']['gain_pct'],3)}%。"
        "四段在每条轨迹上均能还原总节省。"
        f"即使不使用合并段，最后 250 步的边际贡献仍可在全部样本上独立估计。"
        f"原五段 Bonferroni 校正后，该段区间为 [{lo:+.3f}, {hi:+.3f}] 个百分点。"
        "另两个任务的 Contrast 在每一段的同类校正区间都高于零。", "",
        "### 对缺失终点的算术界", "",
        f"如果固定最后一个可用检查点，即第 {bound['last_checkpoint']} 步的累计成本 "
        f"{bound['partial_cost']:.3f}，并要求后续每步成本非负，"
        f"那么任何满足这些条件的有限补全都使该行增益至多为 {bound['max_single_gain_pct']:+.3f}%。"
        f"由此得到本批 {n} 行在第 100 步停用的平均增益上界 "
        f"{bound['max_mean_gain_pct']:+.3f}%。"
        f"50–100 段的平均净贡献至多 {bound['max_preceding_net_pp']:+.3f} 个百分点，"
        f"100–250 段至少 {bound['min_following_net_pp']:+.3f} 个百分点。"
        "这些是对固定记录的单侧算术约束，无法提供总体置信区间。"
        "重新积分若改变此前轨迹，原界就不再适用。未向主表填入任何假设成本。", "",
        f"### 三臂各停用点均有效的 {complete} 对样本", "",
        "为评估缺失的影响，所有策略和停用点共同去掉这一个数据种子、训练标签与场景的组合。"
        "每次重采样同步携带完整性标记，以保留行之和除以保留行数，所有配对差共享分母。"
        "筛选依赖观测到的结果，以下统计只适用于该条件子集。"
        "完整五段和其他指标见 [有限配对敏感性](finite_pairs.csv)。", "",
        "| 控制器或配对差 | 50–100 净贡献 pp | 100–250 净贡献 pp | 在 100 停用的全程增益或差 |",
        "|---|---:|---:|---:|"])
    for label,z in matched.items():
        lines.append(f"| {label} | {ci(z['50-100']['net_pp'],3)} | {ci(z['100-250']['net_pp'],3)} | "
                     f"{ci(z['stop100']['prefix_gain_pct'],3)} |")
    return lines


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
        "0、10、50、100、250 和 500。全程评估时域统一为 500 步。"
        "在同一条初态和外力路径上执行控制器前 $b$ 个动作，随后把每个动作置零。"
        "三个控制器使用相同的动作比例 0.25。Contrast 和 State 都在扩展数据上训练，"
        "Offline 用原始离线数据训练同一 Contrast 目标。"
        "图表中 NA 表示有关的停用路径发生了数值失败，无法估计全样本均值。", "",
        "![各任务停止时间、边际净贡献和同状态贡献](withdrawal.png)", "",
        *highlights(tasks)]
    for env,title in ENVS.items():
        z = tasks[env]["Contrast"]["stop50"]
        text.append(f"| {title} | {ci(z['before_pp'],3)} | {ci(z['after_pp'],3)} | {ci(z['prefix_gain_pct'],3)} |")
    text.extend(["", "## Turb 的前缀与零动作尾段", "",
        "下表使用每条样本自身的无控制代价。第一列增益只评估到停用时刻，"
        "分母是该短时域的无控制代价。其余三列的分母都是 500 步无控制代价。"
        "前段与尾段的贡献相加，得到整条停用路径对无控制的增益。", "",
        "| 模型 | 停用步 | 截至停用时增益 % | 停用前贡献 pp | 停用后贡献 pp | 第 500 步增益 % |",
        "|---|---:|---:|---:|---:|---:|"])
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
                pos = sum(r["net_pp"]>0 for r in cells if r["net_pp"] is not None)
                valid = sum(r["net_pp"] is not None for r in cells)
                cell_count = f"{pos}/{valid}" + (f"（另 {len(cells)-valid} 组 NA）" if valid<len(cells) else "")
                text.append(f"| {title} | {arm} | {a}–{b} | {ci(z['local_pp'],4)} | {ci(z['continuation_pp'],3)} | "
                            f"{ci(z['net_pp'],3)} | {cell_count} | {value(z['prefix_gain_pct'])} |")
    text.extend(missing_note(summary))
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
                   for x in blocks(task,arm)) for k in ("physical_rate","numerical_rate")}
    tested = sum(x["finite_segments"] for x in summary["checks"].values())
    sign_changes = sum(x["split_sign_change"] for x in summary["checks"].values())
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
        f"原始累计成本采用 FP32。独立求和场与动作代价后，{tested:,} 个可计算量中有 {sign_changes} 个边际净贡献"
        "改变负值判定。延续项包含两种累加方式的数值差。",
        f"- 所有非空停用点合计 {count*N*len(BLOCKS):,} 条回放中，"
        f"物理阈值报警 {flags['physical_rate']} 次，数值报警 {flags['numerical_rate']} 次。"
        "同一前缀上的事件可被多次计入。主分析保留所有样本并标记无法计算的估计量。",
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
