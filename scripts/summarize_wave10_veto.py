"""Paired accounting of stage vetoes, untreated trajectories and solver agreement."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_veto as s, wave10_stage_order as order
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import aggregate, complete_mean, path_metrics, paired_metrics, DEFAULT_SEED, BOOTSTRAP
from scripts import export_wave10_veto as export

require = export.require
DATA = tuple(d for _,_,d,_ in s.BLOCKS)
FLAGS = ("physical","numerical","latent")
TRIAL = ("first_worse","first_trial_invalid")
WORK = ("external","control","viscous","residual","absolute_residual")
WITHDRAW = ("contrast_veto","oracle_veto")
PAIRS = ([(k,"zero") for k in s.LABELS[1:]]+[(k+"_veto",k) for k in s.RULES]
         +[("contrast"+q,k+q) for k in s.RULES[1:] for q in ("","_veto")]
         +[(k+p,k+q) for k in WITHDRAW for p,q in (("","_50"),("","_250"),("_250","_50"))])


def vec(values,name):
    require(isinstance(values,list) and len(values)==s.N and all(v is None or export.check.number(v)
            for v in values),f"Wrong {name} vector")
    return np.array(values,dtype=float)


def count(values,name):
    v = vec(values,name)
    require(np.isin(v,np.arange(s.H+1)).all(),f"Invalid {name} counts")
    return v


def validate(row,name,check):
    active = name in s.ARMS
    alarms = FLAGS+TRIAL if active else FLAGS
    keys = {*alarms,"by_horizon"}
    if name in s.BUDGET:
        keys.add("work")
        require(set(row["work"])==set(WORK),"Missing work")
    if active:
        keys.update(("command","proposal"))
        require(export.check.sha(row["proposal"]) and export.check.sha(row["command"]),"Command identity")
    require(set(row)==keys and set(row["by_horizon"])==set(map(str,s.ENDS)),"Missing horizon")
    times = {k:vec(row[k],k) for k in alarms}
    valid = np.r_[-1,1:s.H+1]
    require(all(np.isin(a,valid).all() for a in times.values()),"Invalid alarm time")
    if name=="zero":
        require((times["latent"]==-1).all(),"Untreated estimator")
    if active:
        a,b,c = (count(check[k],k) for k in ("invalid","accepted","violations"))
        v = vec(check["minimum"],"minimum")
        total = vec(check["total"],"total")
        require(np.array_equal(a>0,times["first_trial_invalid"]>0) and
                np.array_equal((a+c)>0,times["first_worse"]>0) and np.all(a+c<=s.H)
                and np.array_equal(a>0,np.isnan(v)) and np.array_equal(a>0,np.isnan(total))
                and np.array_equal((c>0)&(a==0),v<0),"Trial audit mismatch")
        final = row["by_horizon"][str(s.H)]
        delta = vec(final["immediate"],"immediate")
        require(np.array_equal(b,final["accepted"]) and np.allclose(total[a==0],delta[a==0],
                rtol=1.e-9,atol=2.e-12),"Wrong accumulated saving")
        if name.endswith("_veto"):
            require(np.all(c==0) and np.all(a+b<=s.H) and
                    np.all((delta[a==0]>0)==(b[a==0]>0)),"Veto invariant")
        else:
            require(row["proposal"]==row["command"] and np.all(b==s.H),"Ordinary proposal changed")
    return times


def vectors(row,h,times,name):
    v = row["by_horizon"][str(h)]
    cost,fee = (vec(v[k],k) for k in ("cost","fee"))
    flags = {k:(t>0)&(t<=h) for k,t in times.items()}
    require(np.all((fee>=0)|np.isnan(fee)) and np.all((cost>=fee-1.e-11)|np.isnan(cost)),
            "Invalid cost or effort")
    require(np.all(np.isfinite(cost)|(flags["numerical"]&flags["physical"])),"Unmarked invalid cost")
    if name=="zero":
        require((fee==0).all(),"Untreated charge")
    out = dict(cost=cost,effort=fee,**flags)
    if name in s.ARMS:
        n,d = count(v["accepted"],"accepted"),vec(v["immediate"],"immediate")
        require((n<=h).all() and np.all(np.isfinite(d)|flags["first_trial_invalid"]),"Bad trial")
        if name.endswith("_veto"):
            good = ~flags["first_trial_invalid"]
            require(np.array_equal(flags["first_worse"],~good) and np.all(d[good]>=0)
                    and np.array_equal(n[good]==0,d[good]==0),"Veto raised a one-period cost")
        out.update(immediate=np.where(flags["first_trial_invalid"],np.nan,d),accepted=n)
    return out


def scale(v,z):
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        return np.where(np.isfinite(z)&(z>0),v/z*100.,np.nan)


def score(v,z):
    c,fee = v["cost"],v["effort"]
    flags = {k:v[k] for k in FLAGS}
    actual = path_metrics(c,z,state=c-fee,effort=fee,**flags)
    # A failed trial cannot contribute a gain, including when the chosen fallback is finite.
    bad = v["numerical"]
    a = path_metrics(np.where(bad,np.nan,c),z,**flags)
    met = a["metrics"]
    for k in ("state","cost","effort"):
        met[k] = actual["metrics"][k]
    met.update(invalid_reference=float((~np.isfinite(z)|(z<=0)).mean()),
               invalid_cost=float((~np.isfinite(c)).mean()))
    a.update(trajectory_cost=c,paid=fee)
    return a


def local(a,v,h):
    g,d,z = a["gain"],v["immediate"],a["zero"]
    good = np.isfinite(g)&np.isfinite(d)
    reversal = good&(g<0)&(d>0)
    strict = reversal&~v["first_worse"]
    a.update(valid=good,reversal=reversal,strict=strict,immediate=d,accepted=v["accepted"])
    pct = scale(d,z)
    return dict(valid=float(good.mean()),reversal=float(reversal.mean()),strict=float(strict.mean()),
                never_worse=float((~v["first_worse"]).mean()),accepted=float(v["accepted"].mean()/h),
                trial_invalid=float(v["first_trial_invalid"].mean()),immediate=complete_mean(d),
                immediate_pp=complete_mean(pct),continuation_pp=complete_mean(g-pct),
                continuation=complete_mean(z-a["cost"]-d))


def budget(initial,row,zero,a):
    w,b = ({k:vec(r["work"][k],k) for k in WORK} for r in (row,zero))
    good = np.isfinite(a["trajectory_cost"])
    rec = sum(w[k] for k in WORK[:-1])+s.H*initial+a["paid"]
    require(np.allclose(rec[good],a["trajectory_cost"][good],rtol=2.e-9,atol=2.e-9),
            "Broken work balance")
    require(np.all(w["absolute_residual"][good]+1.e-10>=np.abs(w["residual"][good])),
            "Residual exceeds absolute sum")
    out = {k:complete_mean(w[k]) for k in WORK}
    pieces = {k:b[k]-w[k] for k in WORK[:-1]}
    pieces["effort"] = -a["paid"]
    mask = np.isfinite(a["gain"])
    pp = {k:np.where(mask,scale(v,a["zero"]),np.nan) for k,v in pieces.items()}
    require(np.allclose(sum(pp.values())[mask],a["gain"][mask],rtol=1.e-7,atol=1.e-6),"Paired work balance")
    out.update({k+"_pp":complete_mean(v) for k,v in pp.items()})
    out.update(gain=complete_mean(a["gain"]),absolute_residual_pp=complete_mean(
        np.where(mask,scale(w["absolute_residual"]+b["absolute_residual"],a["zero"]),np.nan)))
    return out


def agreement(parts):
    require(set(parts)==set(s.SCHEMES),"Incomplete set of solvers")
    intersect = lambda key: np.logical_and.reduce([a[key] for a in parts.values()])
    intact = intersect("valid")
    rev,strict = intersect("reversal"),intersect("strict")
    any_rev = np.logical_or.reduce([a["reversal"] for a in parts.values()])
    return dict(valid_all=int(intact.sum()),reversals=int(rev.sum()),strict_count=int(strict.sum()),
                strict_rate=float(strict.mean()),reversal_rate=float(rev.mean()),intact=int(intact.all()),
                majority=int(intact.all() and strict.mean()>.5),majority_lower=int(strict.mean()>.5),
                disagreement=int(np.sum(intact&any_rev&~rev)),missing=int((~intact).sum()))


def withdrawals(by_h,k):
    """Successive interventions with the same untreated H500 denominator."""
    final = by_h[s.H]
    stop = [final[name]["gain"] for name in ("zero",k+"_50",k+"_250",k)]
    response = [b-a for a,b in zip(stop,stop[1:])]
    g = final[k]["gain"]
    complete = np.isfinite(g)&np.logical_and.reduce([np.isfinite(a) for a in stop])
    require(np.allclose(sum(response)[complete],g[complete]),"Withdrawal telescoping")
    for h in (50,250):
        for t,p in by_h.items():
            if t<=h:
                for name in ("trajectory_cost","paid"):
                    require(np.array_equal(p[k][name],p[f"{k}_{h}"][name],equal_nan=True),
                            "Changed copied prefix")
    z = final[k]["zero"]
    inst = [np.zeros_like(g)]+[scale(by_h[h][k]["immediate"],z) for h in (50,250,s.H)]
    out = dict(gain=complete_mean(g),invalid=float((~complete).mean()))
    for i,label in enumerate(("prefix","middle","late")):
        x,y = response[i],inst[i+1]-inst[i]
        out[label] = complete_mean(x)
        out[label+"_immediate"] = complete_mean(y)
        out[label+"_continuation"] = complete_mean(x-y)
        out[label+"_opposed"] = float((np.isfinite(x)&(x<0)&np.isfinite(y)&(y>0)).mean())
    return out


def process(r,products,events,cross):
    c = r["configuration"]
    env,ds,scheme = c["env"],c["ds"],c["scheme"]
    meta = dict(dataset=ds,env=env,scheme=scheme)
    m = r["metrics"]
    rows = m["rows"]
    initial = vec(m["initial"],"initial")
    require(np.all(np.isfinite(initial)&(initial>=0)),"Invalid initial energy")
    alarm = {}
    for name in s.LABELS:
        alarm[name] = validate(rows[name],name,r["checks"].get(name))
        for label,times in alarm[name].items():
            events.update((env,scheme,name,label,int(t)) for t in times)
    by_h = {}
    for h in s.ENDS:
        panel = {}
        tags = dict(meta,horizon=h)
        for name in s.LABELS:
            v = vectors(rows[name],h,alarm[name],name)
            if name=="zero":
                z = v["cost"]
            a = score(v,z)
            panel[name] = a
            products["policy"].append(dict(**tags,arm=name,**a["metrics"]))
            if name in s.ARMS:
                metrics = local(a,v,h)
                products["stage"].append(dict(**tags,arm=name,**metrics))
                ref = cross.setdefault((env,ds,h,name),{})
                require(scheme not in ref,"Repeated solver")
                ref[scheme] = {k:a[k] for k in ("valid","reversal","strict","gain")}
                if h==s.H:
                    raw = r["checks"][name]["order"]
                    require(("external" in raw)==(name in s.BUDGET),"Unexpected work witness")
                    audit = order.summary(raw,a)
                    first = vec(raw["first"],"first")
                    require(np.isin(first,np.r_[-1,1:s.H+1]).all(),"Incorrect witness time")
                    events.update((env,scheme,name,"first_excess_strict",int(t))
                                  for t in np.where(a["strict"],first,-1))
                    parts = {k:audit.pop(k) for k in list(audit) if k.endswith(("_negative","_at_loss"))}
                    products["order"].append(dict(**meta,arm=name,**audit))
                    if parts:
                        products["witness"].append(dict(**meta,arm=name,strict=audit["strict"],**parts))
                if by_h:
                    last = by_h[max(by_h)][name]["accepted"]
                    require(np.all((0<=v["accepted"]-last)&(v["accepted"]-last<=h-max(by_h))),
                            "Decision counts cannot decrease")
            if h==s.H and name in s.BUDGET:
                products["work"].append(dict(**meta,arm=name,**budget(initial,rows[name],rows["zero"],a)))
        for x,y in PAIRS:
            products["paired"].append(dict(**tags,left=x,right=y,**paired_metrics(panel[x],panel[y])))
        by_h[h] = panel
    for name in WITHDRAW:
        products["withdrawal"].append(dict(**meta,arm=name,**withdrawals(by_h,name)))


def summarize(folder):
    labels = dict(policy=("env","scheme","horizon","arm"),stage=("env","scheme","horizon","arm"),
                  work=("env","scheme","arm"),paired=("env","scheme","horizon","left","right"),
                  order=("env","scheme","arm"),witness=("env","scheme","arm"),
                  withdrawal=("env","scheme","arm"),agreement=("env","horizon","arm"),
                  solver=("env","horizon","arm","left","right"))
    products = {k:[] for k in labels}
    events,cross = Counter(),{}
    attempts,periods,branches,jobs = 0,0,0,0
    for r in export.records(folder):
        process(r,products,events,cross)
        attempts += len(r["earlier_attempts"])
        periods += r["metrics"]["periods"]
        branches += r["metrics"]["solver_branches"]
        jobs += 1
    require(len(cross)==len(s.TASKS)*len(DATA)*len(s.ENDS)*len(s.ARMS) and jobs==192,"Missing assignments")
    for (env,d,h,k),parts in cross.items():
        key = dict(env=env,dataset=d,horizon=h,arm=k)
        products["agreement"].append(dict(**key,**agreement(parts)))
        for p,q in (("wide","low"),("fine","wide"),("fine","low")):
            x,y = (parts[j]["gain"] for j in (p,q))
            have = np.isfinite(x)&np.isfinite(y)
            products["solver"].append(dict(**key,left=p,right=q,gain_pp=complete_mean(x-y),
                switched=float((have&((x<0)!=(y<0))).mean()),missing=float((~have).mean())))
    for k,group in labels.items():
        data = products[k]
        metrics = [name for name in data[0] if name not in {*group,"dataset","other"}]
        estimates = aggregate(data,group,DATA,metrics)
        write_csv(folder/(k+"_blocks.csv"),data)
        write_csv(folder/(k+".csv"),estimates)
        print(k,len(data),len(estimates),flush=True)
    timing = [dict(env=e,scheme=g,arm=a,event=event,first_step=t,count=n)
              for (e,g,a,event,t),n in sorted(events.items())]
    require(sum(events.values())==jobs*s.N*(len(s.LABELS)*len(FLAGS)+len(s.ARMS)*(len(TRIAL)+1)),
            "Missing first event count")
    write_csv(folder/"first_counts.csv",timing)
    note = dict(jobs=jobs,blocks_per_task=len(DATA),original_starts=len(DATA)*len(s.TASKS)*s.N,periods=periods,
                solver_advances=branches,verified_veto_decisions=jobs*s.N*s.H*len(s.RULES),new_tests=0,
                earlier_attempts=attempts,bootstrap_seed=DEFAULT_SEED,bootstrap_draws=BOOTSTRAP)
    (folder/"validation.json").write_bytes((json.dumps(note,indent=2)+"\n").encode())
    print(note)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=export.DEST)
    summarize(p.parse_args().out)
