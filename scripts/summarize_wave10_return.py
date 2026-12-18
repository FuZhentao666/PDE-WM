"""Whole-block feedback events, solver interventions and practical H500 comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_wave10_return import verify,require,DEST,EVAL,study
from pde_wm.wave10.records import cost,same,timed_flag,finite
from pde_wm.wave10.statistics import _tail,DEFAULT_B,DEFAULT_SEED
from pde_wm.wave10.study import write_csv,write_gz
from pde_wm.wave10.replication import binom_tail,lower_bound
from pde_wm.wave10.telemetry import CHECKS

EVENTS=("crossed_feedback","leading_direction","boundary_gap","positive_w90","beats_fixed_w",
        "beats_supervised","beats_learned_load","beats_field")
FAMILY=16
POOLED=101
UTILITY={
    "beats_fixed_w":("W_base","W_constant14","W_onehalf"),
    "beats_supervised":("E_base","E_constant14","E_onehalf","E_g90"),
    "beats_learned_load":tuple(k for k in study.BASELINES if k[0] in "GL"),
    "beats_field":tuple(k for k in study.BASELINES if k[0] in "CF")
}


@dataclass
class Arm:
    gain: np.ndarray
    raw: np.ndarray
    zero: np.ndarray
    field: np.ndarray
    effort: np.ndarray
    flags: dict

    @property
    def clean(self):
        return not (self.flags["ordinary"]|self.flags["excess"]).any()

    @property
    def positive(self):
        return self.clean and bool(self.gain.mean()>0.)

    def stats(self):
        bad=~np.isfinite(self.gain)
        w,c=(None,None) if bad.any() else map(float,_tail(self.gain))
        return dict(gain=finite(self.gain.mean()),cost=finite(self.raw.mean()),zero=finite(self.zero.mean()),
                    field=finite(self.field.mean()),effort=finite(self.effort.mean()),
                    worst10=w,cvar10=c,negative=None if bad.any() else float((self.gain<0).mean()),
                    **{k:float(v.mean()) for k,v in self.flags.items()})


def extract(row,h,leading):
    b=row["by_horizon"][str(h)]
    raw,z,field,effort=[cost(b[k]) for k in ("raw_cost","zero_cost","state_cost","action_cost")]
    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
        gain=np.where(np.isfinite(z)&(z>0)&np.isfinite(raw),100.*(z-raw)/z,np.nan)
    n=row["n"]
    require(all(v.shape==(n,) for v in (gain,raw,z,field,effort)) and b["n"]==n,
            "Incorrect episode count")
    require(np.allclose(gain,cost(b["gain"]),equal_nan=True,rtol=1.e-5,atol=1.e-5),
            "Gain disagrees with actual cost and denominator")
    bad=~np.isfinite(gain)
    flags=dict(invalid=bad,adverse=(gain<0)|bad,physical=timed_flag(row["first_physical"],h),
               internal=timed_flag(row["first_latent"],h),readout=timed_flag(row["first_readout"],h),
               numerical=timed_flag(row["first_nonfinite"],h))
    ordinary=bad|~np.isfinite(field)|~np.isfinite(effort)
    for key in ("physical","internal","readout","numerical"):
        ordinary|=flags[key]
    if h==500:
        for k in (("norm_by_start","leading_mean","leading_abs","leading_rms") if leading else ("norm_by_start",)):
            ordinary|=~np.isfinite(cost(row[k]))
    flags["ordinary"]=ordinary
    excess=np.asarray(row["first_excess"])
    flags["excess"]=timed_flag(excess,h)
    flags["any_event"]=ordinary|flags["excess"]
    held=np.asarray(row["first_lock"] if leading else [-1]*n)
    flags["held"]=timed_flag(held,h)
    flags["held_before_excess"]=flags["held"]&flags["excess"]&(held<excess)
    require(all(v.shape==(n,) for v in flags.values()),"Incomplete flags")
    return Arm(gain,raw,z,field,effort,flags)


def diff(a,b):
    require(same(a.zero,b.zero),"Different denominators within one rollout")
    delta=a.gain-b.gain
    w,c=(None,None) if not np.isfinite(delta).all() else [float(x-y) for x,y in zip(_tail(a.gain),_tail(b.gain))]
    return dict(gain=finite(delta.mean()),saving=finite((b.raw-a.raw).mean()),
                field_saving=finite((b.field-a.field).mean()),effort_saving=finite((b.effort-a.effort).mean()),
                win=float((delta>0).mean()) if np.isfinite(delta).all() else None,
                missing=float((~np.isfinite(delta)).mean()),worst10=w,cvar10=c,
                **{k:float((v.astype(float)-b.flags[k]).mean()) for k,v in a.flags.items()})


def utility_win(a,peers):
    return a.positive and all(b.clean and bool((a.gain-b.gain).mean()>0.) for b in peers)


def ballot(by_stage):
    """Exactly eight conjunctions per flow, including clean untreated paths."""
    result={k:True for k in EVENTS}
    for stage in ("stress","refine"):
        v=by_stage[stage]
        for k in EVENTS[:3]:
            result[k]&=v["zero"].clean
        for head in ("W","E"):
            def get(name):
                return v[head+"_"+name]
            for low,high in (("g80","low_out_high_return"),("high_out_low_return","g120")):
                result["crossed_feedback"]&=get(low).positive and get(high).flags["excess"].mean()>.5
            result["leading_direction"]&=get("lead").positive and get("perp").flags["excess"].mean()>.5
            result["boundary_gap"]&=get("g101").flags["any_event"].mean()<.05 and (
                get("g120").flags["held_before_excess"].mean()>.5)
    v=by_stage["utility"]
    a=v["W_g90"]
    result["positive_w90"]=v["zero"].clean and a.positive
    for name,tags in UTILITY.items():
        result[name]=v["zero"].clean and utility_win(a,[v[j] for j in tags])
    return {k:bool(v) for k,v in result.items()}


def pairs(st):
    if st=="utility":
        for tag in ("W_g90","E_g90"):
            for other in study.keys(st):
                if tag!=other:
                    yield tag,other
        for label in ("W","E"):
            for value in study.UTILITY:
                yield label+"_"+value,"zero"
    else:
        for label in ("W","E"):
            for i,j in (("lead","perp"),("lead","g120"),("g80","low_out_high_return"),
                        ("high_out_low_return","g120"),("high_out_low_return","g80"),("g120","g101")):
                yield label+"_"+i,label+"_"+j
            for value in study.STRESS:
                yield label+"_"+value,"zero"


def tests(votes):
    results=[]
    for e in ("jets","turb"):
        subset=[row for row in votes if row["env"]==e]
        require(len(subset)==32 and len({r["train_ds"] for r in subset})==32,"Missing independent refit")
        for j,k in enumerate(EVENTS,1):
            count=sum(int(row[k]) for row in subset)
            p=binom_tail(count,32)
            results.append(dict(env=e,index=j,event=k,wins=count,n=32,p=p,adjusted=min(1.,FAMILY*p),
                                simultaneous_lower=lower_bound(count,32,FAMILY),reject=int(p*FAMILY<=.05),
                                pooled_adjusted=min(1.,POOLED*p),pooled_reject=int(p*POOLED<=.05)))
    require(len(results)==FAMILY,"Changed family size")
    return results


def estimates(rows,keys,metrics,final):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    n=32 if final else 1
    if final:
        rng=np.random.default_rng(DEFAULT_SEED)
        draws=rng.integers(0,n,size=(DEFAULT_B,n))
        weights=np.stack([(draws==i).mean(1) for i in range(n)],1)
    answer=[]
    for key,subset in sorted(groups.items()):
        block=sorted(subset,key=lambda r:r["train_ds"])
        require(len({r["train_ds"] for r in block})==len(block)==n,"Missing batch for a descriptive estimand")
        row=dict(zip(keys,key),batches=n,starts=sum(r["n"] for r in block))
        x=np.asarray([[r[k] for k in metrics] for r in block],float)
        good=np.isfinite(x).all(0)
        ci=np.full((2,len(metrics)),np.nan)
        if final and good.any():
            ci[:,good]=np.quantile(weights@x[:,good],[.025,.975],axis=0)
        for j,k in enumerate(metrics):
            row[k]=finite(x[:,j].mean())
            row[k+"_lo"]=finite(ci[0,j])
            row[k+"_hi"]=finite(ci[1,j])
        answer.append(row)
    return answer


def summarize(root,final):
    stats,effects,poles=[],[],[]
    panels=defaultdict(dict)
    audits=[]
    earlier=0
    for r in verify(root,final):
        c,m=r["configuration"],r["metrics"]
        stage=c["stage"]
        earlier+=len(r["earlier_attempts"])
        if stage not in EVAL:
            continue
        probe=r["trace_validation"]
        rows=list(probe["arms"].values())
        def peak(field):
            return max((v[field] for v in rows if v.get(field) is not None),default=None)
        audits.append(dict(id=c["experiment_id"],split=c["split"],steps=probe["rows"]*500,
                           finite_actions=sum(v["actions"] for v in rows),readout=peak("readout_error"),
                           action=peak("action_error"),balance=peak("balance_error"),observed=peak("rounded_error"),
                           trace=probe["trace_sha256"]))
        if (c["split"]=="independent")!=final:
            continue
        env,d=c["env"],c["train_ds"]
        header=dict(env=env,stage=stage,train_ds=d,training=c["seed"],ds=c["ds"],evaluation=c["evaluation"],
                    refine=c["refine"],n=c["n"])
        for kind,info in m["settings"].items():
            for k,item in info["cases"].items():
                poles.append(dict(**header,arm=k,method=kind,unit_gain=info["threshold"],**item))
        for h in CHECKS:
            arms={k:extract(v,h,k[0] in ("W","E")) for k,v in m["rows"].items()}
            zero=arms["zero"]
            require(same(zero.raw,zero.zero) and all(same(b.zero,zero.raw) for b in arms.values()),
                    "Incorrect panel-specific untreated cost")
            for k,a in arms.items():
                stats.append(dict(**header,h=h,arm=k,**a.stats()))
            for k,j in dict.fromkeys(pairs(stage)):
                effects.append(dict(**header,h=h,arm=k,other=j,**diff(arms[k],arms[j])))
            if h==500:
                require(stage not in panels[env,d],"Duplicate intervention stage")
                panels[env,d][stage]=arms
    votes=[]
    for (env,d),v in sorted(panels.items()):
        require(set(v)==set(EVAL),"Incomplete intervention block")
        votes.append(dict(env=env,train_ds=d,**{k:int(x) for k,x in ballot(v).items()}))
    require(len(votes)==(64 if final else 2),"Incomplete feedback protocol")
    write_csv(root/"by_block.csv",stats)
    write_csv(root/"paired_by_block.csv",effects)
    write_csv(root/"poles.csv",poles)
    write_csv(root/"validation.csv",audits)
    groups=estimates(stats,["env","stage","h","arm"],list(stats[0])[list(stats[0]).index("gain"):],final)
    delta=estimates(effects,["env","stage","h","arm","other"],list(effects[0])[list(effects[0]).index("gain"):],final)
    write_csv(root/"groups.csv",groups)
    write_csv(root/"effects.csv",delta)
    signs=tests(votes) if final else []
    if final:
        write_csv(root/"events.csv",votes)
        write_csv(root/"tests.csv",signs)
    check=dict(phase="independent" if final else "pilot",earlier_attempts=earlier,
               audited_steps=sum(x["steps"] for x in audits),verified_actions=sum(x["finite_actions"] for x in audits),
               max_readout_error=max(x["readout"] for x in audits),max_action_error=max(x["action"] for x in audits),
               max_balance_error=max(x["balance"] for x in audits),max_observed_error=max(x["observed"] for x in audits),
               B=DEFAULT_B if final else 0,seed=DEFAULT_SEED if final else None,batches=len(votes),
               groups=len(groups),contrasts=len(delta),tests=len(signs))
    write_gz(root/"summary.json.gz",dict(validation=check,groups=groups,effects=delta,tests=signs))
    print(check,flush=True)
    for event in signs:
        print(event["env"],event["event"],event["wins"],event["adjusted"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--final",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    summarize(a.out,a.final)
