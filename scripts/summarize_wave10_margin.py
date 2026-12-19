"""Block estimates for fixed-margin choices and their two-period alternatives."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_margin as s
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import aggregate,complete_mean,path_metrics,paired_metrics,DEFAULT_SEED,BOOTSTRAP
from scripts import export_wave10_margin as export

require=export.require
DATA=tuple(d for _,_,d,_ in s.source.BLOCKS)
PAIRS=([(k,"zero") for k in s.ARMS]+
       [(src+"_"+p,src+"_"+q) for src in s.SOURCES for q,p in itertools.combinations(s.METHODS,2)]+
       [("contrast_"+m,"oracle_"+m) for m in s.METHODS])
BASE=("env","scheme","horizon")
GROUPS=dict(policy=BASE+("arm",),stage=BASE+("arm",),future=BASE+("arm",),paired=BASE+("left","right"),
            agreement=("env","horizon","arm"),solver=("env","horizon","arm","left","right"))


def alarm(row,flag,end):
    t=np.asarray(row[flag])
    return (t>0)&(t<=end)


def outcome(row,zero,h):
    """Finite physical/latent alarms are retained. Required nonfinite data invalidate the prefix."""
    data=row["by_horizon"][str(h)]
    failure={k:alarm(row,k,h) for k in ("physical","numerical","latent")}
    c=np.where(failure["numerical"],np.nan,np.asarray(data["cost"],float))
    fee=np.where(failure["numerical"],np.nan,np.asarray(data.get("fee",np.zeros_like(c)),float))
    z=np.where(alarm(zero,"numerical",h),np.nan,np.asarray(zero["by_horizon"][str(h)]["cost"],float))
    ref_alarm=alarm(zero,"physical",h)|alarm(zero,"numerical",h)|~np.isfinite(z)|(z<=0)
    a=path_metrics(c,z,state=c-fee,effort=fee,other=ref_alarm,**failure)
    valid=np.isfinite(a["gain"])
    a.update(valid=valid)
    a["metrics"].update(savings=complete_mean(np.where(valid,z-c,np.nan)),
                        invalid_reference=float((~np.isfinite(z)|(z<=0)).mean()))
    return a


def stage(a,data,h):
    g,z,valid=a["gain"],a["zero"],a["valid"]
    measure=lambda k:np.where(valid,np.asarray(data[k],float),np.nan)
    with np.errstate(divide="ignore",invalid="ignore"):
        factor=np.where(valid,100./z,np.nan)
    s0=measure("instant")
    rev=valid&(g<0)&(s0>0)
    a["reversal"]=rev
    result=dict(reversal=float(rev.mean()),strict_count=int(rev.sum()),valid=float(valid.mean()),
                positive=float((valid&(s0>0)).mean()),continuation=complete_mean(z-a["cost"]-s0),
                continuation_pp=complete_mean(g-factor*s0))
    for name in ("instant","base","slack"):
        result[name]=complete_mean(measure(name))
        result[name+"_pp"]=complete_mean(factor*measure(name))
    for name in ("nonzero","amplitude",*(f"count{i}" for i in range(len(s.SCALES)))):
        result[name]=complete_mean(measure(name)/h)
    return result


def future(a,row,h):
    """Stop at h-1, admitting no comparison whose next state is outside the prefix."""
    data=row["by_horizon"][str(h)]
    valid=a["valid"]&~alarm(row,"next_bad",h-1)
    def take(key):
        return np.where(valid,np.asarray(data[key],float),np.nan)
    changed,regret,improvement=map(take,("changed","regret","improvement"))
    require(all((v[valid]>=0).all() for v in (changed,regret,improvement))
            and (changed[valid]<=h-1).all(),"Invalid history comparison")
    with np.errstate(divide="ignore",invalid="ignore"):
        factor=np.where(valid,100./a["zero"],np.nan)
    return dict(missing=float((~valid).mean()),disagreement=complete_mean(changed/(h-1)),
                regret=complete_mean(regret),regret_pp=complete_mean(regret*factor),
                improvement=complete_mean(improvement),improvement_pp=complete_mean(improvement*factor))


def process(r,products,cross,ends=s.ENDS):
    c=r["configuration"]
    env,d,scheme=c["env"],c["ds"],c["scheme"]
    rows=r["metrics"]["rows"]
    for h in ends:
        group=dict(env=env,scheme=scheme,dataset=d,horizon=h)
        paths={}
        for name in s.LABELS:
            row=rows[name]
            a=paths[name]=outcome(row,rows["zero"],h)
            key=dict(**group,arm=name)
            products["policy"].append(dict(**key,**a["metrics"]))
            if name!="zero":
                products["stage"].append(dict(**key,**stage(a,row["by_horizon"][str(h)],h)))
                parts=cross.setdefault((env,d,h,name),{})
                require(scheme not in parts,"Repeated scheme in one block")
                parts[scheme]=a
                if "next_bad" in row:
                    products["future"].append(dict(**key,**future(a,row,h)))
        for p,q in PAIRS:
            products["paired"].append(dict(**group,left=p,right=q,**paired_metrics(paths[p],paths[q])))


def compare(parts):
    require(set(parts)==set(s.source.SCHEMES),"Missing numerical scheme")
    common=lambda k:np.logical_and.reduce([a[k] for a in parts.values()])
    have,rev=common("valid"),common("reversal")
    ever=np.logical_or.reduce([a["reversal"] for a in parts.values()])
    return dict(valid_all=int(have.sum()),missing=int((~have).sum()),strict_count=int(rev.sum()),
                reversal=float(rev.mean()),majority=int(have.all() and rev.mean()>.5),
                disagreement=float((have&ever&~rev).mean()))


def across(cross,products):
    for (env,d,h,name),parts in cross.items():
        key=dict(env=env,dataset=d,horizon=h,arm=name)
        products["agreement"].append(dict(**key,**compare(parts)))
        for p,q in (("wide","low"),("fine","wide"),("fine","low")):
            a,b=parts[p],parts[q]
            x,y=a["gain"],b["gain"]
            have=a["valid"]&b["valid"]
            products["solver"].append(dict(**key,left=p,right=q,gain_pp=complete_mean(x-y),
                cost_change=complete_mean(a["cost"]-b["cost"]),zero_change=complete_mean(a["zero"]-b["zero"]),
                switched=float((have&((x<0)!=(y<0))).mean()),missing=float((~have).mean())))


def summarize(folder):
    products={k:[] for k in GROUPS}
    cross={}
    jobs=attempts=periods=advances=0
    checks=dict(commands=0,fractions=0,continuations=0)
    for r in export.records(folder):
        process(r,products,cross)
        jobs+=1
        attempts+=len(r["earlier_attempts"])
        periods+=r["metrics"]["periods"]
        advances+=r["metrics"]["solver_branches"]
        for name in checks:
            checks[name]+=r["verified"][name]
    require(jobs==192 and len(cross)==len(s.source.TASKS)*len(DATA)*len(s.ENDS)*len(s.ARMS),
            "Missing matched assignments")
    across(cross,products)
    base=jobs*len(s.ENDS)
    expected=dict(policy=base*len(s.LABELS),stage=base*len(s.ARMS),future=base*len(s.FULL),
                  paired=base*len(PAIRS),agreement=len(cross),solver=3*len(cross))
    for k,labels in GROUPS.items():
        data=products[k]
        require(len(data)==expected[k],"Incomplete "+k)
        metrics=[name for name in data[0] if name not in {*labels,"dataset","other"}]
        estimates=aggregate(data,labels,DATA,metrics)
        write_csv(folder/(k+"_blocks.csv"),data)
        write_csv(folder/(k+".csv"),estimates)
        print(k,len(data),len(estimates),flush=True)
    note=dict(jobs=jobs,blocks_per_task=len(DATA),reused_starts=len(DATA)*len(s.source.TASKS)*s.N,
              periods=periods,solver_advances=advances,verified=checks,new_tests=0,
              earlier_attempts=attempts,bootstrap_seed=DEFAULT_SEED,bootstrap_draws=BOOTSTRAP)
    (folder/"validation.json").write_bytes((json.dumps(note,indent=2)+"\n").encode())
    print(note)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=export.DEST)
    summarize(parser.parse_args().out)
