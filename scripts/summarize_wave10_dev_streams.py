"""Recompute the Turb development stream checks, paired by physical start."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10.recipes import recipe
from pde_wm.wave10.records import read_records, timed_flag
from pde_wm.wave10.statistics import DEFAULT_B,DEFAULT_SEED,_counts,_gain,_tail
from pde_wm.wave10.study import write_csv,read_gz,write_gz
from scripts import check_wave10_streams as rules, replay_wave10_dev_streams as driver
from scripts import wave10_stream_jobs as jobs
from scripts.wave10_stream_jobs import digest,require


REVISION="b98f51f57fd735d57c3f6e7b68cef286de9b2b1d"
PREFLIGHT="28055d99b9cb3ff7b8531a371e9ec36e8edcad86216ec435a2795b0fd2c0735e"
RULES=rules.RULES
SCALES=rules.SCALES


def registry():
    plan=driver.plan(recipe)
    pin=jobs.configuration(driver.__file__,rules.__file__,REVISION,rules.DEV,plan)
    return plan,pin


def collect(folder,private=None):
    tasks,pin=registry()
    if private is None:
        archive=read_gz(folder/"rerun.json.gz")
    else:
        inputs=jobs.read(private/"inputs.json")
        require(jobs.read(private/"plan.json")==dict(pin=pin,tasks=tasks,inputs=digest(inputs)),
                "Different training jobs")
        items={}
        for i,s in enumerate(tasks):
            jobdir=private/"jobs"/s["id"]
            require(jobs.read(jobdir/"assignment.json")==dict(spec=s,pin=pin,index=i),"Wrong assignment")
            result=jobs.read(jobdir/"result.json")
            attempts=[]
            for root in sorted(jobdir.glob("attempt_*")):
                start=jobs.read(root/"pid.json")
                outcome=jobs.read(root/"exit.json")
                attempts.append(dict(start=start["utc"],card=start["device"],end=outcome["utc"],exit=outcome["code"]))
            items[s["id"]]=dict(result=result,attempts=attempts)
        archive=dict(pin=pin,items=items,inputs=inputs)
    require(archive["pin"]==pin and set(archive["items"])=={s["id"] for s in tasks},"Incomplete correction")
    require(digest(archive["inputs"])==PREFLIGHT,"Wrong input digests")
    driver.check_batches(archive["inputs"]["streams"])
    return archive,tasks


def arm(t,scale):
    return f"{t['objective']}_{t['coverage']}_{scale}_history"


def original(results,tasks,registry):
    ids={t[key]["experiment_id"] for t in tasks for key in ("train","panel")}
    records={r["experiment_id"]:r for r in read_records(results,("procedures","dev_turb"))
             if r["experiment_id"] in ids}
    require(len(records)==len(ids)==16,"Missing parent")
    data={}
    zeros=set()
    for s in tasks[:8]:
        t,c=s["train"],s["panel"]
        i=t["experiment_id"]
        j=c["experiment_id"]
        for cfg in (t,c):
            r=records[cfg["experiment_id"]]
            require(r["status"]=="complete" and r["configuration"]==cfg and r["git_commit"]==rules.DEV and
                    r["source_sha256"]==rules.SRC,"Development assignment changed")
        fit=records[i]["metrics"]
        test=records[j]["metrics"]
        zero=test["rows"]["zero"]
        parent=dict(train=digest(fit),panel_id=j,input_id=test["input_id"],zero_id=test["zero_id"],
                    pair_id=zero["pair_id"])
        init=None if t["coverage"]=="scratch8" else registry["warm"][t["objective"]]
        require(parent==registry["parents"][i] and fit["warm_id"]==init and
                fit["anchor_id"]==registry["anchor"] and fit["stream_id"]==registry["training"] and
                fit["final"]["step"]==256 and set(test["observer"])=={arm(t,x) for x in SCALES} and
                all(a["state_id"]==fit["state_id"] for a in test["observer"].values()),"Different parent or inputs")
        zeros.add(digest(zero))
        data[i]=dict(training=fit,metrics=test)
    require(len(zeros)==1,"Different untreated trajectories")
    return data


def align(s,info,inputs,ref):
    c=s["train"]
    t=info["training"]
    m=info["metrics"]
    old=ref["metrics"]
    require(info["training_stream"]==digest(inputs["streams"][s["rule"]]) and info["calls"]>=32 and
            all(t[k]==ref["training"][k] for k in ("hardware","anchor_id","warm_id","stream_id","episode_len")),
            "Training identifiers differ")
    require(all(m[k]==old[k] for k in ("device_name","evaluation_seed","input_id","zero_id")) and
            info["pair_id"]==old["rows"]["zero"]["pair_id"] and m["rows"]["zero"]==old["rows"]["zero"] and
            set(m["rows"])==set(old["rows"]) and set(m["observer"])=={arm(c,x) for x in SCALES},
            "Different paired inputs")
    for k,r in m["rows"].items():
        require(all(r[f]==old["rows"][k][f] for f in ("input_id","evaluation_seed","pair_id","offset",
                                                       "n","horizon","period","pde_dt","pde_substeps")),
                "Unmatched rollout")


def checked(results,archive,tasks):
    ref=original(results,tasks,archive["inputs"])
    paired={i:{"original":x["metrics"]} for i,x in ref.items()}
    ledger=[]
    for s in tasks:
        row=archive["items"][s["id"]]
        r=row["result"]
        t=s["train"]
        i=t["experiment_id"]
        driver.verify(r,s,archive["pin"])
        attempts=row["attempts"]
        require(attempts and attempts[-1]["exit"]==0 and all(a["exit"]!=0 for a in attempts[:-1]),
                "Wrong execution order")
        v=r["data"]
        stamp=r["receipt"]
        align(s,v,archive["inputs"],ref[i])
        paired[i][s["rule"]]=v["metrics"]
        ledger.append(dict(experiment_id=s["id"],rule=s["rule"],objective=t["objective"],coverage=t["coverage"],
                    parent_fit=v["parent_train"],parent_panel=v["parent_panel"],git_commit=REVISION,
                    original_revision=rules.DEV,environment=t["env"],dataset_seed=t["ds"],training_seed=t["seed"],
                    evaluation_seed=v["metrics"]["evaluation_seed"],device=v["training"]["hardware"],
                    card=attempts[-1]["card"],checkpoint=v["training"]["state_id"],inputs=v["training_stream"],
                    calls=v["calls"],status="complete",started=stamp["started"],finished=stamp["finished"],
                    runtime=stamp["seconds"],retries=len(attempts)-1,metrics=stamp["metrics"],
                    assignment=stamp["parameters"],artifact_path="rerun.json.gz/items/"+s["id"]))
    require(len(ledger)==16 and len(paired)==8 and all(set(c)==set(RULES) for c in paired.values()),"Partial panel")
    return paired,ledger


def alarm_times(row):
    times={}
    for name in driver.EVENTS:
        x=np.asarray(row[name])
        require(x.shape==(32,) and x.dtype.kind=="i" and ((x==-1)|((x>0)&(x<=500))).all(),"Bad alarm times")
        times[name]=x
    stack=np.stack(list(times.values()))
    first=np.where(stack>0,stack,501).min(axis=0)
    times["first_any"]=np.where(first>500,-1,first)
    return times


def starts(B):
    """Use the trajectory draws of the main crossed bootstrap with singleton higher levels."""
    rng=np.random.default_rng(np.random.SeedSequence(DEFAULT_SEED).spawn(3)[2])
    ix=rng.integers(32,size=(B,32))
    return ix,_counts(ix,32)/32


def samples(row,zero,h,draws):
    ix,weights=draws
    totals=row["by_horizon"][str(h)]
    require(totals["zero_cost"]==zero["by_horizon"][str(h)]["raw_cost"],"Mismatched untreated cost")
    c,z=(np.asarray(totals[k],float) for k in ("raw_cost","zero_cost"))
    require(c.shape==z.shape==(32,),"Changed evaluation batch")
    g=_gain(c,z)
    times=alarm_times(row)
    bad=~np.isfinite(g)
    linear=dict(cost=c,zero_cost=z,gain=g,invalid=bad,adverse=(g<0)|bad,
                physical=timed_flag(times["first_physical"],h),latent=timed_flag(times["first_latent"],h),
                nonfinite=timed_flag(times["first_nonfinite"],h),alarm=timed_flag(times["first_any"],h))
    linear["failure"]=bad|linear["alarm"]
    table={}
    for name,x in linear.items():
        if np.isfinite(x).all():
            table[name]=(float(x.mean()),np.einsum("ij,j->i",weights,x,dtype=np.float64))
        else:
            table[name]=None
    if not bad.any():
        point=_tail(g[None])
        resampled=_tail(g[None],ix)
        for name,y,v in zip(("worst10","cvar10"),point,resampled,strict=True):
            table[name]=(float(y[0]),v[:,0])
    else:
        table["worst10"]=table["cvar10"]=None
    return table,linear


def paired(a,b):
    if a is None or b is None:
        return None
    return a[0]-b[0],a[1]-b[1]


def describe(value):
    if value is None:
        return dict(estimate=None,low=None,high=None)
    y,draws=value
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(estimate=float(y),low=float(lo),high=float(hi))


def calculate(data,tasks,draws=DEFAULT_B):
    index=starts(draws)
    endpoints,changes,times,counts=[],[],[],[]
    for s in tasks[:8]:
        c=s["train"]
        evaluations=data[c["experiment_id"]]
        zero=evaluations["original"]["rows"]["zero"]
        for scale in SCALES:
            key=dict(objective=c["objective"],coverage=c["coverage"],scale=scale)
            rows={rule:evaluations[rule]["rows"][arm(c,scale)] for rule in RULES}
            for rule,r in rows.items():
                for j,values in enumerate(zip(*alarm_times(r).values(),strict=True)):
                    times.append(dict(**key,rule=rule,start=j,**{event:int(x) for event,x in zip(
                        (*driver.EVENTS,"first_any"),values,strict=True)},first_module=r["first_module"][j]))
            for h in map(int,driver.PREFIX):
                original,reference=None,None
                for rule,r in rows.items():
                    row=dict(**key,horizon=h,rule=rule)
                    stats,raw=samples(r,zero,h,index)
                    for name,value in stats.items():
                        endpoints.append(dict(**row,metric=name,**describe(value)))
                        if original is not None:
                            changes.append(dict(**row,metric=name,**describe(paired(value,original[name]))))
                    if original is None:
                        original,reference=stats,raw
                    else:
                        for name in ("adverse","invalid","physical","latent","nonfinite","alarm","failure"):
                            x,y=reference[name],raw[name]
                            counts.append(dict(**row,metric=name,original=int(x.sum()),revised=int(y.sum()),
                                               new=int((~x&y).sum()),resolved=int((x&~y).sum())))
    require((len(endpoints),len(changes),len(times),len(counts))==(5760,3840,3072,2240),
            "Missing development contrasts")
    return dict(endpoints=endpoints,changes=changes,first_events=times,discordance=counts)


def report(results,out,private=None):
    archive,tasks=collect(out,private)
    data,ledger=checked(results,archive,tasks)
    tables=calculate(data,tasks)
    meta=dict(**archive["pin"],study="Turb pilot sensitivity to training generator reuse",
              records=digest(archive),inputs=digest(archive["inputs"]),jobs=len(ledger),original=8,
              workers_seconds=math.fsum(r["runtime"] for r in ledger),retries=sum(x["retries"] for x in ledger),
              draws=DEFAULT_B,seed=DEFAULT_SEED,starts=32,methods=8,scales=SCALES,rules=RULES,
              direction="revised minus original",blocks=1,added_tests=0)
    out.mkdir(parents=True,exist_ok=True)
    if private is not None:
        path=out/"rerun.json.gz"
        require(not path.exists(),"Archive already exists")
        write_gz(path,archive)
    for name,rows in {**tables,"ledger":ledger}.items():
        write_csv(out/(name+".csv"),rows)
    (out/"summary.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="ascii",newline="\n")
    print(json.dumps(meta,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--private",type=Path,help="Only at first export")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    report(args.results,args.out or args.results/"wave10_archive/dev_streams",args.private)
