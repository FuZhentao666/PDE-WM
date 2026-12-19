"""Audit the external stream sensitivity separately from the registered analysis."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from pde_wm.wave10_batch_stats import estimate
from pde_wm.wave10.study import write_csv,read_gz,write_gz
from scripts import check_wave10_streams as rules, replay_wave10_cg_epochs as driver
from scripts import summarize_wave10_cg_blocks as old, wave10_stream_jobs as jobs
from scripts.wave10_stream_jobs import digest,require

REVISION="58073c302a2b4b12e343dbdc664922eb5ed60aa5"
FIELDS=("cost","gain","adverse","common","physical","numerical","latent","failure",
        "worst10","cvar10","invalid")
CUTOFF=26


def read_csv(path):
    with path.open(encoding="utf8",newline="") as file:
        return list(csv.DictReader(file))


def registry():
    plan=driver.plan(old.ex)
    pin=jobs.configuration(driver.__file__,rules.__file__,REVISION,driver.ORIGIN,plan)
    return plan,pin


def collect(folder,private=None):
    plan,pin=registry()
    if private is None:
        archive=read_gz(folder/"rerun.json.gz")
    else:
        require(jobs.read(private/"plan.json")==dict(pin=pin,tasks=plan),"Different stream schedule")
        items={}
        for s in plan:
            jobdir=private/"jobs"/s["id"]
            result=jobs.read(jobdir/"result.json")
            attempts=[]
            for root in sorted(jobdir.glob("attempt_*")):
                start=jobs.read(root/"pid.json")["utc"]
                outcome=jobs.read(root/"exit.json")
                attempts.append(dict(start=start,end=outcome["utc"],exit=outcome["code"]))
            items[s["id"]]=dict(result=result,attempts=attempts)
        archive=dict(pin=pin,items=items)
    require(archive["pin"]==pin and set(archive["items"])=={s["id"] for s in plan},"Incomplete rerun")
    return archive,plan


def checked(archive,plan):
    data={}
    ledger=[]
    for s in plan:
        row=archive["items"][s["id"]]
        r=row["result"]
        c=s["configuration"]
        driver.verify(r,s,archive["pin"])
        attempts=row["attempts"]
        require(attempts and attempts[-1]["exit"]==0 and all(a["exit"]!=0 for a in attempts[:-1]),"Wrong execution order")
        v=r["data"]
        stamp=r["receipt"]
        if c["stage"]=="train":
            path=v["validation"]
            f=v["payload"]["training"]
            require([u["epoch"] for u in path]==list(range(0,61,5)) and
                    all(math.isfinite(u["val_loss"]) for u in path) and
                    min(path,key=lambda u:u["val_loss"])["epoch"]==f["best_epoch"] and
                    min(u["val_loss"] for u in path)==f["best_val_loss"],"Changed validation decision")
        else:
            parent=archive["items"][s["fit"]]["result"]["data"]
            require(parent["state"]==v["state"] and parent["approval"]==v["approval"] and
                    parent["plan"]==v["plan"],"Unpaired revised checkpoint")
        data[v["parent"]]=v
        ledger.append(dict(experiment_id=s["id"],parent=v["parent"],fit=v["fit"],git_commit=REVISION,
                    original_revision=driver.ORIGIN,environment=c["env"],dataset_seed=c["ds"],
                    training_seed=c["seed"],method=c["method"],arm=c.get("arm"),stage=c["stage"],
                    evaluation_seed=v["payload"].get("evaluation_seed"),device="cpu",checkpoint=v["state"],
                    status="complete",started=stamp["started"],finished=stamp["finished"],runtime=stamp["seconds"],
                    retries=len(attempts)-1,metrics=stamp["metrics"],assignment=stamp["parameters"],
                    epoch_schedule=v["plan"],artifact_path="rerun.json.gz/items/"+s["id"]))
    require(len(data)==216 and Counter(r["stage"] for r in ledger)=={"train":96,"eval":120},"Missing jobs")
    return data,ledger


def fit_pair(c,left,right):
    """Compare validation choices under the original and revised epoch streams."""
    keys=("env","method","seed","dataset_seed","epochs","batch_size","precision","anchor_id","split_id")
    require(all(left[k]==right[k] for k in keys) and left["epochs"]==60 and
            left["dataset_seed"]==c["ds"] and left["seed"]==c["seed"],"Validation data changed")
    for info in (left,right):
        require(info["best_epoch"] in range(0,61,5) and math.isfinite(info["best_val_loss"])
                and info["best_val_loss"]>0,"Invalid validation optimum")
    a,b=left["best_val_loss"],right["best_val_loss"]
    return dict(env=c["env"],dataset=c["ds"],label=c["seed"],method=c["method"],
                original_epoch=left["best_epoch"],revised_epoch=right["best_epoch"],
                original_loss=a,revised_loss=b,relative_change=100*(b/a-1))


def original(folder,records,cache,fits):
    """Recover the parent execution before assigning either member of a pair."""
    found=set()
    for row in old.records(folder):
        c=row["configuration"]
        ident=c["experiment_id"]
        if c["stage"]=="prepare":
            cache[c["env"],c["ds"]]=row["data"]["protocol_info"]
        if ident in records:
            v=records[ident]
            require(v["parent_metrics"]==row["metrics"]["canonical_sha256"] and v["payload"]["task"]==c and
                    v["approval"]==digest(cache[c["env"],c["ds"]]),"Different input certificate or parent")
            if c["stage"]=="train":
                fits.append(fit_pair(c,row["data"]["training"],v["payload"]["training"]))
            found.add(ident)
        yield row
    require(found==set(records),"Unrecorded parent")


def revised(group,bank,records,protocol):
    e,d=group
    t=dict(old.ex.BLOCKS)[d]
    if t not in rules.LABELS:
        return bank
    fit={}
    new=bank.copy()
    designs={32:bank["ph"]["measurement_id"]}
    zero={}
    old.validate_path(bank["ph"]["task"],bank["ph"],zero)
    for arm in driver.ARMS:
        c=bank[arm]["task"]
        row=records[c["experiment_id"]]
        parent=records[row["fit"].removeprefix("epoch_")]["payload"]
        model=c["method"]
        require(parent["task"]["method"]==model and parent["task"]["env"]==e and
                parent["task"]["ds"]==d and parent["task"]["seed"]==t,"Wrong revised fit")
        fit["train",model,t]=old.fit(parent["task"],parent,protocol)
        new[arm]=row["payload"]
        old.validate_model(c,new[arm],protocol,fit,designs)
        old.validate_path(c,new[arm],zero)
    return new


def panels(bank,h,objective):
    x={a:old.result(v,h,objective,a) for a,v in bank.items()}
    x["zero"]=old.result(bank["linear"],h,objective,"zero")
    return x


def metrics(a,b):
    require(np.array_equal(a["zero"],b["zero"],equal_nan=True),"Different zero cost")
    out={}
    for k in FIELDS:
        x,y=a["metrics"][k],b["metrics"][k]
        out["original_"+k]=x
        out["revised_"+k]=y
        out["change_"+k]=y-x if x is not None and y is not None else None
    for flag in ("failure","common","adverse"):
        out[flag+"_gained"]=int((~a[flag]&b[flag]).sum())
        out[flag+"_lost"]=int((a[flag]&~b[flag]).sum())
    return out


def vote_pairs(x,y,reference):
    out=[]
    for a,b in zip(x,y,strict=True):
        keys=("env","dataset","label","first","second")
        require(all(a[k]==b[k] for k in keys),"Unpaired direction")
        pub=reference.pop((a["env"],a["dataset"],a["first"],a["second"]))
        for k in ("label","alarms","expanded_alarms","win","expanded_win"):
            require(int(pub[k])==a[k],"Published decision changed")
        require((a["gain_pp"] is None and pub["gain_pp"]=="") or
                (a["gain_pp"] is not None and pub["gain_pp"]!="" and math.isclose(a["gain_pp"],float(pub["gain_pp"]),abs_tol=1.e-10,
                                                     rel_tol=1.e-10)),"Published gain changed")
        affected=(a["first"] in driver.ARMS or a["second"] in driver.ARMS) and a["label"] in rules.LABELS
        require(affected or a==b,"Changed a vote outside scope")
        out.append(dict(**{k:a[k] for k in keys},exposed=int(affected),
                        **{"original_"+k:v for k,v in a.items() if k not in keys},
                        **{"revised_"+k:v for k,v in b.items() if k not in keys}))
    return out


def decisions(votes,bounds):
    limits={(r["env"],r["first"],r["second"]):r for r in bounds if r["scope"]=="any"}
    groups=defaultdict(list)
    for r in votes:
        groups[r["env"],r["first"],r["second"]].append(r)
    require(set(groups)==set(limits) and len(groups)==54,"Incomplete directions")
    results=[]
    for k,group in sorted(groups.items()):
        require(len(group)==32 and {(r["dataset"],r["label"]) for r in group}==set(old.ex.BLOCKS),
                "Missing or repeated blocks")
        x,y=(sum(r[v+"_win"] for r in group) for v in ("original","revised"))
        plus=sum(r["revised_win"]>r["original_win"] for r in group)
        minus=sum(r["revised_win"]<r["original_win"] for r in group)
        a=limits[k]
        require(y==x+plus-minus and x==int(a["original"]) and int(a["low"])<=y<=int(a["high"]),
                "Incompatible vote change")
        results.append(dict(env=k[0],first=k[1],second=k[2],original=x,revised=y,gained=plus,lost=minus,
                            low=int(a["low"]),high=int(a["high"]),threshold_changed=int((x>=CUTOFF)!=(y>=CUTOFF)),
                            original_expanded=sum(r["original_expanded_win"] for r in group),
                            revised_expanded=sum(r["revised_expanded_win"] for r in group)))
    return results


def aggregate(rows,draws=20000):
    groups=defaultdict(dict)
    for r in rows:
        key=(r["env"],r["arm"],r["horizon"],r["objective"])
        require(r["label"] not in groups[key],"Repeated policy")
        groups[key][r["label"]]=r
    out=[]
    for (e,a,h,o),data in sorted(groups.items()):
        require(set(data)=={t for _,t in old.ex.BLOCKS},"Incomplete policy")
        for scope,labels in (("affected",rules.LABELS),("all",tuple(t for _,t in old.ex.BLOCKS))):
            for k in FIELDS:
                r=dict(env=e,arm=a,horizon=h,objective=o,scope=scope,metric=k,blocks=len(labels))
                for side in ("original","revised","change"):
                    stat=estimate([data[t][side+"_"+k] for t in labels],B=draws)
                    r[side]=stat["mean"]
                    r[side+"_missing"]=stat["missing_blocks"]
                    r[side+"_low"]=stat["ci_low"]
                    r[side+"_high"]=stat["ci_high"]
                out.append(r)
    return out


def calculate(a,records):
    source=a/"cg_blocks"
    targets={(r["env"],int(r["dataset"]),r["first"],r["second"]):r
             for r in read_csv(source/"events.csv")}
    cache={}
    controls,votes,fits=[],[],[]
    for group,bank,_ in old.batches(original(source,records,cache,fits)):
        e,d=group
        t=dict(old.ex.BLOCKS)[d]
        after=revised(group,bank,records,cache[group])
        for h in (20,100):
            for policy in ("project","native"):
                left,right=[panels(g,h,policy) for g in (bank,after)]
                for arm in driver.ARMS:
                    stats=metrics(left[arm],right[arm])
                    controls.append(dict(env=e,arm=arm,dataset=d,label=t,horizon=h,objective=policy,
                                         exposed=int(t in rules.LABELS),**stats))
                if h==100 and policy=="project":
                    votes.extend(vote_pairs(old.events(e,d,t,left),old.events(e,d,t,right),targets))
    require(len(controls)==1920 and len(votes)==1728 and not targets,"Missing control results")
    summary=decisions(votes,read_csv(a/"streams/exposed_votes.csv"))
    policy=aggregate(controls)
    require(len(policy)==120*len(FIELDS),"Missing sensitivity contrasts")
    require(len(fits)==len({(r["env"],r["dataset"],r["method"]) for r in fits})==96,"Missing fit comparison")
    return dict(events=votes,decisions=summary,by_block=controls,paired=policy,validation=fits)


def report(results,out,private=None):
    archive,plan=collect(out,private)
    records,ledger=checked(archive,plan)
    tables=calculate(results/"wave10_archive",records)
    changes=tables["decisions"]
    meta=dict(**archive["pin"],study="CG training stream sensitivity",records=digest(archive),
              workers_seconds=math.fsum(r["runtime"] for r in ledger),jobs=len(ledger),train=96,eval=120,
              retries=sum(x["retries"] for x in ledger),changed_labels=list(rules.LABELS),
              original_threshold=CUTOFF,original=sum(r["original"]>=CUTOFF for r in changes),
              revised=sum(r["revised"]>=CUTOFF for r in changes),changed=sum(r["threshold_changed"] for r in changes),
              gained=sum(r["gained"] for r in changes),lost=sum(r["lost"] for r in changes),
              draws=20000,seed=20261217,arms=driver.ARMS,original_votes=1728,added_tests=0)
    require(meta["original"]==17,"Original ControlGym analysis changed")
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
    report(args.results,args.out or args.results/"wave10_archive/cg_epochs",args.private)
