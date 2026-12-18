#!/usr/bin/env python3
"""Independent batch sign tests and paired summaries for the frozen secondary experiment."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10 import internal_study as plan, replication as rep
from pde_wm.wave10.locked_evidence import require,get_rows,OUTCOME
from pde_wm.wave10.records import Group,same
from scripts.wave10_replication_effects import block_effects,summarize_measures
from pde_wm.wave10.study import write_csv,write_gz,digest


def register(e,rows):
    """One data seed and one independently assigned training label belong together."""
    s=plan.MAIN[e]
    names={
        ("default","contrast","extended",s,"history"):"contrast",
        ("default","state","extended",s,"history"):"state",
        ("default","direct","extended",s,"history"):"direct",
        ("default","fir","extended",s,"history"):"fir",
    }
    if e!="ks":
        names.update({
            ("default","contrast","extended",s,"forcing_span"):"projected",
            ("default","contrast","extended",s,"matched_norm"):"norm",
            ("default","direct","extended",s,"forcing_span"):"direct_projected",
            ("default","fir","extended",s,"forcing_span"):"fir_projected",
            ("default","direct","extended",.5,"history"):"direct_half",
            ("task_grid","direct","extended",.5,"history"):"task_half",
            ("task_grid","direct","forcing",.5,"forcing_span"):"task_recurrent",
        })
        for g,tag in [("default","default"),("cosine_grid","cos"),("sine_grid","sin"),("task_grid","task")]:
            names[g,"load_filter","forcing",1.,"forcing_span"]=tag+"_load"
        for key in plan.NULLS:
            names["default","contrast","extended",s,key]=key
    selected={}
    seen_input,seen_zero,seen_coord=set(),set(),{}
    lag=None
    for r in rows:
        c,m=r["configuration"],r["metrics"]
        if c["kind"] not in OUTCOME:
            continue
        require(c["horizon"]==500 and c["n"]==plan.N and c["device"]=="cuda","Incorrect replication scope")
        seen_input.add(m["input_id"])
        seen_zero.add(m["zero_id"])
        if c["kind"]=="switch":
            require(lag is None,"Duplicate withdrawal")
            lag=m["immediate"]
            for cut,value in m["rows"].items():
                selected["cut"+cut]=value
        elif c["kind"]=="panel":
            grid=c.get("sensors","default")
            require(seen_coord.setdefault(grid,m["coordinate_id"])==m["coordinate_id"],"Mixed coordinates")
            if "zero" not in selected:
                selected["zero"]=m["rows"]["zero"]
            require(selected["zero"]["by_horizon"]==m["rows"]["zero"]["by_horizon"],"Changed untreated path")
            for spec in c["arms"]:
                name=names[(grid,*spec)]
                require(name not in selected,"Repeated assigned replication")
                arm="_".join(map(str,spec))
                selected[name]=m["rows"][arm]
    require(len(seen_input)==len(seen_zero)==1 and len(set(seen_coord.values()))==len(seen_coord),
            "Each array must differ only in the declared sensor design and its refit")
    require(set(names.values()).issubset(selected) and lag is not None,"Incomplete replication")
    return selected,lag


def audit_vector(row,cut=500):
    bad=np.zeros(row["n"],dtype=bool)
    for name in ("first_physical","first_latent","first_nonfinite"):
        if row.get(name) is not None:
            t=np.asarray(row[name])
            bad |= (t>0)&(t<=cut)
    return bad


def outcome(selected,lag,d):
    panels={}
    seed=dict(rep.BLOCKS)[d]
    for name,row in selected.items():
        g=Group()
        t=42 if name in ("zero","fir","fir_projected","cut0") or name.endswith("_load") else seed
        g.add(d,t,row,name)
        p=g.horizon(500,plan.N)
        panels[name]=p
    base=panels["zero"]
    require(all(same(p.J0,base.J0) for p in panels.values()),"Different untreated denominators")
    require(same(base.J,base.J0),"Zero policy differs from the untreated simulation")
    return panels


def criteria(e,panels,selected,lag):
    # A win is a property of an entire batch, including every single failure.
    gains={k:p.gain[0,0] for k,p in panels.items()}
    invalid={k:(~np.isfinite(gains[k])|audit_vector(selected[k])) for k in gains}
    for cut in ("50","250"):
        invalid["cut"+cut] |= audit_vector(selected["contrast"],int(cut))
    if e!="ks":
        gains["random_mean"]=np.mean([gains[k] for k in plan.NULLS],axis=0)
        invalid["random_mean"]=np.any([invalid[k] for k in plan.NULLS],axis=0)
    j0=panels["zero"].J0[0,0]
    def mean(x):
        return float(np.mean(x)) if np.isfinite(x).all() else None
    out=[]
    for left,right in rep.endpoints(e):
        first,second=None,None
        if left=="reversal":
            immediate=np.asarray(selected["contrast"]["audit"]["saving"],float)
            valid=np.isfinite(immediate)&np.isfinite(gains["contrast"])
            bad=invalid["zero"]|invalid["contrast"]|~valid
            first=float(np.mean((immediate>0)&(gains["contrast"]<0))) if valid.all() else None
            success=first is not None and first>.5
        elif left=="withdrawal" and right=="early":
            a=selected["cut50"]["by_horizon"]["50"]
            z=np.asarray(a["zero_cost"],float)
            c=np.asarray(a["raw_cost"],float)
            with np.errstate(divide="ignore",invalid="ignore"):
                short=100.*(z-c)/z
            bad=invalid["zero"]|invalid["cut50"]|~np.isfinite(short)|(z<=0)
            first,second=mean(short),mean(gains["cut50"])
            success=first is not None and second is not None and first>0 and second<0
        elif left=="withdrawal" and right=="middle":
            with np.errstate(divide="ignore",invalid="ignore"):
                prior=100.*np.asarray([lag[k] for k in ("100","200","250")],float).sum(0)/j0
            diff=gains["cut250"]-gains["cut50"]
            bad=invalid["zero"]|invalid["cut50"]|invalid["cut250"]|~np.isfinite(prior)
            first,second=mean(prior),mean(diff)
            success=first is not None and second is not None and first>0 and second<0
        else:
            diff=gains[left]-gains[right]
            bad=invalid["zero"]|invalid[left]|invalid[right]|~np.isfinite(diff)
            first=mean(diff)
            success=first is not None and first>0
        out.append(dict(environment=e,left=left,right=right,first=first,second=second,
                        failed_starts=int(bad.sum()),win=int(success and not bad.any())))
    return out


def test_rows(rows):
    all_tests=[]
    for e in plan.ENVS:
        for a,b in rep.endpoints(e):
            block=[v for v in rows if (v["environment"],v["left"],v["right"])==(e,a,b)]
            require([(v["dataset"],v["training_label"]) for v in block]==list(rep.BLOCKS),
                    "Independent block identities missing or changed")
            wins=sum(v["win"] for v in block)
            n=len(rep.BLOCKS)
            p=rep.binom_tail(wins,n)
            adj=min(1.,rep.FAMILY*p)
            all_tests.append(dict(environment=e,left=a,right=b,n=n,wins=wins,win_rate=wins/n,
                             with_failed_starts=sum(v["failed_starts"]>0 for v in block),
                             exact_p=p,bonferroni_p=adj,lower_simultaneous=rep.lower_bound(wins,n),
                             passes=int(adj<=rep.ALPHA)))
    require(len(all_tests)==rep.FAMILY,"Unexpected testing family")
    return all_tests


def summarize(raw,derived=None):
    by_block=defaultdict(list)
    for r in raw.values():
        c=r["configuration"]
        by_block[c["env"],c["ds"]].append(r)
    samples,tests=[],[]
    for e in plan.ENVS:
        for d,t in rep.BLOCKS:
            selected,lag=register(e,by_block[e,d])
            panels=outcome(selected,lag,d)
            for name,p in panels.items():
                g=p.gain[0,0]
                failure=~np.isfinite(g)|audit_vector(selected[name])
                samples.append(dict(environment=e,dataset=d,assigned_training=t,arm=name,
                                    training=p.seeds[0],n=len(g),cost=float(p.J.mean()) if np.isfinite(p.J).all() else None,
                                    zero=float(p.J0.mean()) if np.isfinite(p.J0).all() else None,
                                    gain=float(g.mean()) if np.isfinite(g).all() else None,
                                    invalid=int((~np.isfinite(g)).sum()),failure=int(failure.sum()),
                                    physical=int(p.physical.sum()),numerical=int(p.numerical.sum()),
                                    latent=int(p.latent.sum()) if p.latent is not None else None,
                                    adverse_rate=float(((g<0)|~np.isfinite(g)).mean())))
            scored=criteria(e,panels,selected,lag)
            if derived is not None:
                index={(r["left"],r["right"]):r for r in scored}
                derived.append(block_effects(e,d,t,panels,selected,lag,index))
            tests.extend(dict(dataset=d,training_label=t,**r) for r in scored)
    return samples,tests,test_rows(tests)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path)
    ap.add_argument("--pins",type=Path)
    args=ap.parse_args()
    trial=args.results/"wave10_archive"
    pins=json.loads((args.pins or trial/"planning"/"source_lock.json").read_text(encoding="utf-8"))
    raw,info,banks=get_rows(args.results,"replica",pins)
    from pde_wm.wave10.holdout import verify_independence
    stems=[f"confirm_{e}_{d}_inputs" for e in plan.ENVS for d in plan.DATA_SEEDS]
    from pde_wm.wave10.records import read_records
    earlier=[r["metrics"] for r in read_records(args.results,stems) if r["configuration"]["kind"]=="generate"]
    require(len(earlier)==15,"Incomplete crossed bank check")
    info["distinct_in_both"]=verify_independence([*earlier,*banks])
    derived=[]
    samples,rows,tests=summarize(raw,derived)
    out=args.out or trial/"replication"
    out.mkdir(parents=True,exist_ok=True)
    summarize_measures(out,derived,rows)
    write_csv(out/"per_arm.csv",samples)
    write_csv(out/"batch_events.csv",rows)
    write_csv(out/"sign_tests.csv",tests)
    write_gz(out/"audit.json.gz",dict(evidence=info,family=rep.FAMILY,tests=tests,events_sha256=digest(rows)))
    print("Complete independent blocks",len(rep.BLOCKS),"per task",len(tests),"endpoints")
    for r in tests:
        print(r["environment"],r["left"],r["right"],r["wins"],r["bonferroni_p"])


if __name__=="__main__":
    main()
