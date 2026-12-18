#!/usr/bin/env python3
"""Predeclared paired sensor and effort contrasts, with an isolated development report."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_phase as ph,wave10_parity as parity,wave10_decoder as decoder,wave10_moments as moments
from pde_wm.wave10 import replication as rep
from pde_wm.wave10.common import ident,tensor_id
from pde_wm.wave10.records import Group,timed_flag
from pde_wm.wave10.study import write_csv,digest
from pde_wm.wave10_batch_stats import aggregate,complete_mean,paired_metrics,path_metrics,BOOTSTRAP,DEFAULT_SEED
from scripts.export_wave10_phase import verify,read,require
from scripts.run_wave10_parity import validate_inputs

NAMES=("orientation","fixed_response","period_and_sign","reverse","phase_boundary","lag_boundary",
       "lag_quarter","nominal_zero","nominal_supervised","nominal_matched_supervised",
       "matched_nominal_supervised","nominal_larger_supervised","nominal_diagonal","nominal_isotropic",
       "nominal_unadjusted","equal_effort")
MOMENT_PAIRS=(("nominal","zero"),("nominal","supervised"),("nominal","match_supervised"),
              ("match_nominal","supervised"),("nominal","threehalf_supervised"),
              ("nominal","diagonal"),("nominal","isotropic"),("nominal","unadjusted"),
              ("yoke_nominal","yoke_supervised"))
HORIZONS=(20,50,100,200,500)
BLOCK_COLUMNS=("environment","split","kind","refine","jet","horizon")
ARM_COLS=("gain","cost","zero","state","effort","worst10","cvar10","adverse","invalid","failure",
          "physical","numerical","readout_alarm","readout_error","action_norm","nominal_saving")
DIFF_COLS=("gain_pp","savings","cost_change","win","strict_win_all","invalid","alarm_union",
           "adverse_change","failure_change","worst10_change","cvar10_change","worst10_delta","cvar10_delta")


def plan(c):
    jet=c.get("jet",0)
    if c["kind"]=="moments":
        return moments.cases(c["split"]=="development")
    if c["kind"]=="parity":
        return parity.layout(jet,c["split"]=="development")[1]
    if c["kind"]=="decoder":
        return list(decoder.MODES)
    return [ph.key(*a) for a in ph.policies(jet)]


def geometry_events(j):
    """A tuple (a,b) always requires mean gain(a) minus gain(b) > 0."""
    aligned=f"g{j}"
    return (
        ((aligned,"zero"),(aligned,f"g{4-j}")),
        ((aligned,"zero"),(aligned,"fixed_cross")),
        (("zero",f"g{j+8}"),("corrected_pi","zero"),("corrected_pi",f"g{j+8}"),(f"g{j+16}","zero")),
        ((aligned,"zero"),("zero","reverse")),
        ((f"g{j+2}","zero"),("zero",f"g{j+3}")),
        (("lag2","zero"),("zero","lag3")),
        (("lag0","zero"),("zero","lag4")),
    )


def comparisons(c):
    j=c.get("jet",0)
    active=plan(c)
    align=f"g{j}"
    pairs=[(k,"zero") for k in active if k!="zero"]
    if c["kind"]=="parity":
        pairs.extend(p for group in geometry_events(j) for p in group)
        pairs.extend((align,k) for k in (f"g{j+8}",f"g{j+16}","reverse","opposed","half","oracle","lag0"))
        pairs.extend([("corrected_pi",align),(f"g{j+2}",f"g{j+3}"),("lag2","lag3")])
    elif c["kind"]=="moments":
        pairs.extend(MOMENT_PAIRS)
        pairs.extend([("match_supervised","supervised"),("threehalf_supervised","supervised"),
                      ("match_nominal","nominal")])
        if c["split"]=="development":
            pairs.extend([("dir_nominal","supervised"),("dir_supervised","nominal"),
                          ("threehalf_nominal","threehalf_supervised")])
    elif c["kind"]=="decoder":
        pairs.extend((k,"inverse") for k in active if k not in ("inverse","zero"))
        pairs.extend([("wiener6","frozen"),("wiener6","wiener1"),("frozen","empirical1"),
                      ("frozen","empirical_raw6"),("adaptive","scale_eighth")])
    else:
        pairs.extend((f"{k}{j}",f"{k}{4-j}") for k in ("inverse","frozen","raw","lag"))
        pairs.extend([(f"inverse{j}",f"frozen{j}"),(f"inverse{j}",f"raw{j}"),(f"frozen{j}",f"lag{j}"),
                      (f"inverse{4-j}",f"shared{4-j}")])
    return list(dict.fromkeys(pairs))


def evaluate(rec,h):
    c=rec["configuration"]
    m=rec["metrics"]
    common=m["common"]
    out={}
    for arm,row in m["rows"].items():
        require(row["input_id"]==common["input_id"] and row["pair_id"]==ident(common)
                and row["evaluation_seed"]==m["evaluation_seed"],"Pair identity differs")
        group=Group()
        group.add(c["ds"],42,row,rec["experiment_id"])
        panel=group.horizon(h,c["n"])
        cost,untreated,state,effort=[a[0,0] for a in (panel.J,panel.J0,panel.field,panel.action)]
        bad=~np.isfinite(state)|~np.isfinite(effort)
        extra={}
        for key,name in (("readout_l2","readout_error"),("mean_norm","action_norm"),("nominal_saving","nominal_saving")):
            extra[name]=None
            if h==500 and key in row:
                vals=np.asarray(row[key],float)
                require(vals.shape==cost.shape,"Extra diagnostic has wrong shape")
                bad |= ~np.isfinite(vals)
                extra[name]=complete_mean(vals)
        readout=timed_flag(row["first_readout"],h)
        bad |= readout
        if h==500 and arm.startswith("yoke_"):
            missed=np.asarray(rec["trace_validation"]["unevaluable_by_start"],dtype=int)
            require(int(missed.sum())==m["yoke"]["unevaluable"],"Unbalanced effort audit")
            bad |= missed>0
        r=path_metrics(cost,untreated,state=state,effort=effort,physical=panel.physical[0,0],
                       numerical=panel.numerical[0,0],other=bad)
        r["metrics"].update(**extra,readout_alarm=float(readout.mean()))
        out[arm]=r
    require(all(np.array_equal(a["zero"],out["zero"]["cost"],equal_nan=True) for a in out.values()),
            "Inconsistent zero trajectory")
    return out


def event_scores(env,ds,p):
    """Compute the minimum margin, alarm union and signed block successes."""
    rows=[]
    require(set(p)=={0,4,"moments"},"Missing simultaneous intervention")
    require(np.array_equal(p[0]["zero"]["cost"],p[4]["zero"]["cost"],equal_nan=True),
            "Actuator shifts changed zero")
    for j in range(16):
        checks=([(a,*pair) for a in (0,4) for pair in geometry_events(a)[j]] if j<7 else
                [("moments",*MOMENT_PAIRS[j-7])])
        margins=[]
        alarm=np.zeros(256,dtype=bool)
        for q,a,b in checks:
            members=p[q]
            alarm |= members["zero"]["failure"]|members[a]["failure"]|members[b]["failure"]
            def gain(name):
                t=members[name]
                with np.errstate(invalid="ignore",divide="ignore"):
                    return np.where(t["zero"]>0,100.*(t["zero"]-t["cost"])/t["zero"],np.nan)
            with np.errstate(invalid="ignore"):
                margins.append(complete_mean(gain(a)-gain(b)))
        margin=min(margins) if None not in margins else None
        rows.append(dict(environment=env,dataset=ds,event=j+1,name=NAMES[j],failed_starts=int(alarm.sum()),
                         win=int(not alarm.any() and margin is not None and margin>0),
                         min_margin_pp=margin,margins_pp=json.dumps(margins,allow_nan=False)))
    return rows


def sign_tests(events):
    tests=[]
    for e in ph.TASKS:
        for j,name in enumerate(NAMES,1):
            rows=[r for r in events if r["environment"]==e and r["event"]==j]
            require(sorted(r["dataset"] for r in rows)==list(ph.BLOCKS),"Incomplete set of block assignments")
            wins=sum(r["win"] for r in rows)
            n=len(rows)
            p=rep.binom_tail(wins,n)
            tests.append(dict(environment=e,event=j,name=name,wins=wins,n=n,exact_p=p,bonferroni_p=min(1.,32*p),
                              sensitivity_85=min(1.,85*p),lower_simultaneous=rep.lower_bound(wins,n,32),
                              passes=int(32*p<=.05),blocks_with_failure=sum(r["failed_starts"]>0 for r in rows)))
    require(len(events)==32*32 and len(tests)==32,"Invalid family size")
    return tests


def anchor(m,c):
    source=m["source"]
    return source.get("state_id",source.get("frozen_id"))


def trial_key(config):
    return config.get("split","development"),config["env"],config["ds"],config["kind"],config.get("jet",0),config["refine"]


def evaluate_row(r,banks):
    c=r["configuration"]
    s,e,d,k,j,refine=trial_key(c)
    m=r["metrics"]
    core=m["common"]
    n=c["n"]
    expect=dict(env=e,ds=d,n=n,horizon=500,input_id=ident(m["inputs"]),device=c["device"],
                period=.1 if e=="turb" else .05,dt=(.0025 if e=="turb" else .01)/refine,
                substeps=(40 if e=="turb" else 5)*refine)
    require(all(core[field]==v for field,v in expect.items()),"Hardware condition or clock changed")
    require(all(len(m[key])==n for key in ["starts"]) and len(set(m["starts"]))==n,"Duplicate starts")
    require(anchor(m,c)==ph.FROZEN_IDS[e]==r["checkpoint"],"Mismatched development source")
    require(list(m["rows"])==plan(c),"Policy registry mismatch")
    if s=="independent":
        b=banks[f"{e}_{d}"]
        require(b["seed"]==m["evaluation_seed"] and b["starts"]==m["starts"] and b["inputs"]==m["inputs"],
                "Bad independent path")
    else:
        require(m["evaluation_seed"]==740000+d,"Unknown development schedule")
    if k=="parity":
        require(m["rows"]["reverse"]["action_sha256"]==m["replay"]["negated_source"]
                and m["rows"]["reverse"]["effort_sha256"]==m["rows"][f"g{j}"]["effort_sha256"]
                ==m["replay"]["exact_effort"] and r["trace_validation"]["verified_reverse_steps"]==n*500,
                "Bad control sign intervention")
    if k=="moments":
        receipt=r["trace_validation"]
        require(receipt["verified_yoke_steps"]+m["yoke"]["unevaluable"]==n*500 and
                all(x is None or x<=0 for x in receipt["max_excess_by_start"]),"Unequal controlled effort")
    head=dict(environment=e,split=s,kind=k,refine=refine,jet=j,dataset=d,n=n)
    arms,comparisons_rows=[],[]
    active=None
    for h in HORIZONS:
        table=evaluate(r,h)
        for arm,stats in table.items():
            vals=stats["metrics"]
            arms.append(dict(**head,horizon=h,arm=arm,**{z:vals[z] for z in ARM_COLS}))
        for a,b in comparisons(c):
            vals=paired_metrics(table[a],table[b])
            comparisons_rows.append(dict(**head,horizon=h,left=a,right=b,**{z:vals[z] for z in DIFF_COLS}))
        if h==500:
            active=table
    return arms,comparisons_rows,active


def audit_bridge(left,right,labels):
    """Check independent runs of the same policy, equal batch extent and common seed."""
    summary={}
    for a,b in labels:
        x,y=left[a],right[b]
        v=np.isfinite(x["gain"])&np.isfinite(y["gain"])
        summary[a]=dict(all_close=bool(np.array_equal(x["cost"],y["cost"],equal_nan=True)),
                       valid_pairs=int(v.sum()),zero_equal=bool(np.array_equal(x["zero"],y["zero"],equal_nan=True)),
                       delta_pp=complete_mean(x["gain"]-y["gain"]))
    return summary


def audit_rows(root,final):
    manifest=read(root/"manifest.json")
    require((manifest["status"]=="complete")==final,"Explicitly select the matching archive")
    banks={}
    if final:
        with gzip.open(root/"preflight.json.gz","rt",encoding="utf-8") as f:
            cert=json.load(f)
        stamp=cert.pop("sha256")
        require(stamp==manifest["input_certificate"]==ident(cert) and cert["publication"]==manifest["pins"],
                "Supplementary eligibility record changed")
        require(cert["publication"]==read(root.parent/"planning/phase_lock.json"),"Public source differs")
        banks=cert["banks"]
        earlier={}
        for e,b in cert["earlier"].items():
            earlier[e]=b["starts"]
            require(b["count"]==len(earlier[e]) and b["ident"]==ident(earlier[e]),"Changed earlier identity")
            require(set(cert["development"][e])<=set(earlier[e]),"Incomplete development coverage")
        validate_inputs(earlier,banks)
    arms=[]
    pairs=[]
    data={}
    stacks={}
    streams={}
    checked={"steps":0,"reverse":0,"coupled":0,"coupled_invalid":0,"earlier_attempts":0}
    sources={}
    inputs={}
    calibration={}
    seen=Counter()
    for r in verify(root,final):
        c,m=r["configuration"],r["metrics"]
        key=trial_key(c)
        s,e,d,k,j,refine=key
        seen[s,k]+=1
        require(key not in data,"Repeated endpoint")
        g=(s,e,d)
        signature=ident(dict(inputs=m["inputs"],starts=m["starts"],seed=m["evaluation_seed"]))
        require(inputs.setdefault(g,signature)==signature,"Mismatched exogenous variables")
        if k in ("moments","decoder"):
            require(calibration.setdefault((e,k),m["source"]["id"])==m["source"]["id"],"Calibration changed")
            sources[f"{e}_{k}"]=m["source"]
        if k in ("alignment","parity"):
            aligned=m["design"]["arrays"][str(j)]["response"]
            require(streams.setdefault((e,"joint"),aligned)==aligned,"Joint displacement changed the response")
            if k=="parity":
                require(aligned==m["design"]["fixed_response"],"Inconsistent fixed-response comparator")
            for pos,value in m["design"]["arrays"].items():
                coords=ph.points(ph.metadata(e),int(pos))
                require(coords.tolist()==value["points"] and tensor_id(coords)==value["ids"],"Reordered sensor array")
                signature=(value["ids"],value["response"])
                require(streams.setdefault((e,j,pos),signature)==signature,"Geometry depends on a draw or integrator")
        rows,contrast,act=evaluate_row(r,banks)
        arms.extend(rows)
        pairs.extend(contrast)
        data[key]=act
        report=r["trace_validation"]
        checked["steps"]+=report["rows"]*report["horizon"]
        checked["reverse"]+=report.get("verified_reverse_steps",0)
        checked["coupled"]+=report.get("verified_yoke_steps",0)
        checked["coupled_invalid"]+=sum(report.get("unevaluable_by_start",[]))
        checked["earlier_attempts"]+=len(r["earlier_attempts"])
        if s=="independent":
            index=j if k=="parity" else "moments"
            stacks.setdefault((e,d),{})[index]=act
    bridges=[]
    for e in ph.TASKS:
        for d in (42,202709):
            def vals(k,j=0):
                return data["development",e,d,k,j,2]
            def check(k1,k2,j,keys):
                summary=audit_bridge(vals(k1,j),vals(k2,j),keys)
                for tag,details in summary.items():
                    bridges.append(dict(environment=e,dataset=d,jet=j,source=k1,target=k2,arm=tag,**details))
            for j in ph.ACTUATORS:
                check("alignment","parity",j,[("zero","zero"),("oracle","oracle"),(f"frozen{j}",f"g{j}"),
                      (f"frozen{4-j}",f"g{4-j}"),(f"lag{j}","lag0")])
            check("alignment","decoder",0,[("zero","zero"),("frozen0","frozen"),("inverse0","inverse"),("raw0","raw")])
            check("decoder","moments",0,[("zero","zero"),("wiener6","nominal")])
    events=[row for (e,d),q in sorted(stacks.items()) for row in event_scores(e,d,q)]
    counts={f"{s}_{k}":n for (s,k),n in seen.items()}
    return arms,pairs,events,bridges,dict(counts=counts,trace=checked,calibration=sources)


def average_rows(rows,labels,metrics,expected,B):
    if len(expected)>2:
        return aggregate(rows,labels,expected,metrics,B=B)
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in labels)].append(r)
    summary=[]
    for key,records in sorted(groups.items()):
        require(sorted(r["dataset"] for r in records)==list(expected),"Development grid incomplete")
        for metric in metrics:
            v=[r[metric] for r in records]
            summary.append(dict(zip(labels,key),metric=metric,blocks=len(v),mean=complete_mean(v),
                                missing_blocks=sum(x is None for x in v)))
    return summary


def report(root,out,final=False):
    out.mkdir(exist_ok=True,parents=True)
    arms,pairs,events,bridge,review=audit_rows(root,final)
    write_csv(out/"bridge.csv",bridge)
    for subset in (["development","independent"] if final else ["development"]):
        block=ph.BLOCKS if subset=="independent" else (42,202709)
        for rows,stem,labels,metrics in ((arms,"policy",["arm"],ARM_COLS),(pairs,"paired",["left","right"],DIFF_COLS)):
            source=[r for r in rows if (r["split"]=="independent")== (subset=="independent")]
            source.sort(key=lambda v:tuple(v[x] for x in (*BLOCK_COLUMNS,*labels,"dataset")))
            write_csv(out/f"{subset}_{stem}_blocks.csv",source)
            table=average_rows(source,[*BLOCK_COLUMNS,*labels],metrics,block,BOOTSTRAP)
            write_csv(out/f"{subset}_{stem}.csv",table)
    if final:
        write_csv(out/"batch_events.csv",events)
        write_csv(out/"sign_tests.csv",sign_tests(events))
        review.update(test_family=32,events_sha256=digest(events),B=BOOTSTRAP,bootstrap_seed=DEFAULT_SEED)
        effects=aggregate(events,["environment","event","name"],ph.BLOCKS,["min_margin_pp"])
        write_csv(out/"event_margins.csv",effects)
    (out/"validation.json").write_text(json.dumps(review,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(review["counts"],review["trace"],"exact bridge",sum(o["all_close"] for o in bridge),"/",len(bridge))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"results/wave10_archive/phase")
    p.add_argument("--out",type=Path)
    p.add_argument("--development-only",action="store_true")
    args=p.parse_args()
    report(args.root,args.out or args.root,not args.development_only)


if __name__=="__main__":
    main()
