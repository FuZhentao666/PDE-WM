"""Estimate all durations and both sources of signed commands. Four separate votes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta,binom

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import aggregate,path_metrics,paired_metrics,complete_mean
from pde_wm.wave10_signed_costs import contrasts, window
from pde_wm import wave10_signed_replay as study
from scripts import export_wave10_signed_replay as export, check_wave10_phase_signs as reg

require=reg.require
ARMS=study.TAGS
PAIRS=[(k,"zero") for k in ARMS[1:]]+[(s+"_plus",s+"_minus") for s in study.SOURCES]
PAIRS+=[("own_"+d,"swap_"+d) for d in ("plus","minus")]


def alarm(row,k,h):
    x=reg.vector(row[k],k)
    require(np.all((x==-1)|((x>=1)&(x<=study.H)&(x==np.floor(x)))),"Invalid time to alarm")
    return (x>0)&(x<=h)


def panel(m,c,ref,h):
    e,ds=c["env"],c["ds"]
    common=m["clocks"][str(ref)]
    bank=m["bank"]
    dt,sub,_,_=reg.SPEC[e]
    require(reg.sha(common["zero"]) and common==dict(env=e,ds=ds,n=study.N,horizon=study.H,
            input_id=bank["input_id"],zero=common["zero"],dt=dt*2/ref,substeps=sub*ref//2,
            period=dt*sub,device="cuda"),"Changed physical period")
    rows={k:m["rows"][f"{ref}_{k}"] for k in ARMS}
    zero=rows["zero"]
    require((zero["action_sha256"],zero["effort_sha256"])==reg.zero_hashes()
            and zero["field_sha256"]==common["zero"],"Missing untreated branch")
    z=zero["by_horizon"][str(h)]["raw_cost"]
    arms={}
    for k,row in rows.items():
        v=row["by_horizon"][str(h)]
        require(set(row["by_horizon"])==set(map(str,reg.HORIZONS)) and
                v["zero_cost"]==z and row["n"]==v["n"]==study.N and row["pair_id"]==reg.ident(common)
                and row["input_id"]==bank["input_id"] and row["evaluation_seed"]==c["evaluation"]
                and (row["period"],row["pde_dt"],row["pde_substeps"])==
                    (common["period"],common["dt"],common["substeps"]),"Unmatched starts or exposure")
        for name in ("action_sha256","effort_sha256"):
            require(reg.sha(row[name]) and row[name]==m["rows"]["2_"+k][name],"Different clocks used different commands")
        raw,base,state,effort=[reg.vector(v[t],t) for t in ("raw_cost","zero_cost","state_cost","action_cost")]
        require(not any((a<0.).any() for a in (raw,base,state,effort)) and
                (k!="zero" or (effort==0.).all()),"Negative cost or nonzero reference fee")
        valid=np.isfinite([raw,base,state,effort]).all(0)
        require(np.allclose(raw[valid],(state+effort)[valid],rtol=2*(h+2)*2.**-24,atol=0.),"Cost accounting")
        readout=alarm(m,"first_readout",h) if k=="own_plus" and ref==2 else np.zeros(reg.N,bool)
        value=path_metrics(raw,base,state=state,effort=effort,
                           numerical=alarm(row,"first_nonfinite",h)|~valid,other=readout,
                           physical=alarm(row,"first_physical",h))
        arms[k]=dict(**value,state=state,effort=effort)
    for tag in ARMS[1:]:
        fee=arms["own_plus"]["effort"]
        if tag.startswith("swap"):
            fee=np.roll(fee,1)
        require(np.array_equal(arms[tag]["effort"],fee,equal_nan=True),"Donor or sign changed fee")
        require(np.array_equal(arms[tag]["effort"],
                np.array(m["rows"]["2_"+tag]["by_horizon"][str(h)]["action_cost"],float),equal_nan=True),
                "Clock changed fee")
    return arms


def geometry(arms,record,source,h):
    items=[arms[k] for k in ("zero",source+"_plus",source+"_minus")]
    raw,field=[np.stack([a[k] for a in items]) for k in ("cost","state")]
    z,p,m=raw
    finite=np.isfinite(raw).all(0)&np.isfinite(field).all(0)&(z>0.)
    failures=np.any([a["failure"] for a in items],0)|~finite
    rho=(h+2)*2.**-24/(1.-2*(h+2)*2.**-24)
    eligible=finite & (np.maximum(p,m)*(1.+rho)<.99*z*(1.-rho))
    unit=np.ones((3,1))
    if finite.all():
        stats=contrasts(window(raw,h),window(field,h))
        agg={k:float(np.mean(v)) for k,v in stats.items()}
    else:
        agg={k:None for k in contrasts(window(unit,h),window(unit,h))}
    a,b,d=[reg.vector(record[k],k) for k in ("mid","odd","cross")]
    require(not ((a<0.)|(b<0.)).any(),"Negative field component")
    geometry_ok=np.isfinite([a,b,d]).all(0)
    valid=finite & geometry_ok
    field_delta=.5*(field[1]+field[2])-field[0]
    scale=.5*(field[1]+field[2])+field[0]
    residual=np.abs(a+b+d-field_delta)
    require(np.all(residual[valid]<=1.e-4*scale[valid]+1.e-10),"Midpoint terms do not close")
    agg.update(failure=float(failures.mean()),invalid=float((~finite).mean()),
               invalid_geometry=float((~geometry_ok).mean()))
    with np.errstate(divide="ignore",invalid="ignore"):
        for k,x in (("mid_charge",a),("odd_charge",b),("cross_term",d),("fee",items[1]["effort"])):
            agg[k]=complete_mean(x*100./z)
        agg["midpoint_observed"]=complete_mean(np.sqrt(a/field[0])*100.)
        agg["relative_identity_error"]=complete_mean(residual/scale)
    return agg,eligible,failures


def together(coarse,fine,failed):
    x,y=coarse,fine
    return dict(half=float(x.mean()),quarter=float(y.mean()),intersection=float((x&y).mean()),
                only_half=float((x&~y).mean()),only_quarter=float((~x&y).mean()),
                neither=float((~x&~y).mean()),failure=float(failed.mean()),
                quarter_minus_half=float(y.mean()-x.mean()))


def process(r,tables,events):
    c,m=r["configuration"],r["metrics"]
    proof=r["trace_validation"]
    steps=c["n"]*c["horizon"]
    require(proof["steps"]==10*steps and proof["sign_pairs"]==proof["permuted_pairs"]==4*steps and
            proof["clock_pairs"]==5*steps and reg.sha(proof["trace_sha256"]),"Incomplete action pairing")
    require(set(m["rows"])=={f"{ref}_{k}" for ref in study.SCHEMES for k in ARMS},"Different controls")
    reg.check_calibration(m["source"],c["env"],0)
    reg.check_design(m["design"],c["env"],0)
    for h in reg.HORIZONS:
        info=dict(environment=c["env"],horizon=h,dataset=c["ds"])
        masks={}
        for ref in study.SCHEMES:
            arms=panel(m,c,ref,h)
            if ref==2:
                generator=arms["own_plus"]["failure"]
            for k,a in arms.items():
                tables["policy"].append(dict(**info,refine=ref,arm=k,**{v:u for v,u in a["metrics"].items() if v!="latent"}))
            for x,y in PAIRS:
                tables["paired"].append(dict(**info,refine=ref,left=x,right=y,**paired_metrics(arms[x],arms[y])))
            for who in study.SOURCES:
                terms=m["geometry"][f"{ref}_{who}"][str(h)]
                agg,eligible,failed=geometry(arms,terms,who,h)
                tables["mechanism"].append(dict(**info,refine=ref,source=who,**agg))
                masks[who,ref]=eligible,failed
        for who in study.SOURCES:
            a,f=masks[who,2]
            b,g=masks[who,4]
            bad=generator|f|g
            counts=together(a,b,bad)
            tables["overlap"].append(dict(**info,source=who,**counts))
            if h==500:
                n=int((a&b).sum())
                events.append(dict(**info,source=who,n=study.N,successes=n,failed=int(bad.sum()),
                                   win=int(n*20>study.N and not bad.any())))


def signs(events):
    tests=[]
    for e in study.ph.TASKS:
        for who in study.SOURCES:
            group=[r for r in events if r["environment"]==e and r["source"]==who]
            n=len(group)
            require(n==32 and {r["dataset"] for r in group}==set(study.EVALUATION),"Missing block")
            w=sum(r["win"] for r in group)
            p=float(binom.sf(w-1,n,.5))
            tests.append(dict(environment=e,source=who,wins=w,n=n,exact_p=p,bonferroni_p=min(1.,4*p),
                              sensitivity_191=min(1.,191*p),
                              lower_simultaneous=float(beta.ppf(.05/4,w,n-w+1)) if w else 0.,
                              passes=int(4*p<=.05),blocks_with_failure=sum(r["failed"]>0 for r in group)))
    return tests


def summarize(folder):
    idcols={"policy":("refine","arm"),"paired":("refine","left","right"),
            "mechanism":("refine","source"),"overlap":("source",)}
    tables={k:[] for k in idcols}
    events=[]
    steps=previous=0
    bound=0.
    for r in export.records(folder):
        process(r,tables,events)
        proof=r["trace_validation"]
        steps+=proof["steps"]
        previous+=len(r["earlier_attempts"])
        bound=max(bound,*(x or 0. for x in proof["midpoint_max_relative_error"].values()))
    tests=signs(events)
    require(steps==81920000 and len(events)==128,"Wrong study size")
    for name,labels in idcols.items():
        ids=("environment","horizon",*labels)
        values=tables[name]
        cols=tuple(k for k in values[0] if k not in (*ids,"dataset"))
        result=aggregate(values,ids,study.EVALUATION,cols)
        write_csv(folder/(name+"_blocks.csv"),values)
        write_csv(folder/(name+".csv"),result)
    write_csv(folder/"events.csv",events)
    write_csv(folder/"sign_tests.csv",tests)
    note=dict(steps=steps,earlier_attempts=previous,n_events=len(events),
              passes=sum(t["passes"] for t in tests),largest_relative_closure_error=bound)
    (folder/"validation.json").write_bytes((json.dumps(note,indent=2)+"\n").encode())
    print(note)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=export.DEST)
    summarize(parser.parse_args().out)
