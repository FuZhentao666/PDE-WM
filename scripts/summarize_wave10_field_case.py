"""Recompute the selected field study with the original eligibility code."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_charge as study
from pde_wm.wave10.study import write_csv
from scripts import export_wave10_field_case as export
from scripts import run_wave10_field_case as run

require=study.require


def summarize_trace(x,config,ends=(20,50,100,200,500)):
    """Original PyTorch acceptance rule, all fractions and a shrinking terminal window."""
    raw={k:torch.from_numpy(v) for k,v in x.items()}
    width,h=raw["zero"].shape
    require(len(config["starts"])==width and h==config["periods"]==max(ends),"Changed batch shape")
    include=study.offsets(h,"cpu")[-1,0]
    q=raw["readout"]
    invalid=~torch.isfinite(q).all(-1)
    proposal=torch.where(invalid[...,None],0.,-.25*q.clamp(-1.2,1.2))
    frac=torch.tensor(study.SCALES,dtype=torch.float64)
    # Keep the double readout and compare every trial as in the parent policy.
    charges,fee=study.costs(raw["field"],proposal,frac)
    _,selected,bad,_=study.choices(charges,raw["distance"],fee,invalid,include)
    require(torch.equal(selected,raw["choice"].long()) and
            torch.equal(proposal*frac[selected][...,None],raw["action"]),"Different decision")
    def pick(t):
        return t[torch.arange(width)[:,None],torch.arange(h)[None],selected]
    individual=charges[:,:,0]-pick(charges)
    cumulative=charges[:,:,0].cumsum(-1)-pick(charges).cumsum(-1)
    threshold=100*raw["initial"].clamp_min(1.)[:,None]
    state=pick(raw["field"])[...,0]
    control=pick(charges)[...,0]
    base=raw["zero"]
    actual=control.cumsum(1)
    idle=base.cumsum(1)
    physical=(state>threshold)|~torch.isfinite(state)|~torch.isfinite(actual)
    other=(base>threshold)|~torch.isfinite(base)|~torch.isfinite(idle)
    seen=invalid|(q.abs()>100).any(-1)
    for end in ends:
        mask=study.offsets(end,"cpu")[-1,0]
        values=individual[:,:end].masked_fill(~mask,0.)
        one=values[...,0].sum(1)
        total=values.sum((1,2))
        for i,slot in enumerate(config["starts"]):
            z=float(idle[i,end-1])
            a=float(actual[i,end-1])
            usable=bool(not bad[i,:end].any() and np.isfinite(a))
            valid=bool(usable and np.isfinite(z) and z>0)
            gain=(1-a/z)*100. if valid else None
            lower=int(((individual[i,:end]<0)&mask).sum())
            prefix=int(((cumulative[i,:end]<0)&mask).sum())
            require(not usable or lower==prefix==0,"Losing individual or prefix")
            yield dict(method="gradient" if config["device"]=="cpu" else "flux",grid=config["grid"],
                cutoff=config["cutoff"],steps=config["substeps"],slot=slot,horizon=end,valid=int(valid),
                cost=a if usable else None,untreated=z if np.isfinite(z) else None,gain=gain,
                adverse=int(not valid or a>z),physical=int(physical[i,:end].any()),
                untreated_alarm=int(other[i,:end].any()),readout_alarm=int(seen[i,:end].any()),
                nonzero=int((raw["action"][i,:end].abs().amax(-1)>0).sum()),
                effort=float(pick(fee)[i,:end].sum()) if usable else None,
                individual_bad=lower if usable else None,cumulative_bad=prefix if usable else None,
                immediate_pp=float(one[i])/z*100 if valid else None,
                preview_pp=float(total[i])/z*100 if valid else None,
                reversal=int(valid and a>z and one[i]>0 and total[i]>0 and lower==prefix==0))


def summarize(folder):
    meta,_,all_arrays=export.inspect(folder)
    rows=[]
    offset=0
    for r in meta["records"]:
        c=r["configuration"]
        n=len(c["starts"])
        group={k:v[offset:offset+n] for k,v in all_arrays.items()}
        offset+=n
        rows.extend(summarize_trace(group,c))
    require(len(rows)==650 and len({(r["method"],r["grid"],r["steps"],r["slot"],r["horizon"]) for r in rows})==650,
            "Incomplete comparisons")
    write_csv(folder/"endpoints.csv", rows)
    report=dict(technical_runs=10,accelerator=8,cpu=2,policy="oracle_each4",decisions=65000,
                candidates=325000,periods=500,slot=15,block=12,parent_dataset=211621411,starts=16,
                selected_after_outcomes=True,added_tests=0,new_starts=0,estimates=len(rows),
                manifest=run.digest(folder/"manifest.json"),table=run.digest(folder/"endpoints.csv"))
    run.save(folder/"validation.json",report)
    print("Confirmed",len(rows),"prefix records")
    for v in rows:
        if v["slot"]==15 and v["horizon"]==500:
            print(*(v[k] for k in ("method","cutoff","steps","gain","reversal")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=export.DEST)
    summarize(p.parse_args().out)
