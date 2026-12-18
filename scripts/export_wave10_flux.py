"""Recover all weighted terms, path identities and unweighted work by interval."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_flux as flux
from pde_wm.wave10.telemetry import signed_first,summarize,list_finite,CHECKS
from pde_wm.wave10.bank import case,energy,effort
from pde_wm.wave10.common import ROOT as HIST,ident,tensor_id,hashes,load,sha
from pde_wm.wave10.public_arrays import pack,unpack
from pde_wm.wave10.records import same
from scripts import run_wave10_flux as stage
from scripts.export_wave10_phase import require,read,raw,same_tensor,open_gzip
from scripts.export_wave10_poles import validate,record
from scripts.audit_wave10_enstrophy import encode,decode

ORIGIN=("440db8a554f988d59e2992c9d061ab1c4cc4ada0",
        "84cabd7577fc3cb1aa196bcd3de69b9926bf0a9a8e69f85aa680294abc180027")
DEST=ROOT/"results/wave10_archive/flux"


def tasks(phase):
    return list(stage.tasks(phase))


def segments(t,p):
    """All assigned steps have equal weight inside a segment of a path."""
    res={}
    for start,end in zip((0,*CHECKS[:-1]),CHECKS):
        index=slice(start,end)
        a=t["action"][:,index].double()
        u=a.square().sum(2).mean(1)
        bias=a.mean(1).square().sum(1)/u
        actual=p["input"][:,index]
        estimate=p["estimated"][:,index]
        direction=p["current"][:,index]
        complete=torch.isfinite(actual)&torch.isfinite(estimate)&torch.isfinite(direction)
        def rate(v):
            return torch.where(complete.all(1),v.double().mean(1),torch.nan)
        q=dict(bias=bias,positive=rate(actual>0),predicted_positive=rate(estimate>0),
               deceptive=rate((estimate<0)&(actual>0)),at_decision=rate((estimate<0)&(direction>0)))
        for k in ("predicted_one","realized_one","action_norm","saturation","rel_l2","control_error",
                  "innovation","gain","gradient_last","dH_prop","dH_assim","kinetic","state_energy"):
            if k in t:
                q[k]=t[k][:,index].double().mean(1)
        for k in (*flux.BUDGET,*flux.PARTS,"current","drive_current","level"):
            q[k]=p[k][:,index].double().mean(1)
        res[str(end)]=dict(start=start,end=end,metrics={k:list_finite(v) for k,v in q.items()})
    return res


def schedule(p):
    a=p["level"].numpy().astype("<u2")
    b=p["previous_cap"].numpy()
    limit=p["cap"].numpy()
    require(np.isin(a,[2**i for i in range(11)]).all() and not (limit&~b).any(),
            "Unsupported time step or cap status")
    data=(a+4096*b.astype("<u2")+8192*limit.astype("<u2")).astype("<u2")
    return base64.b64encode(data.tobytes()).decode()


def levels(x,m):
    raw=np.frombuffer(base64.b64decode(x,validate=True),"<u2").reshape(32,500)
    a=(raw%4096).astype(np.int64)
    old=raw&4096>0
    limit=raw&8192>0
    for term,array in (("level",a),("previous_cap",old),("cap",limit)):
        require(m["hashes"][term]==tensor_id(torch.from_numpy(array)),"Corrupt level or ceiling indicator")
    require(a.sum(1).tolist()==m["steps"] and a.max(1).tolist()==m["max_level"] and
            np.isin(a,[2**i for i in range(11)]).all() and not (limit&~old).any() and
            not (raw>=16384).any(),"Time step count mismatch")
    require(m["first_limit"]==signed_first(torch.from_numpy(limit)).tolist() and
            m["first_previous_limit"]==signed_first(torch.from_numpy(old)).tolist(),"Cap chronology changed")
    return a,old,limit


def one(cfg):
    torch.set_num_threads(1)
    c=cfg
    e,k=c["env"],c["schedule"]
    folder=flux.STUDY/"jobs"/c["experiment_id"]
    row,d=record(folder,c,ORIGIN)
    m=row["metrics"]
    old=read(HIST/"jobs"/c["source"]/"status.json")
    ref=old["metrics"]
    bank=case(e,42,k,"e4",1)
    z=load(flux.zero_path(e,k))
    require(old["status"]=="complete" and ref.get("checkpoint_state")==m["checkpoint"] and
            bank["input_id"]==m["input_id"]==ref["input_id"] and
            bank["pair_id"]==m["parent"]==ref["pair_id"]==z["parent"] and
            z["id"]==m["zero"]==tensor_id(z["field"]),"Incorrect historical identity")
    bank["zero"]=z["field"]
    bank["pair_id"]=ident(dict(parent=m["parent"],clock="strict",maximum=flux.MAXIMUM,zero=m["zero"]))
    payload=load(d/"trace.pt")
    p,t=payload["budget"],payload["trace"]
    require(p["level"].shape==t["field"].shape==(32,500) and hashes(p)==m["hashes"] and
            payload["inputs"]==bank["input_id"] and bank["pair_id"]==payload["pair_id"]==m["pair_id"] and
            m["action_sha256"]==tensor_id(t["action"]),"Trajectory joint identity changed")
    init=energy(bank["initial"])
    require(same_tensor(t["state_energy"],torch.cat((init[:,None],t["field"][:,:-1]),1)) and
            same_tensor(t["effort"],effort(t["action"].reshape(-1,8)).view(32,500)) and
            same_tensor(t["cost"],t["field"]+t["effort"]),"Incorrect cost alignment")
    summary=summarize(t,bank)
    summary["nominal_dt"]=summary.pop("pde_dt")
    summary["nominal_substeps"]=summary.pop("pde_substeps")
    require(all(m[k]==v for k,v in summary.items()),"Trace metrics differ from recorded result")
    for h in CHECKS:
        require(flux.totals(p,t["field"],t["effort"],init,t["cumulative"],h)==m["balance"][str(h)],
                "Incorrect weighted decomposition")
    amount=sum(p[k] for k in flux.BUDGET)
    norm=1.+sum(p[k].abs() for k in flux.BUDGET)
    endpoint=t["field"].double()-t["state_energy"].double()
    ok=torch.isfinite(endpoint)
    residual=((amount-endpoint).abs()/norm)[ok]
    relative=(p["rounding"].abs()/norm)[ok]
    require(torch.isfinite(residual).all() and residual.max()<1.e-10,"Period balance mismatch")
    require(torch.allclose(p["input"],sum(p[k] for k in flux.PARTS),atol=1.e-9,rtol=1.e-9,equal_nan=True),
            "Actuator work split differs")
    require(not (p["dissipation"]>1.e-12).any(),"Positive viscous production")
    if c["method"]=="zero":
        require(not t["action"].count_nonzero() and same_tensor(t["field"],z["field"]),
                "Changed untreated history")
    row.update(parent_configuration=old["configuration"],trace_sha256=sha(d/"trace.pt"),time_history=schedule(p),
               field=encode(torch.cat((init[:,None],t["field"]),1).numpy()),
               effort=encode(torch.cat((torch.zeros_like(init[:,None]),t["effort"]),1).numpy()),
               segments=segments(t,p),max_closure=float(residual.max()),max_rounding=float(relative.max()),
               finite_periods=int(ok.sum()),hypothesis=c["hypothesis"],environment=e,training_seed=c["seed"],
               dataset_seed=c["ds"],evaluation_seed=m["evaluation_seed"],checkpoint=ref.get("checkpoint"))
    return raw(pack(row))


def verify(row,c):
    validate(c,row,ORIGIN)
    for old in row["earlier_attempts"]:
        validate(c,old,ORIGIN)
        require(old["status"]=="failed" and old["failure_reason"],"Unaccounted retry")
    m=row["metrics"]
    require(row["status"]=="complete" and row["exit_code"]==0 and
            (m["maximum"],m["clock"],m["source"],m["n"],m["horizon"])==
            (1024,"strict",c["source"],32,500) and m["evaluation_seed"]==9600 and
            (m["mode"],m["scale"])==flux.POLICIES.get(c["treatment"],("adaptive",1.)) and
            m["pair_id"]==ident(dict(parent=m["parent"],clock="strict",maximum=1024,zero=m["zero"])),
            "Wrong source or policy")
    field,fee=decode(row["field"]),decode(row["effort"])
    require(same(field[:,0],m["initial"]) and (fee[:,0]==0).all() and not (fee<0).any(),
            "Changed cost components")
    if c["method"]=="zero":
        require(tensor_id(torch.from_numpy(field[:,1:]))==m["zero"] and (fee==0).all(),"Incorrect zero")
    check=flux.check(field[:,1:],field[:,0],m["bound"])
    require(check["first"].tolist()==m["first_excess"],"Incorrect excess flags")
    with np.errstate(over="ignore",invalid="ignore"):
        total=(field[:,1:]+fee[:,1:]).cumsum(1,dtype=np.float32)
    for h in CHECKS:
        b=m["balance"][str(h)]
        tags=(*flux.BUDGET,*flux.PARTS,"initial","effort","accumulation")
        terms={k:np.array(b[k],dtype=float) for k in tags}
        charged=np.asarray(m["by_horizon"][str(h)]["raw_cost"],float)
        require(same(charged,np.where(np.isfinite(total[:,h-1]),total[:,h-1],np.nan)),
                "Changed charge or missing endpoint")
        require(np.allclose(terms["initial"],field[:,0].astype(float)*h) and
                np.allclose(terms["effort"],np.where(np.isfinite(fee[:,1:h+1].astype(float).sum(1)),
                            fee[:,1:h+1].astype(float).sum(1),np.nan),equal_nan=True),"Initial term or effort changed")
        valid=np.isfinite(charged)
        budget=sum(terms[k] for k in (*flux.BUDGET,"initial","effort","accumulation"))
        scale=1.+sum(abs(terms[k]) for k in (*flux.BUDGET,"initial","effort","accumulation"))
        require(np.all(np.abs(budget[valid]-charged[valid])<1.e-9*scale[valid]),
                "Unverified weighted score")
        scale=1.+sum(abs(terms[k]) for k in flux.PARTS)
        gap=terms["input"]-sum(terms[k] for k in flux.PARTS)
        require(np.all(np.abs(gap[valid])<1.e-9*scale[valid]),"Unverified work contribution")
    return field,levels(row["time_history"],m)


def records(out,phases=stage.PHASES):
    doc=read(out/"manifest.json")
    require(tuple(doc["phases"])==tuple(phases) and tuple(doc["origin"])==ORIGIN,
            "Incomplete or different work audit")
    for phase in phases:
        h=hashlib.sha256()
        cases=tasks(phase)
        with gzip.open(out/(phase+".jsonl.gz"),"rb") as f:
            for c,line in zip(cases,f,strict=True):
                h.update(line)
                r=unpack(json.loads(line))
                field,chrono=verify(r,c)
                yield r,field,chrono
        require(doc["shards"][phase]==dict(sha256=h.hexdigest(),jobs=len(cases)),"Unverified work archive")


def export(out,phases,workers):
    out.mkdir(parents=True,exist_ok=True)
    tables={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for phase in phases:
            h=hashlib.sha256()
            cases=tasks(phase)
            with open_gzip(out/(phase+".jsonl.gz")) as f:
                for row in pool.map(one,cases):
                    h.update(row)
                    f.write(row)
            tables[phase]=dict(sha256=h.hexdigest(),jobs=len(cases))
            print(phase,tables[phase],flush=True)
    stage.runner.dump(out/"manifest.json",dict(phases=phases,jobs=sum(t["jobs"] for t in tables.values()),
                                              origin=ORIGIN,shards=tables))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--phases",choices=stage.PHASES,nargs="+",default=stage.PHASES)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    if not a.verify:
        export(a.out,a.phases,a.workers)
    print("Verified",sum(1 for _ in records(a.out,a.phases)))
