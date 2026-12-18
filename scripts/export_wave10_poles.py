"""Audit causal innovations, clipped commands and finite-budget identities for every gain intervention."""
from __future__ import annotations

import argparse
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
from scripts import run_wave10_poles as pilot
from scripts.export_wave10_phase import check_trace, open_gzip, read, raw, require
from pde_wm import wave10_enstrophy as enstrophy, wave10_poles as poles, wave10_loop_theory as theory
from pde_wm.wave10.common import hashes, ident, load, tensor_id
from pde_wm.wave10.bank import energy
from pde_wm.wave10.public_arrays import pack, unpack
from pde_wm.wave10.telemetry import list_finite

PILOT = ("3993a49498dadb9f57cd15b417179195788c8e55",
         "99dbbc6874152331422245a3417c60a268b99feb02ff3c5698a6b8b98305f47f")
DEST = ROOT/"results/wave10_archive/poles"


def linear_check(y, a, q, R, W, P):
    """Teacher-forced float64 check on every finite input and output.

    Replay the readout once, using the actual action and sensor history.
    Scale the residual with an absolute-sum matrix product before cancellation.
    """
    x, b, yq = (v.double() for v in (y,a,q))
    n,h,m = x.shape
    l = len(W)//m
    d = x[:,1:]-x[:,:-1]-b[:,:-1]@R
    scale = x[:,1:].abs()+x[:,:-1].abs()+b[:,:-1].abs()@R.abs()
    def predict(v,w):
        padded = torch.cat((v.new_zeros(n,l,m),v),1)
        return padded.unfold(1,l,1).reshape(n*h,l*m)@w
    raw_q = predict(d,W).reshape(n,h,-1)
    divisor = 1.+predict(scale,W.abs()).reshape(n,h,-1)
    eligible = torch.isfinite(raw_q).all(2)&torch.isfinite(yq).all(2)&torch.isfinite(divisor).all(2)
    require(torch.isfinite(yq).all(2).logical_and(~eligible).sum().item()==0,
            "Unexplained finite readout after invalid inputs")
    err = ((raw_q-yq).abs()/divisor)[eligible]
    pred = -yq.clamp(-1.2,1.2)@P
    projected = pred/(pred.abs().amax(2,keepdim=True)/1.2).clamp_min(1.)
    actual = torch.isfinite(b).all(2)
    require(bool(torch.equal(actual,torch.isfinite(projected).all(2))),"Invalid action not accounted for")
    action_error = (projected-b)[actual].abs()
    largest, proj = float(err.max()),float(action_error.max())
    require(largest<5.e-5 and proj<3.e-6,"Command replay residual too large")
    require(bool((b[actual].abs()<=1.20001).all()),"Output bound violated")
    return dict(readouts=int(eligible.sum()),actions=int(actual.sum()),readout_error=largest,action_error=proj)


def balance_check(y,a,raw,p,action_map,observed):
    """Compare the finite-prefix identity against actual measured clipping defects."""
    R,W = action_map
    values = []
    for i,length in enumerate(observed):
        if length<1:
            values.append(None)
            continue
        yy,aa,qq = [m[i,:length].double().numpy() for m in (y,a,raw)]
        left,edge,defect = theory.balances(yy,aa,R,W,p)
        gap = np.linalg.norm(left-edge-defect.sum(0))/(1.+np.linalg.norm(left)+np.linalg.norm(edge)+np.linalg.norm(defect,axis=1).sum())
        if not np.isfinite(gap) or gap>1.e-9:
            raise ValueError("Finite-budget identity failed")
        # Use the recorded float32 readout as a separate cross-check.
        applied = aa+qq@p
        apparent = np.linalg.norm(left-edge-applied.sum(0))/(1.+np.linalg.norm(aa,axis=1).sum()+np.linalg.norm(edge)+
                                                                np.linalg.norm(applied,axis=1).sum())
        if not np.isfinite(apparent) or apparent>1.e-4:
            raise ValueError("Observed readout disagrees with boundary calculation")
        values.append([float(u) for u in (gap,apparent,np.linalg.norm(aa.mean(0)),np.linalg.norm(edge/length),
                                            np.linalg.norm(applied.mean(0)))])
    names = ("algebra_error","rounded_error","prefix_dc","endpoint_term","clipping_term")
    return dict(prefix=observed.tolist(),**{key:[v[j] if v is not None else None for v in values] for j,key in enumerate(names)})


def audit_arm(data,row,ops,P,initial,bound,lead):
    y,a,q = (data[k] for k in ("y","action","readout"))
    R,W = (z.double() for z in ops)
    check = linear_check(y,a,q,R,W,P)
    require(all(row[k]==v for k,v in poles.diagnostics(data,lead).items()),"Changed action diagnostics")
    flags = [np.array(row[k]) for k in ("first_readout","first_physical","first_nonfinite")]
    lengths = np.min([np.where(v>0,v-1,a.shape[1]) for v in flags],axis=0)
    info = balance_check(y,a,q,P.numpy(),(R.numpy(),W.numpy()),lengths)
    check.update(prefix_balance=info)
    growth = enstrophy.check(data["field"].numpy(),initial,bound)
    check.update(first_excess=growth["first"].tolist(),finite_steps=growth["checked"].tolist(),
                 peak_step=growth["step"].tolist(),peak_before=list_finite(torch.tensor(growth["before"])),
                 peak_after=list_finite(torch.tensor(growth["after"])))
    return check


def validate(c,r,origin=PILOT):
    require(r["configuration"]==c and r["experiment_id"]==c["experiment_id"],"Configuration mismatch")
    require((r["git_commit"],r["source_sha256"])==tuple(origin),"Wrong simulation source")
    require(r["device"]==c["device"] and r["pid"]>0 and r["node"] and r["launch"] and r["runtime"]>0,
            "Missing device or resource detail")


def record(folder,c,origin):
    r = read(folder/"status.json")
    validate(c,r,origin)
    require(r["status"]=="complete" and not r["failure_reason"] and r["exit_code"]==0,"Incomplete task")
    require(read(folder/"config.json")==c and not (folder/"active").exists(),"Configuration changed")
    attempt = folder/Path(r["artifact_path"]).name
    require(read(attempt/"run.json")==r and read(attempt/"metrics.json")==r["metrics"],"Run record changed")
    prior = []
    for p in sorted(folder.glob("attempt_*")):
        if p!=attempt:
            old = read(p/"run.json")
            validate(c,old,origin)
            require(old["status"]=="failed" and old["failure_reason"],"Unaccounted attempt")
            prior.append(old)
    r["earlier_attempts"] = prior
    return r,attempt


def one(args):
    root,c = args
    torch.set_num_threads(1)
    folder = root/"jobs"/c["experiment_id"]
    r,attempt = record(folder,c,PILOT)
    m = r["metrics"]
    r["trace_validation"] = check_trace(c,m,attempt/"trace.pt")
    d = m["design"]
    R,W,P = (torch.tensor(d[k],dtype=torch.float32) for k in ("response","coefficients","projector"))
    require(tensor_id(R)==m["geometry"]["arrays"]["0"]["response"] and
            tensor_id(W)==m["source"]["weights"][c["method"]] and
            tensor_id(P)==m["geometry"]["projector"],"Coefficient content changed")
    maps,rep = poles.design(R,W,P)
    require(rep==d and list(maps)==list(m["rows"]),"Intervention or precision changed")
    x,f,y,seed = poles.phase.inputs(c["env"],c["ds"],c["n"],500,"development")
    require(hashes(dict(initial=x,noise=y,forcing=f))==m["inputs"] and seed==m["evaluation_seed"] and
            m["starts"]==[tensor_id(v) for v in x] and (f[:,:,2].abs()<=enstrophy.MAX_LOAD).all(),"Changed inputs")
    pde = poles.phase.environment(poles.phase.metadata(c["env"]),c["refine"])
    bounds = enstrophy.bound(pde)
    check = r["trace_validation"]
    check["growth_bound"] = bounds["step"]
    check["arms"] = {}
    trace = load(attempt/"trace.pt")["trace"]
    for i,(key,ops) in enumerate(maps.items()):
        take = slice(c["n"]*i,c["n"]*(i+1))
        data = {name:v[take] for name,v in trace.items()}
        check["arms"][key] = audit_arm(data,m["rows"][key],ops,P.double(),energy(x).numpy(),bounds["step"],d["leading"])
    r.update(hypothesis=c["hypothesis"],dataset_seed=c["ds"],training_seed=42,training_data=42,
             evaluation_seed=seed,checkpoint=c["checkpoint"],environment=c["env"])
    return raw(pack(r))


def verify(root):
    doc = read(root/"manifest.json")
    require(doc["status"]=="development" and doc["jobs"]==16,"Incomplete development archive")
    h = hashlib.sha256()
    with gzip.open(root/"records.jsonl.gz","rb") as f:
        for line,c in zip(f,pilot.recipe(),strict=True):
            h.update(line)
            r = unpack(json.loads(line))
            validate(c,r)
            for old in r["earlier_attempts"]:
                validate(c,old)
                require(old["status"]=="failed","Missing attempt evidence")
            require(r["status"]=="complete" and r["trace_validation"]["rows"]==c["n"]*22,"Incomplete audit")
            yield r
    require(h.hexdigest()==doc["sha256"],"Changed pilot evidence")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=pilot.STUDY)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if not args.verify:
        tasks = list(pilot.recipe())
        args.out.mkdir(parents=True,exist_ok=True)
        h = hashlib.sha256()
        with ProcessPoolExecutor(max_workers=args.workers) as pool,open_gzip(args.out/"records.jsonl.gz") as f:
            for line in pool.map(one,[(args.root,c) for c in tasks]):
                f.write(line)
                h.update(line)
                print("Audited",len(line),flush=True)
        pilot.runner.dump(args.out/"manifest.json",dict(status="development",jobs=len(tasks),sha256=h.hexdigest()))
    print("Complete",sum(1 for _ in verify(args.out)))


if __name__=="__main__":
    main()
