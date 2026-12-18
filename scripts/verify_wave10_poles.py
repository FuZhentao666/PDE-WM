"""Rebuild the gain thresholds, finite-dimensional loop algebra and rest-state response."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_loop_theory as theory, wave10_poles as poles
from pde_wm.wave10.common import ident, tensor_id
from pde_wm.wave10.study import write_csv

DEFAULT = ROOT/"results/wave10_archive/poles"


def calibration(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if set(doc["records"])!={"jets","turb"} or ident(doc["records"])!=doc["sha256"]:
        raise ValueError("Damaged coefficient file")
    for env, rec in doc["records"].items():
        pde,ops,_ = poles.phase.operators(env,0,2)
        R,P = (torch.tensor(rec[x],dtype=torch.float32) for x in ("response","projector"))
        if (tensor_id(R)!=rec["geometry"]["arrays"]["0"]["response"]
            or tensor_id(P)!=rec["geometry"]["projector"]
            or not torch.allclose(ops["forcing_span"],P,atol=1.e-6)
            or not torch.allclose(ops["arrays"][0]["response"],R,atol=1.e-6)
            or rec["frozen_id"]!=poles.phase.FROZEN_IDS[env]):
            raise ValueError("Inconsistent sensor and action coordinates")
        for name in poles.FILTERS:
            f = rec["filters"][name]
            W = torch.tensor(f["coefficients"],dtype=torch.float32)
            if tensor_id(W)!=f["weight_hash"]:
                raise ValueError("Changed calibration weights")
            cases,d = poles.design(R,W,P)
            if abs(d["threshold"]-f["threshold"])>1.e-10:
                raise ValueError("Changed threshold")
            yield env,name,pde,ops,R.double().numpy(),W.double().numpy(),P.double().numpy(),cases,d


def examples():
    rng = np.random.default_rng(2069819)
    rows = []
    for j in range(64):
        n,m,u,lags = rng.integers(2,8,size=4)
        A,B,C,R,W = [rng.standard_normal(shape)*.45 for shape in
                     [(n,n),(n,u),(m,n),(u,m),(lags*m,u)]]
        A *= .97/max(.1,np.linalg.norm(A,2))
        q = np.linalg.qr(rng.standard_normal((u,u)))[0][:,:2]
        P = q @ q.T
        det = np.linalg.det
        M = poles.lag_matrices(R,W,P).sum(0)
        J = theory.augmented(A,B,C,R,W,P)
        left = det(np.eye(len(J))-J)
        right = det(np.eye(n)-A)*det(np.eye(u)-M)
        z = 1.1+.05j*(j+1)/64
        x = det(z*np.eye(len(J))-J)
        y = theory.characteristic(z,A,B,C,R,W,P)
        ev = np.linalg.eigvals(J)
        real = float(ev.real[abs(ev.imag)<1.e-8].max(initial=-np.inf))
        if right<0 and real<=1:
            raise ValueError("Negative determinant without a real unstable eigenvalue")
        errors = (abs(left-right)/(1+abs(left)+abs(right)),abs(x-y)/(1+abs(x)+abs(y)))
        if max(errors)>1.e-10:
            raise ValueError("Frequency identity failed")
        rows.append(dict(index=j,error=float(errors[0]),complex_error=float(errors[1]),
                         negative=bool(right<0.),unstable=bool(abs(ev).max()>1.)))
    return dict(draws=len(rows),negative=sum(x["negative"] for x in rows),
                unstable=sum(x["unstable"] for x in rows),
                error=max(x["error"] for x in rows),complex_error=max(x["complex_error"] for x in rows))


def fixed_point(R,W,P,leading):
    # Fixed-point iteration constructs a witness. Existence for a negative
    # determinant follows separately by degree. Attraction is not assumed.
    a = .2*np.array(leading)
    for _ in range(2500):
        next_a = theory.command_map(a,R,W,P)
        if np.linalg.norm(next_a-a)<1.e-12:
            break
        a = next_a
    error = float(np.linalg.norm(theory.command_map(a,R,W,P)-a))
    return a,error


def report(src,out):
    out.mkdir(parents=True,exist_ok=True)
    rows,geometry = [],{}
    for e,name,pde,ops,R,W,P,cases,design in calibration(src):
        response = theory.ViscousResponse(pde,ops["arrays"][0]["coords"])
        s = design["threshold"]
        slope = theory.derivative(response.transfer(1.),R,W,P,s)
        fixed = theory.derivative(np.zeros_like(R),R,W,P,s)
        gap = np.linalg.eigvals(R@theory.newest(W,R.shape[1]).sum(0)@P)
        positive = sorted([1./v.real for v in gap if v.real>1.e-6 and abs(v.imag)<1.e-9])
        if len(positive)!=2 or abs(positive[0]-s)>1.e-10:
            raise ValueError("Unexpected critical spectrum")
        details = dict(first=s,second=float(positive[1]),frozen_slope=fixed,coupled_slope=slope,
                       ratio=float(fixed/slope),directions=[design["leading"],design["orthogonal"]])
        geometry[e+"_"+name] = details
        for key,(a,b) in cases.items():
            r,w = a.double().numpy(),b.double().numpy()
            row = design["cases"][key]
            candidate = theory.positive_root(response,r,w,P)
            # Exclude the rounded evaluation exactly on the nominal boundary.
            witness = error = None
            if key!="g100" and row["determinant"]<-1.e-6:
                witness,error = fixed_point(r,w,P,design["leading"])
                if (not candidate or candidate["root"]<=1 or candidate["error"]>1.e-7 or
                    error>1.e-8 or np.linalg.norm(witness)<.1):
                    raise ValueError("Unverified equilibrium or rest-state root")
            rows.append(dict(environment=e,method=name,arm=key,
                             **{k:v for k,v in row.items() if k not in ("response","weight")},
                             real_root=candidate["root"] if candidate else None,
                             root_residual=candidate["error"] if candidate else None,
                             linear_500=candidate["factor500"] if candidate else None,
                             witness_residual=error,witness=None if witness is None else json.dumps(witness.tolist())))
            if key=="g120":
                print(e,name,"critical %.7f"%s,"slope",round(fixed,5),round(slope,6),
                      "controller and rest",round(row["rho"],6),round(candidate["root"],7))
    stats = dict(profiles=geometry,systems=examples(),
                 negative=sum(x["witness"] is not None for x in rows),
                 root_error=max(x["root_residual"] or 0. for x in rows),
                 fixed_error=max(x["witness_residual"] or 0. for x in rows))
    print(stats["systems"],"negative with checked nonzero commands",stats["negative"])
    (out/"algebra.json").write_text(json.dumps(stats,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    write_csv(out/"poles.csv",rows)
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=DEFAULT/"coefficients.json")
    parser.add_argument("--out",type=Path,default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report(args.input,args.out)
