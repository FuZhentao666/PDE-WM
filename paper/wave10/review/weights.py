"""Post hoc sensitivity of the 12 original comparisons to the weight per start."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def need(test,text):
    if not test:
        raise ValueError(text)


def mean(x):
    return math.fsum(x.flat)/x.size


def compare(c,b,z):
    """Use identical eligibility for arithmetic, pooled and majority comparisons."""
    c,b,z=np.broadcast_arrays(c,b,z)
    need(c.ndim==4 and c.shape[-2:]==(256,4),"Mismatched pairing")
    win=(b[...,0]-c[...,0])
    zero=z[...,0]
    missing=~np.isfinite(win)|~np.isfinite(zero)|(zero<=0)
    alarms=missing|(c[...,1:]>0).any(-1)|(b[...,1:]>0).any(-1)|(z[...,1:]>0).any(-1)
    reported={"invalid":int(missing.sum()),"failures":int(alarms.sum())}
    if missing.any():
        return dict(**reported,paired_pp=None,pooled_pp=None,covariance_shift_pp=None,share=None)
    g=100*(win/zero)
    paired=mean(g)
    pooled=100*mean(win)/mean(zero)
    cov=mean((zero-mean(zero))*(g-paired))/mean(zero)
    need(math.isclose(pooled-paired,cov,rel_tol=1.e-10,abs_tol=1.e-10),"Weight identity failed")
    return dict(**reported,paired_pp=paired,pooled_pp=pooled,covariance_shift_pp=cov,share=mean(win>0))


def ballots(r):
    if r["failures"]:
        return dict(paired=0,pooled=0,majority=0)
    return dict(paired=int(r["paired_pp"]>0),pooled=int(r["pooled_pp"]>0),majority=int(r["share"]>.5))


def compute(data):
    rows,groups=[],[]
    for e in ("ks","jets","turb"):
        for ref in ("zero","state","direct","fir"):
            def arms(s):
                panel=[]
                for k in ("contrast",ref,"zero"):
                    d=5 if s=="cross" else 32
                    t=8 if s=="cross" and k not in ("zero","fir") else 1
                    x=data[f"{s}_{e}_{k}"]
                    need(x.shape==(d,t,256,4) and x.dtype==np.float64,"Incorrect dimensions")
                    need(np.all((x[...,0]>=0)|np.isnan(x[...,0])) and not np.isinf(x[...,0]).any(),
                         "Invalid cost")
                    need(np.isin(x[...,1:],[-1,*range(1,501)]).all(),"Bad alarm time")
                    panel.append(x)
                return panel
            key=dict(env=e,reference=ref)
            block=arms("block")
            group=[]
            for j in range(32):
                r=compare(*(x[j:j+1] for x in block))
                group.append(dict(**key,block=j,dataset=511013+137*j,label=601+2*j,**r,**ballots(r)))
            groups.extend(group)
            rows.append(dict(**key,**compare(*arms("cross")),paired=sum(r["paired"] for r in group),
                             pooled=sum(r["pooled"] for r in group),majority=sum(r["majority"] for r in group),
                             changed_pool=sum(r["paired"]!=r["pooled"] for r in group),
                             changed_majority=sum(r["paired"]!=r["majority"] for r in group)))
    return {"weights":rows,"weight_blocks":groups}


def write(dest,products):
    for name,rows in products.items():
        with (dest/(name+".csv")).open("w",encoding="ascii",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with ZipFile(a.packet) as f:
        raw=f.read("outcomes.npz")
        expected=json.loads(f.read("inventory.json"))["sha256"]["outcomes.npz"]
        need(sha256(raw).hexdigest()==expected,"Modified panel")
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        products=compute({k:data[k] for k in data.files})
    a.out.mkdir(exist_ok=False)
    write(a.out,products)
    for key in ("changed_pool","changed_majority"):
        print(key,sum(r[key] for r in products["weights"]),"of",len(products["weight_blocks"]))
