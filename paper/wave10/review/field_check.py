"""Independent four-charge accounting from every candidate and action in the selected block."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

GRIDS = ((64,21,40),(128,42,40),(128,42,80),(128,42,160),
         (192,63,80),(192,63,160),(256,84,80),(256,84,160))
DESIGN = tuple([("flux",j,16) for j in range(8)]+[("gradient",j,1) for j in (0,2)])
SLOT = 15
PREFIX = (20,50,100,200,500)
SIZES = dict(zero=(),field=(5,4),distance=(5,),choice=(),readout=(8,),action=(8,))


def require(x,reason):
    if not x:
        raise ValueError(reason)


def load(path):
    with np.load(path,allow_pickle=False) as z:
        require(len(z.files)==len(set(z.files)),"Duplicate array")
        return {k:z[k] for k in z.files}


def schema(r,n,h):
    require(set(r)==set(SIZES)|{"initial"} and r["initial"].shape==(n,)
            and r["initial"].dtype==np.float64 and np.isfinite(r["initial"]).all()
            and (r["initial"]>=0).all(),"Invalid trace or initial enstrophy")
    for k,shape in SIZES.items():
        require(r[k].shape==(n,h,*shape) and r[k].dtype==(np.int8 if k=="choice" else np.float64),
                "Incorrect trace field "+k)


def verify(r,n,h):
    """Reconstruct the admissible set and minimize in ascending order with strict replacement."""
    schema(r,n,h)
    x,ref,disp,q,u,ix=(r[k] for k in ("field","zero","distance","readout","action","choice"))
    for values in (x,ref,disp):
        require(not (values<0).any(),"Negative charge")
    require(np.isclose(x[:,0,0,0],ref[:,0],rtol=0.,atol=1.e-10,equal_nan=True).all(),"Mismatched first states")
    require(not np.any(np.isfinite(disp[:,:,0]) & (disp[:,:,0]!=0)),"Zero command changes the successor")
    w=np.arange(4)[None,None,:]+np.arange(h)[None,:,None]<h
    require(np.all(np.where(w[:,:,None,:],0.,x)==0.),"Inactive offsets contain charges")
    qok=np.isfinite(q).all(-1)
    proposal=np.where(qok[...,None],np.minimum(.3,np.maximum(-.3,-q/4)),0.)
    ok=qok & np.isfinite(disp).all(-1) & np.isfinite(x).all((-2,-1))
    best=ref*0.
    command=np.zeros((n,h),np.int8)
    paid=np.empty_like(ref)
    for j in range(5):
        a=j*.25*proposal
        fee=np.sum(a*a,axis=-1)*(.01/8)
        costs=x[:,:,j].copy()
        costs[:,:,0]+=fee
        if j==0:
            baseline=costs.copy()
        total=np.zeros_like(ref)
        goal=np.zeros_like(ref)
        eligible=np.ones((n,h),bool)
        for z in range(4):
            amount,benchmark=costs[:,:,z],baseline[:,:,z]
            total+=amount
            goal+=benchmark
            gain=benchmark-amount
            if z==0:
                gain=gain-(disp[:,:,j]+fee)
            admissible=gain>1.e-9*np.maximum(1.,np.maximum(amount,benchmark))
            if z>0:
                admissible &= goal-total>1.e-9*np.maximum(1.,np.maximum(total,goal))
            eligible &= admissible | ~w[:,:,z]
        ok &= np.isfinite(total)
        replace=(j==0)|(eligible & (total<best))
        command[replace]=j
        best[replace]=total[replace]
    command[~ok]=0
    require(np.array_equal(command,ix),"Incorrect selected fraction")
    require(np.array_equal(u,proposal*(command[...,None]*.25)),"Incorrect applied command")
    chosen=x[np.arange(n)[:,None],np.arange(h)[None,:],ix].copy()
    paid[:]=chosen[:,:,0]
    fee=.01*(u**2).mean(-1)
    chosen[:,:,0]+=fee
    delta=baseline-chosen
    require(not (ok & (delta<0).any(-1)).any(),"Accepted individual increase")
    require(not (ok & (np.cumsum(delta,axis=-1)<0).any(-1)).any(),"Accepted cumulative increase")
    threshold=100*np.maximum(1.,r["initial"][:,None])
    return dict(amount=chosen[:,:,0],field=paid,fee=fee,zero=ref,delta=delta,valid=ok,
                physical=(paid>threshold)|~np.isfinite(paid),
                reference=(ref>threshold)|~np.isfinite(ref),
                readout=~qok|(np.abs(q)>100).any(-1),used=(u!=0).any(-1))


def finite(x):
    return float(x) if np.isfinite(x) else None


def rows(r,mode,j,n,h=500,ends=PREFIX):
    data=verify(r,n,h)
    grid,k,steps=GRIDS[j]
    for t in ends:
        require(0<t<=h,"Invalid horizon")
        take=np.arange(4)[None,:]+np.arange(t)[:,None]<t
        for i in range(n):
            v={a:b[i,:t] for a,b in data.items()}
            base=v["zero"].sum()
            cost=v["amount"].sum()
            good=v["valid"].all() and np.isfinite(cost)
            valid=bool(good and np.isfinite(base) and base>0.)
            daily=v["delta"][:,0].sum()
            total=v["delta"][take].sum()
            bad=v["delta"][take]<0.
            prefixes=np.cumsum(v["delta"],axis=-1)[take]<0.
            gain=100*(base-cost)/base if valid else None
            def rate(x):
                return float(100*x/base) if valid else None
            yield dict(method=mode,grid=grid,cutoff=k,steps=steps,slot=i if n==16 else SLOT,horizon=t,
                       valid=int(valid),cost=float(cost) if good else None,untreated=finite(base),
                       gain=finite(gain) if valid else None,adverse=int(not valid or gain<0),
                       physical=int(v["physical"].any()),untreated_alarm=int(v["reference"].any()),
                       readout_alarm=int(v["readout"].any()),nonzero=int(v["used"].sum()),
                       effort=float(v["fee"].sum()) if good else None,
                       individual_bad=int(bad.sum()) if good else None,
                       cumulative_bad=int(prefixes.sum()) if good else None,
                       immediate_pp=rate(daily),preview_pp=rate(total),
                       reversal=int(valid and gain<0 and daily>0 and total>0 and not bad.any() and not prefixes.any()))


def write(path,records):
    with path.open("x",encoding="ascii",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def result(panel):
    schema(panel,130,500)
    rec=[]
    start=0
    for method,j,n in DESIGN:
        batch={k:v[start:start+n] for k,v in panel.items()}
        rec.extend(rows(batch,method,j,n))
        start+=n
    require(len(rec)==650,"Incomplete replay")
    return rec

def crosscheck(given,parents,starts,grid):
    """Match all fields to the assigned panel and recover how the example was selected."""
    require(starts.shape==(2,32,2,16,32) and starts.dtype==np.uint8,"Unexpected parent identities")
    for i,x in enumerate(given["initial"]):
        h=hashlib.sha256(str((x.dtype,x.shape)).encode()+x.tobytes()).digest()
        require(h==bytes(starts[1,12,1,i]),"Start does not match the parent")
    # The intervention charge array uses the two task axes Jets then Turb.
    # The last two axes carry start indices and per-trajectory statistics.
    require(parents.shape==(2,32,3,9,5,16,12) and grid.shape==(2,32,3,9,16,3),
            "Wrong source array dimensions")
    raw=parents[1,:,:,:,-1]
    v=raw[:,:,1:]
    valid=(grid[1,...,0]<=0)
    z=raw[:,:,:1,:,0]
    event=(valid[:,:,1:] & valid[:,:,:1] & (z>0) & (v[...,0]>z) & np.isfinite(v[...,0])
           & (v[...,2]>0) & (v[...,3]>0) & (v[...,6]==0))
    selected=np.argwhere(event.all((1,2)))
    require(selected.tolist()==[[12,SLOT]],"Selected case differs from full intersection")
    return 100*(1-v[12,:,-1,SLOT,0]/z[12,:,0,SLOT])


def validate_initial(data,panel):
    z=data["initial"]
    amp=z.real**2+z.imag**2
    initial=.5*amp[:,:,0].sum(-1)+amp[:,:,1:].sum((1,2))
    expected=np.r_[np.tile(initial,8),initial[[SLOT,SLOT]]]
    require(np.allclose(expected,panel["initial"],rtol=1.e-11,atol=1.e-13),"Initial enstrophy changed")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(folder):
    return {name:checksum(folder/name) for name in ("trials.npz","fields.npz","reference.csv")}


def compare(expected,actual):
    require(len(expected)==len(actual)==650,"Incomplete comparisons")
    for x,y in zip(expected,actual,strict=True):
        require(x.keys()==y.keys(),"Mismatched columns")
        for k,v in y.items():
            if isinstance(v,float):
                require(x[k]!="" and np.isfinite(v) and np.isclose(v,float(x[k]),rtol=1.e-10,atol=1.e-10),
                        "Changed estimate for "+k)
            else:
                require(x[k]==("" if v is None else str(v)),"Changed count or label for "+k)


def main(source,charges,out=None):
    require(json.loads((source/"inventory.json").read_bytes())==inventory(source),"Changed field file")
    panel=load(source/"trials.npz")
    # Validate the input bytes against the field file used for regeneration.
    import importlib.util
    spec=importlib.util.spec_from_file_location("field_trial",source/"field_trial.py")
    lib=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    require(lib.GRIDS==GRIDS and lib.SLOT==SLOT,"Mismatched grids or selected case")
    given=lib.inputs(source/"fields.npz")
    validate_initial(given,panel)
    with ZipFile(charges) as parent:
        data=load(io.BytesIO(parent.read("panel.npz")))
    previous=crosscheck(given,data["prefixes"],data["identity"],data["alarms"])
    rows_out=result(panel)
    with (source/"reference.csv").open(encoding="ascii",newline="") as f:
        reader=csv.DictReader(f)
        require(reader.fieldnames==list(rows_out[0]),"Unexpected columns")
        compare(list(reader),rows_out)
    if out is not None:
        out.mkdir(parents=True,exist_ok=False)
        write(out/"recomputed.csv",rows_out)
    print("Linked sixteen fields, found the unique selected start and independently checked 65000 choices.")
    print("Original gains in grid order", previous.tolist())
    for r in rows_out:
        if r["horizon"]==500 and r["slot"]==SLOT:
            print(*(r[k] for k in ("method","grid","steps","gain","reversal")))
    return rows_out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--charges",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    opts=cli.parse_args()
    main(Path(__file__).resolve().parent,opts.charges,opts.out)
