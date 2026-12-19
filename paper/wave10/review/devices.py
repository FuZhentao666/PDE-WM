"""Recount paired accelerator and CPU block decisions directly from their per-start charges."""
from __future__ import annotations

import argparse
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ENVS=("ks","jets","turb")
ARMS=("zero","contrast","state","direct","fir")
TIMES=("first_physical","first_nonfinite","first_latent")
BLOCKS=tuple((511013+137*i,601+2*i) for i in range(32))
TABLES=("blocks","arm_blocks","paired","alarms")
FILES=("cpu.npz",*(k+".csv" for k in TABLES))
ROWS=(480,480,15,15)


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def charges(arrays,task):
    pieces=[]
    for arm in ARMS:
        x=arrays[f"block_{task}_{arm}"]
        need(x.shape==(32,1,256,4) and x.dtype==np.float64,"Wrong primary array")
        pieces.append(x[:,0])
    return np.stack(pieces,axis=1)


def verify(array):
    need(array.shape==(2,32,5,256,4) and array.dtype==np.float64,"Wrong endpoint shape or precision")
    q,t=array[...,0],array[...,1:]
    need(not np.isinf(q).any() and np.all((q>=0)|np.isnan(q)),"Invalid cost encoding")
    need(np.isin(t,[-1,*range(1,501)]).all() and (t[:,:,0,:,2]==-1).all(),"Unrecognized event time")
    z=q[:,:,0:1,:]
    with np.errstate(invalid="ignore",divide="ignore"):
        gain=np.where((z>0)&np.isfinite(q),(z-q)/z*100.,np.nan)
    bad=(t>0).any(axis=-1)|~np.isfinite(gain)
    return gain,bad,t


def check_local(saved,paths,env):
    pieces=[paths[f"cut_{env}_{i}"] for i in (0,10,20,50,100,200,250,500)]
    need(all(x.shape==(32,256,4) and x.dtype==np.float64 for x in pieces),"Wrong withdrawal arrays")
    total=sum(x[...,3] for x in pieces)
    need(np.allclose(saved*500,total,atol=1.e-10,rtol=2.e-8,equal_nan=True) and
         np.array_equal(saved>0,total>0),"Original local savings disagree")
    return float(np.nanmax(np.abs(saved*500-total)))


def changes(values):
    a,b=values
    ok=np.isfinite(a)&np.isfinite(b)
    tests=dict(compared=ok,different=ok&(a!=b),sign_changed=ok&(np.sign(a)!=np.sign(b)),
               positive_lost=ok&(a>0)&(b<=0),positive_gained=ok&(b>0)&(a<=0),
               undefined_gpu=~np.isfinite(a),undefined_cpu=~np.isfinite(b))
    return {k:v.sum(-1) for k,v in tests.items()}


def alarms(flags):
    x,y=flags
    return dict(new_bad=(~x&y).sum(-1),lost_bad=(x&~y).sum(-1))


def criteria(g,bad,saved):
    # The first and second method indices in the charges are untreated and C.
    problem=bad[:,:,0]|bad[:,:,1]
    active=g[:,:,1]
    for k in (0,2,3,4):
        gain=active-g[:,:,k]
        yield "contrast",ARMS[k],gain,problem|bad[:,:,k]|~np.isfinite(gain),0.
    valid=np.isfinite(active)&np.isfinite(saved)
    indicator=np.where(valid,((active<0)&(saved>0)).astype(float),np.nan)
    yield "reversal","majority",indicator,problem|~valid,.5


def interval(estimates,index):
    gpu,cpu=estimates
    raw={"gpu_mean":float(gpu.mean()),"cpu_mean":float(cpu.mean())}
    if not np.isfinite(estimates).all():
        return dict(**raw,delta=None,delta_low=None,delta_high=None)
    paired=cpu-gpu
    lo,hi=np.quantile(np.mean(paired[index],axis=1),(.025,.975))
    return dict(**raw,delta=float(paired.mean()),delta_low=float(lo),delta_high=float(hi))


def tally(task,x,saved,actions,index):
    need(saved.shape==(2,32,256) and saved.dtype==np.float64 and not np.isinf(saved).any(),
         "Missing local comparison")
    need(actions.shape==(2,32,5,32) and actions.dtype==np.uint8,"Missing action hashes")
    g,bad,t=verify(x)
    headers=[dict(environment=task,dataset=d,training_label=k) for d,k in BLOCKS]
    blocks,arm_blocks,sums,arm_sums=[],[],[],[]
    votes=[]
    for i,arm in enumerate(ARMS):
        a,b=bad[:,:,i]
        v=dict(**changes(g[:,:,i]),identical_actions=(actions[0,:,i]==actions[1,:,i]).all(-1),
               gpu_bad=a.sum(1),cpu_bad=b.sum(1),**alarms(bad[:,:,i]))
        for j,key in enumerate(TIMES):
            p,q=t[:,:,i,:,j]
            v[key+"_changed"]=(p!=q).sum(1)
            v[key+"_new"]=((p<0)&(q>0)).sum(1)
            v[key+"_lost"]=((p>0)&(q<0)).sum(1)
        arm_sums.append(dict(environment=task,arm=arm,starts=8192,**{k:int(u.sum()) for k,u in v.items()}))
        arm_blocks.extend(dict(**row,arm=arm,**{k:int(u[j]) for k,u in v.items()}) for j,row in enumerate(headers))
    for left,right,score,invalid,threshold in criteria(g,bad,saved):
        avg=score.mean(axis=2)
        margin=avg-threshold
        losses=invalid.sum(axis=2)
        missing=(~np.isfinite(score)).sum(axis=2)
        win=(losses==0)&(margin>0)&np.isfinite(margin)
        u,v=win
        votes.append(["replication",task,left,right,*map(int,u)])
        meta=dict(left=left,right=right)
        stats=dict(**changes(score),**alarms(invalid))
        for j,row in enumerate(headers):
            rec=dict(**row,**meta,**{k:int(z[j]) for k,z in stats.items()})
            for i,hardware in enumerate(("gpu","cpu")):
                for k,array in (("estimate",avg),("margin",margin),("failure",losses),("invalid",missing),("win",win)):
                    rec[hardware+"_"+k]=float(array[i,j]) if k in ("estimate","margin") else int(array[i,j])
            blocks.append(rec)
        sums.append(dict(environment=task,**meta,unit="proportion" if threshold else "pp",
                         gpu_wins=int(u.sum()),cpu_wins=int(v.sum()),
                         gpu_only=int((u&~v).sum()),cpu_only=int((v&~u).sum()),
                         threshold_changed=int((u.sum()>=26)!=(v.sum()>=26)),
                         gpu_failure=int(losses[0].sum()),cpu_failure=int(losses[1].sum()),
                         **{k:int(z.sum()) for k,z in stats.items()},**interval(avg,index)))
    return (blocks,arm_blocks,sums,arm_sums),votes


def match(table,source,out):
    """Match rows by their keys. Never round a score to decide whether a vote agrees."""
    by=("environment","dataset","training_label","left","right","arm")
    def key(row):return tuple(str(row[k]) for k in by if k in row)
    pool={key(r):r for r in table}
    need(len(pool)==len(table),"Duplicate derived rows")
    with source.open(encoding="ascii",newline="") as f, out.open("x",encoding="ascii",newline="") as g:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        need(len(columns)==len(set(columns)) and set(columns)==set(table[0]),"Changed comparison columns")
        writer=csv.DictWriter(g,fieldnames=columns,lineterminator="\n")
        writer.writeheader()
        for expected in reader:
            k=key(expected)
            need(k in pool,"Extra comparison or wrong key")
            actual=pool.pop(k)
            for label,val in actual.items():
                raw=expected[label]
                if isinstance(val,float) and math.isnan(val):
                    val=actual[label]=None
                if val is None:
                    good=raw==""
                elif isinstance(val,float):
                    good=bool(raw) and math.isfinite(val) and math.isclose(val,float(raw),rel_tol=2.e-8,abs_tol=1.e-10)
                else:
                    good=raw==str(val)
                need(good,f"Mismatch for {source.name}, {k}, {label}")
            writer.writerow(actual)
        need(not pool,"Missing reference rows")


def read(path,file):
    with ZipFile(path) as packet:
        need(packet.namelist().count(file)==1,"Missing parent panel")
        return np.load(BytesIO(packet.read(file)),allow_pickle=False)


def run(root,primary,paths,out):
    inventory=json.loads((root/"inventory.json").read_bytes())
    need(set(inventory)=={"sha256","version","blocks","tasks","arms"} and inventory["version"]==1 and
         inventory["blocks"]==[list(p) for p in BLOCKS] and inventory["tasks"]==list(ENVS)
         and inventory["arms"]==list(ARMS),"Unexpected order of blocks or treatments")
    need(inventory["sha256"]=={k:hashlib.sha256((root/k).read_bytes()).hexdigest() for k in FILES},
         "Changed platform data")
    boot=np.random.default_rng(20261217).integers(32,size=(20000,32))
    votes,discrepancies=[],[]
    records=[[] for _ in TABLES]
    with read(primary,"outcomes.npz") as base,read(paths,"paths.npz") as p,np.load(root/"cpu.npz",allow_pickle=False) as u:
        need(sorted(u.files)==sorted(e+"_"+k for e in ENVS for k in ("charges","saving","actions")),
             "Incomplete CPU archive")
        for e in ENVS:
            saved=u[e+"_saving"]
            discrepancies.append(check_local(saved[0],p,e))
            cpu=u[e+"_charges"]
            need(cpu.shape==(32,5,256,4) and cpu.dtype==np.float64,"Unknown CPU fields")
            joint=np.stack((charges(base,e),cpu))
            tables,rows=tally(e,joint,saved,u[e+"_actions"],boot)
            for target,source in zip(records,tables,strict=True):
                target.extend(source)
            votes.extend(rows)
    need(len(votes)==15 and tuple(map(len,records))==ROWS,"Missing comparisons")
    out.mkdir(parents=True,exist_ok=False)
    for name,table in zip(TABLES,records,strict=True):
        file=name+".csv"
        match(table,root/file,out/file)
    with (out/"original.csv").open("x",encoding="ascii",newline="") as f:
        v=csv.writer(f,lineterminator="\n")
        v.writerow(("family","environment","event_or_left","right",*(f"block_{i}" for i in range(32))))
        v.writerows(votes)
    print("Checked 480 block pairs and 480 treatment records. Largest original saving discrepancy",max(discrepancies))
    print("Decisions crossing the 26-vote threshold",sum(row["threshold_changed"] for row in records[2]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary",type=Path,required=True)
    p.add_argument("--paths",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(Path(__file__).resolve().parent,args.primary,args.paths,args.out)
