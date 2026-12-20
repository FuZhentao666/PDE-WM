"""A complete partition of the remaining uncertain Turb arrivals on old Local histories."""
import time
from pathlib import Path
import torch
import numpy as np
from pde_wm.wave10 import common
from pde_wm import wave10_risk_tail_feedback as f
from pde_wm.wave10_risk_reveal import LIB,KERNEL
from pde_wm.wave10_risk_io import ROOT,entries,digest,read,records
from paper.wave10.review import risk_renew_witness as w, risk_fixed_fft as kernel

LABEL="renewal_development"
BASE="a1d903370a23e09d5a095e97cea76171ea485510"
PILOT={(0,0),(0,5),(0,10)}


def roster(name,parent):
    assert name in ("test","main") and parent==BASE
    items=[]
    for group in ("taudit","guard"):
        joblist=entries(ROOT/"tail18"/group,BASE)
        assert [c for c,_,_ in joblist]==f.roster(group,f.PREFIX)
        for c,path,seq in joblist:
            if c["env"]!="turb" or c["scheme"]!="low":
                continue
            pilot=(c["fit"],c["origin"]) in PILOT
            if pilot!=(name=="test"):
                continue
            a=seq[-1]
            assert a["parent_exit"]["code"]==0 and a["pid"]==a["parent_exit"]["pid"]
            row=records(path)
            q=[493+i for i in range(8) if 8-i-min(w.plan(int(row["age"][i,0]),8-i))>=2]
            if q:
                src=dict(group=group,job=path.parent.name,attempt=a["attempt"],records=a["records"],
                         summary=a["summary"],revision=BASE,config=digest(c))
                items.append(dict(role=LABEL,env="turb",stage=name,backend="cpu",fit=c["fit"],origin=c["origin"],
                                  periods=q,scheme="low",trace=src,kernel=KERNEL,
                                  precision="held adjoint complex128, extremes Q54 and Z144"))
    assert len(items)==(3 if name=="test" else 33)
    return sorted(items,key=lambda v:(-len(v["periods"]),v["fit"],v["origin"]))


def old(c):
    link=c["trace"]
    path=ROOT/"tail18"/link["group"]/link["job"]/link["attempt"]
    assert path.resolve().is_relative_to((ROOT/"tail18"/link["group"]).resolve())
    assert common.sha(path/"records.pt")==link["records"] and common.sha(path/"summary.json")==link["summary"]
    assert read(path/"status.json")["git"]==link["revision"]==BASE
    q=read(path/"summary.json")
    cfg=q["config"]
    assert digest(cfg)==link["config"] and all(c[k]==cfg[k] for k in ("scheme","env","fit","origin"))
    data=records(path)
    assert q["hashes"]==common.hashes(data)
    h,src=f.load(cfg)
    return h,{k:v.numpy() for k,v in data.items()},src


def execute(c,target):
    assert c["kernel"]==common.sha(LIB)==KERNEL
    transform=kernel.Transform(LIB)
    x,h,meta=old(c)
    j=c["origin"]
    op=f.cpu.Flux(64,21,1000.,.0025)
    state,_,maps=f.lift(x,j,op,21)
    jets=w.z.a.field(x["jets"].numpy())
    data=[]
    fields=[]
    tic=time.perf_counter()
    for i in range(8):
        t=493+i
        u=h["action"][i,0]
        v=h["future"][i]
        age=int(h["age"][i,0])
        if t in c["periods"]:
            info,base=w.point(state,op,maps,jets,u,v,age,8-i,transform)
            audit=w.audit(info,v)
            data.append(dict(t=t,**info,**audit))
            q=np.concatenate([state[:22,:22],state[-21:,:22]])
            fields.append(np.stack([q.real,q.imag]))
            assert abs(info["held"]-h["hold"][i,0])<1.e-10
            print("period",t,"dates",len(w.plan(age,8-i)),"time",round(time.perf_counter()-tic,2),flush=True)
        else:
            base=f.b.constant(op,40,state,maps,u,v,1)
        assert abs(base["cost"][0]-h["immediate"][i,0])<1.e-10
        state=base["states"][0][int(h["accepted"][i,0])]
    assert [v["t"] for v in data]==c["periods"]
    arrays={"arrivals":torch.from_numpy(np.stack(fields))}
    modules=(w,w.z,w.z.a,w.z.m,w.z.v,f.b,f.cpu,kernel)
    sources=[Path(__file__),kernel.SOURCE]+[Path(m.__file__) for m in modules]
    return arrays,dict(config=c,source=meta["source"]["input_id"],modules={p.name:common.sha(p) for p in sources},
                       results=common.hashes(arrays),audit=data,receipt=digest(data))
