"""Partial-information pressure test on every old Turb pulse with at least two unknown periods."""
from pathlib import Path

import torch

from paper.wave10.review import risk_cube as cube, risk_fixed_fft as kernel
from pde_wm import wave10_risk_renew as parent
from pde_wm.wave10_risk_io import ROOT,entries,read,records,digest
from pde_wm.wave10.common import hashes,sha

LABEL="coordinate_development"
VER="93419bd90db68bcb74378221d289367e4074556e"


def roster(name,revision):
    assert name=="corners" and revision==VER
    cases=[]
    for stage in ("test","main"):
        data=entries(ROOT/"renew24"/stage,VER)
        assert [x for x,_,_ in data]==parent.roster(stage,parent.BASE)
        for c,path,seq in data:
            last=seq[-1]
            assert last["pid"]==last["parent_exit"]["pid"] and last["parent_exit"]["code"]==0
            info=read(path/"summary.json")
            assert c==info["config"] and digest(info["audit"])==info["receipt"]
            for i,a in enumerate(info["audit"]):
                ref=dict(job=path.parent.name,attempt=last["attempt"],config=digest(c),revision=VER,
                         summary=last["summary"],records=last["records"],group=stage,index=i)
                cases.append(dict(env="turb",scheme="low",role=LABEL,backend="cpu",kernel=parent.KERNEL,
                                  stage=name,fit=c["fit"],origin=c["origin"],t=a["t"],source=ref,
                                  precision="Q54 Z144 no future input, paired constant drivers"))
    assert len(cases)==143
    return sorted(cases,key=lambda x:(x["t"],x["fit"],x["origin"]))


def execute(c,target):
    link=c["source"]
    p=ROOT/"renew24"/link["group"]/link["job"]/link["attempt"]
    assert p.resolve().is_relative_to((ROOT/"renew24"/link["group"]).resolve())
    assert sha(p/"records.pt")==link["records"] and sha(p/"summary.json")==link["summary"]
    assert sha(parent.LIB)==parent.KERNEL==c["kernel"]
    assert read(p/"status.json")["git"]==VER==link["revision"]
    report=read(p/"summary.json")
    cfg=report["config"]
    assert digest(cfg)==link["config"] and all(c[k]==cfg[k] for k in ("fit","origin","scheme","env"))
    h,y,_=parent.old(cfg)
    i=c["t"]-493
    L=8-i
    v=y["future"][i]
    dates=parent.w.plan(int(y["age"][i,0]),L)
    assert report["audit"][link["index"]]["t"]==c["t"] and min(dates)<=L-2
    source=records(p)
    assert hashes(source)==report["results"]
    raw=source["arrivals"][link["index"]]
    a,b=raw.numpy()
    field=parent.w.flow.unpack((a+1j*b)[None],64,21)[0]
    jets=parent.w.z.a.field(h["jets"].numpy())
    original=report["audit"][link["index"]]
    status=parent.w.audit(original,v)
    assert all(original[k]==a for k,a in status.items())
    result=cube.prove(field,jets,y["action"][i,0],v,original,kernel.Transform(parent.LIB))
    bounds=cube.inspect(original,result,y["action"][i,0])
    signs=[-2 if b is None else int(b[0]>0)-int(b[1]<0) for b in bounds]
    data=dict(signs=torch.tensor([signs[k] for k in result["labels"]]))
    modules=(parent,parent.w,cube,parent.w.z,parent.w.z.a,parent.w.z.m,parent.w.z.v,kernel)
    files=[Path(__file__),kernel.SOURCE]+[Path(x.__file__) for x in modules]
    return data,dict(config=c,results=hashes(data),receipt=digest(result),proof=result,
                     modules={path.name:sha(path) for path in files},input=hashes(dict(row=raw)))
