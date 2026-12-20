"""Refine the last six inconclusive two-period decisions. Reuse their existing late terms."""
from pathlib import Path

from itertools import product
import torch

from paper.wave10.review import risk_renew_patch as patch, risk_fixed_fft as kernel
from pde_wm import wave10_risk_renew as parent
from pde_wm.wave10_risk_io import ROOT,entries,read,records,digest
from pde_wm.wave10.common import hashes,sha

from pde_wm import wave10_risk_two as old

LABEL="refined_development"
VER="13167c5bbe232b94982b090ff6ee9419f9c40562"


def roster(name,revision):
    assert name=="refine" and revision==VER
    data=entries(ROOT/"two25"/"both",VER)
    assert [x for x,_,_ in data]==old.roster("both",old.VER)
    cases=[]
    for c,path,seq in data:
        a=seq[-1]
        assert a["pid"]==a["parent_exit"]["pid"] and a["parent_exit"]["code"]==0
        info=read(path/"summary.json")
        assert c==info["config"] and digest(info["proof"])==info["receipt"]
        x=records(path)
        assert info["results"]==hashes(x)
        if int(x["signs"][-1])!=0:
            continue
        assert int(x["signs"][1])==0
        assert int(x["signs"][2])!=0 or len(info["proof"]["dates"])==1
        ref=dict(job=path.parent.name,attempt=a["attempt"],config=digest(c),revision=VER,
                 summary=a["summary"],records=a["records"])
        for y,x in product(range(patch.PARTS),repeat=2):
            cases.append(dict(c,role=LABEL,stage=name,y=y,x=x,prior=ref,
                              precision="Q54 Z144 shifted 8 by 8 arcs, earliest date order 4"))
    assert len(cases)==384
    return sorted(cases,key=lambda x:(x["y"],x["x"],x["fit"],x["origin"],x["t"]))


def execute(c,target):
    q=c["prior"]
    b=ROOT/"two25"/"both"/q["job"]/q["attempt"]
    assert b.resolve().is_relative_to((ROOT/"two25"/"both").resolve())
    assert sha(b/"records.pt")==q["records"] and sha(b/"summary.json")==q["summary"]
    assert read(b/"status.json")["git"]==VER==q["revision"]
    prior=read(b/"summary.json")["config"]
    assert digest(prior)==q["config"] and c["source"]==prior["source"]
    link=c["source"]
    p=ROOT/"renew24"/link["group"]/link["job"]/link["attempt"]
    assert p.resolve().is_relative_to((ROOT/"renew24"/link["group"]).resolve())
    assert sha(p/"records.pt")==link["records"] and sha(p/"summary.json")==link["summary"]
    assert sha(parent.LIB)==parent.KERNEL==c["kernel"]
    assert read(p/"status.json")["git"]==old.VER==link["revision"]
    report=read(p/"summary.json")
    cfg=report["config"]
    assert digest(cfg)==link["config"] and all(c[k]==cfg[k] for k in ("fit","origin","scheme","env"))
    h,y,_=parent.old(cfg)
    i=c["t"]-493
    L=8-i
    v=y["future"][i]
    dates=parent.w.plan(int(y["age"][i,0]),L)
    assert report["audit"][link["index"]]["t"]==c["t"] and min(dates)==L-2
    source=records(p)
    assert hashes(source)==report["results"]
    raw=source["arrivals"][link["index"]]
    a,b=raw.numpy()
    field=parent.w.flow.unpack((a+1j*b)[None],64,21)[0]
    jets=patch.z.a.field(h["jets"].numpy())
    u=y["action"][i,0]
    transform=patch.high.partition(kernel.Transform(parent.LIB))
    start=patch.z.prefix(field,jets,u,v,L-2,transform)
    center=patch.center(v,c["y"],c["x"])
    try:
        result=patch.response(start,center,2,transform)
    except ValueError as exc:
        result=dict(failed=str(exc),length=2)
    result.update(y=c["y"],x=c["x"],L=L)
    code=-2 if "failed" in result else int(result["lower"]>0)-int(result["upper"]<0)
    data=dict(signs=torch.tensor([code]))
    modules=(parent,parent.w,patch,patch.high,patch.law,patch.z,patch.z.a,patch.z.m,patch.z.v,kernel)
    files=[Path(__file__),kernel.SOURCE]+[Path(x.__file__) for x in modules]
    return data,dict(config=c,results=hashes(data),receipt=digest(result),proof=result,
                     modules={path.name:sha(path) for path in files},input=hashes(dict(row=raw)))
