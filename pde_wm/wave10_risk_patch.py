"""Cover both angles and the full amplitude of a continuous renewal in the selected four Turb histories."""
from pathlib import Path

from itertools import product
import torch

from paper.wave10.review import risk_renew_patch as patch, risk_fixed_fft as kernel
from pde_wm import wave10_risk_renew as parent
from pde_wm.wave10_risk_io import ROOT,entries,read,records,digest
from pde_wm.wave10.common import hashes,sha

LABEL="continuous_development"
VER="93419bd90db68bcb74378221d289367e4074556e"


def roster(name,revision):
    assert name in ("corner","rest") and revision==VER
    cases=[]
    count=skipped=0
    for stage in ("test","main"):
        data=entries(ROOT/"renew24"/stage,VER)
        assert [x for x,_,_ in data]==parent.roster(stage,parent.BASE)
        for c,path,seq in data:
            last=seq[-1]
            assert last["pid"]==last["parent_exit"]["pid"] and last["parent_exit"]["code"]==0
            info=read(path/"summary.json")
            assert c==info["config"] and digest(info["audit"])==info["receipt"]
            for i,a in enumerate(info["audit"]):
                if a["L"]-min(parent.w.plan(a["age"],a["L"]))!=2:
                    continue
                count+=1
                if not a["opposite"]:
                    skipped+=1
                    continue
                ref=dict(job=path.parent.name,attempt=last["attempt"],config=digest(c),revision=VER,
                         summary=last["summary"],records=last["records"],group=stage,index=i)
                for y,x in product(range(patch.PARTS),repeat=2):
                    if (y==x==0)!=(name=="corner"):
                        continue
                    cases.append(dict(env="turb",scheme="low",role=LABEL,backend="cpu",kernel=parent.KERNEL,
                                     stage=name,fit=c["fit"],origin=c["origin"],t=a["t"],source=ref,y=y,x=x,
                                     precision="Q54 Z144 shifted 8 by 8 arcs, degrees 4 and 3"))
    assert count==38 and skipped==34 and len(cases)==(4 if name=="corner" else 252)
    return sorted(cases,key=lambda x:(x["y"],x["x"],x["fit"],x["origin"],x["t"]))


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
    assert report["audit"][link["index"]]["t"]==c["t"] and min(dates)==L-2
    source=records(p)
    assert hashes(source)==report["results"]
    raw=source["arrivals"][link["index"]]
    a,b=raw.numpy()
    field=parent.w.flow.unpack((a+1j*b)[None],64,21)[0]
    assert dates==[L-2,L-1,L]
    jets=patch.z.a.field(h["jets"].numpy())
    u=y["action"][i,0]
    result=patch.boxes(field,jets,u,v,L,c["y"],c["x"],kernel.Transform(parent.LIB))
    data=dict(signs=torch.tensor(patch.audit(result,v,u)))
    modules=(parent,parent.w,patch,patch.high,patch.law,patch.z,patch.z.a,patch.z.m,patch.z.v,kernel)
    files=[Path(__file__),kernel.SOURCE]+[Path(x.__file__) for x in modules]
    return data,dict(config=c,results=hashes(data),receipt=digest(result),proof=result,
                     modules={path.name:sha(path) for path in files},input=hashes(dict(row=raw)))
