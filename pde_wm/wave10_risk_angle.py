"""Jobs for one continuous conditional angle. No model fitting or blind-family access."""
import json
from pathlib import Path
import torch
from paper.wave10.review import risk_angle as a
from pde_wm.wave10.common import hashes,sha
from pde_wm.wave10_risk_io import ROOT,read,entries,digest,records

ARTIFACT = ROOT/"reduced"/"flux_demo168"/"jets.npz"
GROUPS = {"initial":[-1],"edges":[0,63],"cells":list(range(1,63))}


def parent_data(revision):
    [(c,path,attempts)] = entries(ROOT/"angle19"/"initial",revision)
    assert [c]==roster("initial")
    status=attempts[-1]
    assert status["parent_exit"]["code"]==0 and status["pid"]==status["parent_exit"]["pid"]
    receipt=dict(job=path.parent.name,revision=revision,attempt=path.name,
                 records=status["records"],summary=status["summary"],config=digest(c))
    x=records(path)
    info=read(path/"summary.json")
    assert info["output_ids"]==hashes(x) and info["config"]==c
    w=x["prefix"].numpy()
    meta=info["audit"]
    a.verify_field(w,a.check(meta,-1))
    return receipt,(w,meta)


def roster(name,parent=None):
    assert name in GROUPS and (parent is None)==(name=="initial")
    info=None if name=="initial" else parent_data(parent)[0]
    return [dict(env="jets",stage=name,cell=j,degree=2 if j>=0 else 0,source=a.SOURCE,backend="cpu",
                 precision="int64 Q54, arbitrary precision Z144",role="angle_development",
                 parent=info,scheme="low",start=63,horizon=100,first=83,last=91) for j in GROUPS[name]]


def execute(c,target):
    q=a.phase.read(ARTIFACT,"jets")
    j=c["cell"]
    assert j in GROUPS[c["stage"]]
    if j<0:
        w,meta=a.history(q,progress=True)
        a.verify_field(w,a.check(meta,-1))
        state=dict(prefix=torch.from_numpy(w))
    else:
        receipt,origin=parent_data(c["parent"]["revision"])
        assert c["parent"]==receipt
        meta=a.continue_from(q,origin,j,progress=True)
        a.check(meta,j)
        state={}
    raw=json.dumps(meta,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    state["trace"]=torch.tensor(list(raw),dtype=torch.uint8)
    sources={}
    for module in (a,a.v,a.m):
        sources[Path(module.__file__).name]=sha(Path(module.__file__))
    sources["risk_rkguard.py"]=sha(Path(a.__file__).with_name("risk_rkguard.py"))
    return state,dict(config=c,output_ids=hashes(state),source_code=sources,audit=meta,receipt=digest(meta))
