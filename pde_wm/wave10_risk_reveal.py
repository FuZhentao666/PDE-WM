"""Conditional reveal diagnostic. See WAVE10_RISK_REVEAL.md."""
from pathlib import Path
import torch
import numpy as np
from paper.wave10.review import risk_reveal as r, risk_fixed_fft as kernel
from pde_wm.wave10.common import hashes,sha
from pde_wm.wave10_risk_io import ROOT,read,entries,digest,records

INPUT=ROOT/"reduced"/"flux_demo168"/"jets.npz"
STUDY=ROOT/"reveal20"
LIB=STUDY/"build"/"fixed.so"
ORIGINAL="6012923280b4f08a97a206d55501ceb7b5a0eb939e06badcc3042e7519d18131"
KERNEL="9f2c52a9462c5f5453e3c0b6c9bba73eb86c7f4e51a298c18e31f4f26bb51d03"
BATCH=4


def read_old():
    [(cfg,path,chain)]=entries(ROOT/"angle19"/"initial",r.VERSION)
    meta=read(path/"summary.json")
    assert chain[-1]["parent_exit"]["code"]==0 and cfg["cell"]==-1
    assert meta["config"]==cfg and sha(INPUT)==cfg["source"]==r.a.SOURCE
    d=meta["audit"]
    assert digest(d)==meta["receipt"]==ORIGINAL
    r.a.check(d,-1)
    return d


def transfer(revision):
    [(c,path,chain)]=entries(STUDY/"origin",revision)
    assert [c]==roster("origin")
    s=chain[-1]
    assert s["parent_exit"]["code"]==0 and s["parent_exit"]["pid"]==s["pid"]
    link=dict(job=path.parent.name,revision=revision,attempt=path.name,records=s["records"],
              summary=s["summary"],config=digest(c))
    meta=read(path/"summary.json")
    x=records(path)
    assert hashes(x)==meta["results"] and meta["config"]==c
    head=meta["head"]
    assert head==read_old()["trace"][58]
    w=x["state"].numpy()
    assert head["state"]==r.a.emit(58,w,[],[],0)["state"]
    return link,w,head


def roster(name,parent=None):
    assert name in ("origin","verify","draw") and (parent is None)==(name=="origin")
    ref=transfer(parent)[0] if parent else None
    rows=[[]] if name=="origin" else [[0]] if name=="verify" else [
        list(range(k,min(k+BATCH,r.GROUPS))) for k in range(1,r.GROUPS,BATCH)]
    return [dict(role="reveal_development",stage=name,backend="cpu",env="jets",start=63,
                 precision="fixed int64 Q54, signed 128-bit products, scalar Z144",scheme="low",clock=[50,58,100],
                 indices=ids,streams=[r.seed(i,0) for i in ids],parent=ref,source=r.a.SOURCE,
                 kernel=KERNEL,labels=list(r.LABELS),old=ORIGINAL) for ids in rows]


def execute(c,target):
    assert c["kernel"]==sha(LIB)==KERNEL
    op=kernel.Transform(LIB)
    q=r.a.phase.read(INPUT,"jets")
    source={}
    for module in (r,r.a,r.m,r.v,r.wide,kernel):
        source[Path(module.__file__).name]=sha(Path(module.__file__))
    source["risk_rkguard.py"]=sha(Path(r.__file__).with_name("risk_rkguard.py"))
    source[kernel.SOURCE.name]=sha(kernel.SOURCE)
    if c["stage"]=="origin":
        kernel.parity(op)
        w,head=r.initial(q,read_old(),op)
        data=dict(state=torch.from_numpy(w))
        return data,dict(config=c,source_code=source,head=head,results=hashes(data),version=str(np.__version__))
    link,w,head=transfer(c["parent"]["revision"])
    assert link==c["parent"]
    output=[]
    for i in c["indices"]:
        d=r.run_one(i,q,w,head,op,True)
        r.check(d,head)
        output.append(d)
    trace=torch.from_numpy(np.frombuffer(r.encode(output),dtype=np.uint8).copy())
    data={"trace":trace}
    return data,dict(config=c,results=hashes(data),source_code=source,version=str(np.__version__),
                     groups=len(output),receipt=digest(output))
