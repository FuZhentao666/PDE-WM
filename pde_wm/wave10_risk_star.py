"""Use the released renewal and binary menus only to identify incomplete depth lower bounds."""
from pathlib import Path

import torch
from paper.wave10.review import risk_star as star, risk_fixed_fft as kernel
from pde_wm import wave10_risk_cube as cube
from pde_wm.wave10_risk_io import ROOT,entries,read,records,digest
from pde_wm.wave10.common import hashes,sha

parent,w=cube.parent,star.w
LABEL="star_development"
VER=cube.VER
BINARY="00e09d5fdef8f6e6de9db408a927a3a46a80d6c5"
PILOT={(0,0,493),(0,10,495)}
MODE="Q54 Z144 oriented stars at independent coordinates"


def roster(name,revision):
    assert name in ("pilot","stars") and revision==VER
    design=cube.roster("corners",VER)
    jobs=entries(ROOT/"cube26"/"corners",BINARY)
    cases=[]
    for c,(config,path,attempts) in zip(design,jobs,strict=True):
        assert config==c and attempts[-1]["parent_exit"]["code"]==0
        signs=records(path)["signs"]
        used=star.dependencies(signs.numpy())
        if not used:
            continue
        k=c["fit"],c["origin"],c["t"]
        ref=c["source"]
        source=ROOT/"renew24"/ref["group"]/ref["job"]/ref["attempt"]/"summary.json"
        assert sha(source)==ref["summary"]
        p=read(source)["audit"][ref["index"]]
        assert p["opposite"] and p["t"]==k[2]
        if len(used)<len(star.active(p)) and (k in PILOT)==(name=="pilot"):
            cases.append(dict(c,role=LABEL,precision=MODE,stage=name))
    assert len(cases)==(2 if name=="pilot" else 31)
    return cases


def execute(c,target):
    ref=c["source"]
    path=ROOT/"renew24"/ref["group"]/ref["job"]/ref["attempt"]
    assert path.resolve().is_relative_to((ROOT/"renew24").resolve())
    assert read(path/"status.json")["git"]==ref["revision"]==VER
    assert sha(path/"records.pt")==ref["records"] and sha(path/"summary.json")==ref["summary"]
    assert sha(parent.LIB)==parent.KERNEL==c["kernel"]
    info=read(path/"summary.json")
    cfg=info["config"]
    assert digest(cfg)==ref["config"] and all(c[k]==cfg[k] for k in ("fit","origin","scheme","env"))
    h,y,_=parent.old(cfg)
    i=c["t"]-493
    v,u=y["future"][i],y["action"][i,0]
    p=info["audit"][ref["index"]]
    assert p["opposite"] and p["t"]==c["t"] and p["L"]==8-i
    assert all(p[k]==x for k,x in w.audit(p,v).items())
    record=records(path)
    assert hashes(record)==info["results"]
    raw=record["arrivals"][ref["index"]]
    a,b=raw.numpy()
    field=w.flow.unpack((a+1j*b)[None],64,21)[0]
    maps=w.flow.unpack(h["jets"].numpy(),64,21)
    jets=w.z.a.field(h["jets"].numpy())
    result=star.prove(field,jets,maps,u,v,p,kernel.Transform(parent.LIB))
    data=dict(flags=torch.tensor(star.check(result,p,u)))
    modules=(parent,w,star,w.z,w.z.a,w.z.m,w.z.v,kernel,w.b,w.flow)
    files=[Path(__file__),kernel.SOURCE]+[Path(x.__file__) for x in modules]
    return data,dict(config=c,results=hashes(data),receipt=digest(result),proof=result,
                     modules={path.name:sha(path) for path in files},input=hashes(dict(row=raw)))
