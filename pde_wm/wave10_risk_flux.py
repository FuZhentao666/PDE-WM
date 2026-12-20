"""Extracting only fixed controls and physical inputs to the historical continuation audit."""
from pathlib import Path

import numpy as np
import torch
from pde_wm import wave10_risk_futures as future
from pde_wm.wave10 import common
from pde_wm.wave10_risk_io import ROOT,entries,read,records,digest
from paper.wave10.review import risk_future_flux as flux

SOURCE="52baac2b65a397ef310c77ba69a878edb237cfcd"
BASIC=("low","time","wide","fine","full")


def roster(name,parent=None):
    assert name in ("demo","replay") and not parent
    pilot=name=="demo"
    group="probe" if pilot else "suffix"
    jobs=entries(ROOT/"future14"/group,SOURCE)
    assert [q[0] for q in jobs]==future.roster(group)
    selected=[(c,p,z) for c,p,z in jobs if pilot or c["origin"]<2]
    assert len(selected)==(2 if pilot else 12)
    tasks=[]
    for scheme in reversed((*BASIC,"ultra","ultra_full") if pilot else BASIC):
        for c,p,a in selected:
            assert a[-1]["parent_exit"]["code"]==0 and a[-1]["parent_exit"]["pid"]==a[-1]["pid"]
            tasks.append(dict(stage="replay",role="flux_development",backend="cpu",precision="complex128 flux",
                       env=c["env"],fit=c["fit"],scheme=scheme,origin=c["origin"],stop=c["stop"],source=group,
                       job=p.parent.name,attempt=p.name,original_config=digest(c),
                       records=a[-1]["records"],summary=a[-1]["summary"],revision=SOURCE))
    return tasks


def transfer(c):
    group=c["source"]
    assert group in ("probe","suffix") and c["revision"]==SOURCE
    folder=ROOT/"future14"/group
    p=folder/c["job"]/c["attempt"]
    assert p.resolve().is_relative_to(folder.resolve())
    assert common.sha(p/"records.pt")==c["records"] and common.sha(p/"summary.json")==c["summary"]
    old=read(p.parent/"config.json")
    assert digest(old)==c["original_config"] and all(old[k]==c[k] for k in ("env","fit","origin","stop"))
    assert old["variant"]=="base" and old["periods"]==[50] and old["n"]==64 and old["horizon"]==500
    meta=read(p/"summary.json")
    y=records(p)
    assert common.hashes(y)==meta["hashes_out"]
    i=old["origin"]
    bank,proof=future.panel.input_bank(old)
    assert proof==meta["source"]
    fp=future.raw(old,proof)
    assert torch.equal(fp[50:old["stop"]],y["continuation"][0])
    assert torch.equal(future.renew(fp[:50],old["draws"],old["future_seed"],old["stop"])[:4],
                       y["continuation"][1:5])
    arrays=dict(initial=bank["initial"][i:i+1],jets=bank["jets"],control=y["executed"][:49,0],
                action=y["action"][49,0],before=fp[:50],after=y["continuation"][:5])
    q={k:v.numpy() for k,v in arrays.items()}
    flux.input_checks(q)
    return q,y,common.hashes(arrays)


def execute(c,target):
    assert c["role"]=="flux_development" and c["stage"]=="replay"
    q,y,proof=transfer(c)
    data=flux.trial(q,c["env"],c["scheme"],True)
    d,ok=flux.audit(data)
    old=torch.stack([y[t][:,:5] for t in ("baseline","candidate","align","square")],-1)
    direct=(old[:,:,1]-old[:,:,0]).cumsum(0).numpy()+.01*np.square(q["action"]).mean()
    assert np.isfinite(d[ok]).all()
    rows={k:torch.from_numpy(a) for k,a in data.items()}
    rows.update(valid=torch.from_numpy(ok),delta=torch.from_numpy(d),original=old,reference=torch.from_numpy(direct))
    result=dict(input_ids=proof,output_ids=common.hashes(rows),config=c,origin=common.tensor_id(old),
                invalid=int((~ok[-1]).sum()),steps=int(data["steps"]),source=common.sha(Path(flux.__file__)),
                solver=common.sha(Path(flux.flow.__file__)))
    return rows,result
