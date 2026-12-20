"""Independent development pairing with the existing v11 C proposal path as reference."""
import argparse
from pathlib import Path

import numpy as np
import torch

from pde_wm.wave10.common import hashes
from pde_wm import wave10_risk_direction as study
from pde_wm.wave10_risk_io import ROOT,entries,records,read
from pde_wm.wave10_risk_summary import ENDS,combine,seal,fingerprint
from scripts.reduce_wave10_risk_control import point
from scripts.reduce_wave10_risk_crossmodel import RUN as CROSS
from paper.wave10.review.risk_tables import require

RUN="008ed811242fd2ee51d0820d4e4c53616bbb1d35"


def one(c,m,x,parent,y):
    require(all(m[k]==parent[k] for k in ("source","fit","weights","solver","hashes")),
            "different direction parent")
    require(study.audit(c,x)==m["check"] and
            m["stored"]==hashes({k:v for k,v in x.items() if k!="timings"}),"changed direction")
    require(study.cross.audit(dict(c,stage="crossmodel",arms=list(study.cross.ARMS)),y)==parent["check"],
            "changed original")
    require(parent["arms"][-1]=="preview_full","wrong comparator")
    torch.testing.assert_close(x["zero"],y["zero"],atol=1.e-8,rtol=2.e-10)
    for k in ("proposal","y"):
        torch.testing.assert_close(x[k][0,0],y[k][0,-1],atol=1.e-6,rtol=1.e-6)
    torch.testing.assert_close(x["probe"][0,0],y["score"][0,-1],atol=2.e-6,rtol=2.e-6)
    merged={k:torch.cat((y[k][:,-1:],x[k]),1) for k in (
        "cost","action","physical","latent","bad","fee")}
    merged.update(zero=x["zero"],reference=x["reference"])
    endpoint=point(merged)
    u=x["proposal"].numpy()
    v=x["truth"].numpy()
    a=np.linalg.norm(u,axis=-1)
    b=np.linalg.norm(v,axis=-1)
    uv=(u*v).sum(-1)
    small=np.minimum(a,b)
    def scaled(z,n):
        return z*np.divide(small,n,where=n>0,out=np.zeros_like(n))[...,None]
    alt=np.stack((scaled(u,a)[:,0],scaled(v,b)[:,1],v[:,2],
                  np.where(uv[:,3,:,None]<0,-u[:,3],u[:,3])),1)
    np.testing.assert_allclose(alt,x["origin"].numpy(),atol=1.e-12,rtol=1.e-12)
    post=x["code"].numpy()[...,None]*alt/4
    np.testing.assert_allclose(post,x["action"].numpy(),atol=1.e-12,rtol=1.e-12)
    data=dict(code=torch.cat((y["code"][:,-1:],x["code"]),1).numpy().astype(np.int8),
              time=torch.stack([y["timings"]["preview_full"]]+[x["timings"][k] for k in study.ARMS]).numpy(),
              bypass=x["read_bad"][:,2].numpy(),privileged_alarm=x["field_alarm"].numpy(),
              failed=x["bad"].numpy(),probe=x["probe"].numpy(),
              u_norm=a,v_norm=b,inner=uv,menu_length=np.linalg.norm(alt,axis=-1))
    return dict(**endpoint,**data)


def collect(out):
    for name in ("v12_direction","v11_crossmodel"):
        close=ROOT/"logs"/(name+".exit")
        require(close.is_file() and close.read_text().split()[0]=="0","incomplete")
    jobs=entries(ROOT/"v12/direction",RUN)
    ref=entries(ROOT/"v11/crossmodel",CROSS)
    require([c for c,_,_ in jobs]==study.config("direction"),"job inventory")
    blocks,receipts=[],[]
    for new,old in zip(jobs,ref,strict=True):
        c,p,_=new
        d,q,_=old
        require(dict(d,stage="direction",arms=list(study.ARMS))==c,"missing parent")
        m=read(p/"summary.json")
        data=one(c,m,records(p),read(q/"summary.json"),records(q))
        blocks.append(data)
        counts={k:m[k] for k in ("period_steps","paid","forecast","probes")}
        receipts.append(dict(**fingerprint(new),source=fingerprint(old),check=m["check"],
                             account=counts,elapsed=m["elapsed"]))
        print(p.parent.name,m["check"],flush=True)
    seal(out,combine(blocks),dict(label="direction",jobs=receipts,ends=ENDS,arms=list(study.MENUS),
                                 periods=c["periods"],execution=RUN,parent=CROSS))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    collect(cli.parse_args().out)
