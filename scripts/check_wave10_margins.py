"""Regenerate the exact margin ledger and check the three-hidden-coordinate example in PyTorch."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn.functional import relu

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import margins


def forward(p,d,rho):
    a,b,c=p.unbind(-1)
    return torch.stack((relu(a-relu(a+b-(1+2*rho*d))),c,c*0),dim=-1)


def trajectories(h,rho):
    scale=1+2*rho
    d=(h-1)/(h-1+scale**2)
    p=torch.tensor([[1.,0.,scale*d]]*2,dtype=torch.float64)
    total=torch.zeros(2,dtype=p.dtype)
    log=[]
    for _ in range(h):
        y=forward(p,d,rho)
        u=torch.zeros_like(total)
        u[1]=torch.clamp(-p[1,2]/scale,-1.,1.)
        p=y.clone()
        p[:,1]+=u
        stage=.5*p.square().sum(-1)+rho*u.square()
        margins.check(abs(float(p[1,1]+2*rho*u[1]))<1.e-12,"Wrong first derivative")
        margins.check((stage<=.5*y.square().sum(-1)+1.e-14).all(),"Local loss")
        total+=stage
        log.append(torch.cat((p.flatten(),u,stage,total)))
    return torch.stack(log)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    args=p.parse_args()
    root=args.results/"wave10_archive/theory"
    root.mkdir(parents=True,exist_ok=True)
    cert=margins.verify()
    trace=trajectories(500,.01)
    for idx,tag in ((-2,"untreated"),(-1,"greedy")):
        margins.check(abs(float(trace[-1,idx])-cert["positive"][tag]["value"])<1.e-10,
                      "Tensor or fraction mismatch")
    (root/"margins.json").write_text(json.dumps(cert,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print("Exact and tensor agreement", cert["positive"]["ratio"])


if __name__=="__main__":
    main()
