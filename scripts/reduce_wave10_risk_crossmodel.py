"""Release only the completed v11 model comparisons and check their archived input parents."""
import argparse
from pathlib import Path

import numpy as np
import torch

from pde_wm.wave10.common import hashes
from pde_wm import wave10_risk_crossmodel as study
from pde_wm.wave10_risk_io import ROOT,entries,records,read
from pde_wm.wave10_risk_summary import ENDS,combine,seal,fingerprint
from scripts.reduce_wave10_risk_control import PLAN,point
from paper.wave10.review.risk_tables import require

RUN="c44d53bfe18c5d516809250097d2d735d2e0c726"


def verify_parent(c,m,x,old,y):
    """Compare input identity exactly. Report any sensitivity to decision batch width."""
    n=c["n"]
    src=m["source"]
    ref=old["source"]
    require(src["input_id"]==ref["input_id"] and src["starts"]==ref["starts"][:n]
            and src["projected"]==ref["projected"][:n] and src["inputs"]==ref["inputs"]
            and m["fit"]==old["fit"] and m["weights"]==old["weights"] and m["solver"]==old["solver"],
            "different parent or observer")
    require(src["subset"]==[0,n,500] and src["parent_shape"]==[64,500],"subset")
    k=old["arms"].index("menu_zero_2")
    a=y["action"][:,k,:n]
    b=x["action"][:,0]
    torch.testing.assert_close(y["initial"][:n],x["initial"],rtol=1.e-10,atol=1.e-11)
    torch.testing.assert_close(y["y"][0,k,:n],x["y"][0,0],rtol=1.e-6,atol=1.e-6)
    torch.testing.assert_close(y["zero"][0,:n],x["zero"][0],rtol=2.e-10,atol=1.e-10)
    return dict(parent_choice=y["code"][:,k,:n].numpy().astype("int8"),
                parent_valid=(~y["bad"][:,k,:n].any(0)).numpy(),
                parent_cost=y["cost"][:,k,:n].sum(0).numpy(),parent_zero=y["zero"][:,:n].sum(0).numpy(),
                action_delta=(a-b).abs().amax(-1).numpy(),
                zero_delta=(y["zero"][:,:n]-x["zero"]).abs().amax(0).numpy())


def collect(out):
    for name in ("v11_crossmodel","v3_planning"):
        close=ROOT/"logs"/(name+".exit")
        require(close.is_file() and close.read_text().split()[0]=="0","missing close receipt")
    new=entries(ROOT/"v11/crossmodel",RUN)
    old=entries(ROOT/"v3/planning",PLAN)
    require([c for c,p,s in new]==study.config("crossmodel"),"unassigned development task")
    rows,meta=[],[]
    for j,(w,v) in enumerate(zip(new,old,strict=True)):
        c,p,_=w
        b,f,_=v
        require(all(c[k]==b[k] for k in ("env","fit","noise","initial")),"wrong pair")
        m,x=read(p/"summary.json"),records(p)
        require(study.audit(c,x)==m["check"] and
                m["stored"]==hashes({k:v for k,v in x.items() if k!="timings"}),"changed results")
        calls=study.workload(c)
        require(all(m[k]==v for k,v in calls.items()),"changed workload")
        y=records(f)
        data=verify_parent(c,m,x,read(f/"summary.json"),y)
        data.update(point(x))
        data.update(code=x["code"].numpy().astype("int8"),probe=x["probe"].numpy(),
                    time=np.stack([x["timings"][name].numpy() for name in (*study.ARMS,"observe","advance")]),
                    failed=(~torch.isfinite(x["score"]).all(-1)).numpy(),
                    bad=x["bad"].numpy(),read_bad=x["read_bad"].numpy())
        rows.append(data)
        meta.append(dict(**fingerprint(w),source=fingerprint(v),check=m["check"],account=calls,elapsed=m["elapsed"]))
        print(j,c["env"],m["check"],flush=True)
    seal(out,combine(rows),dict(label="crossmodel",jobs=meta,ends=ENDS,periods=list(study.PROBE),
                                arms=list(study.ARMS),model=study.ARMS,execution=RUN))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    collect(cli.parse_args().out)
