"""Reduce either entire completed independent flux panel. No access to a confirmation split."""
from pathlib import Path
import argparse
import numpy as np
import torch

from paper.wave10.review import risk_future_flux as solver
from pde_wm import wave10_risk_flux as run
from pde_wm.wave10 import common
from pde_wm.wave10_risk_io import ROOT,entries,records,read,digest
from pde_wm.wave10_risk_summary import combine,seal

REV="7c900ea5d8bd51bdd049f3b1491ab52bb95f84b8"


def main(out,pilot):
    name="demo" if pilot else "replay"
    table=entries(ROOT/"flux15"/name,REV)
    assert [q[0] for q in table]==run.roster(name)
    specs={}
    rows=[]
    evidence=[]
    for c,p,a in table:
        assert a[-1]["parent_exit"]["pid"]==a[-1]["pid"] and a[-1]["parent_exit"]["code"]==0
        info=read(p/"summary.json")
        curves=records(p)
        assert common.hashes(curves)==info["output_ids"]
        assert c==info["config"] and info["solver"]==common.sha(Path(solver.flow.__file__))
        assert info["source"]==common.sha(Path(solver.__file__))
        key=c["env"],c["fit"],c["origin"]
        if key not in specs:
            data,ref,proof=run.transfer(c)
            ref=torch.stack([ref[k][:,:5] for k in ("baseline","candidate","align","square")],2)
            specs[key]=data,proof,common.tensor_id(ref)
        data,proof,refid=specs[key]
        assert refid==common.tensor_id(curves["original"]) and proof==info["input_ids"]
        values={k:v.numpy() for k,v in curves.items()}
        d,ok=solver.audit(values)
        np.testing.assert_array_equal(d,values["delta"])
        np.testing.assert_array_equal(ok,values["valid"])
        assert info["invalid"]==(~ok[-1]).sum()
        np.testing.assert_allclose(values["fee"],np.square(data["action"]).mean()*.01,rtol=1.e-12,atol=1.e-16)
        ref=values["original"]
        np.testing.assert_allclose(values["reference"],(ref[...,1]-ref[...,0]).cumsum(0)+values["fee"],
                                   atol=1.e-10,rtol=1.e-12,equal_nan=True)
        evidence.append(dict(config=c,job=p.parent.name,attempts=a,info=info))
        rows.append(values)
    label="flux_demo" if pilot else "flux"
    seal(out,combine(rows),dict(label=label,revision=REV,jobs=evidence,receipt=digest(evidence),
         schemes=solver.SPECS,descriptor=solver.ENV,dates=[t for t in solver.ENDS if t<=table[0][0]["stop"]]))
    if pilot:
        # Two minimal public numerical counterexamples, without any policy weights or confirmation records.
        for (env,_,_), (q,_,_) in specs.items():
            with (Path(out)/(env+".npz")).open("xb") as f:
                np.savez_compressed(f,**q)
    print(label,len(rows),len(specs),"time",sum(s["seconds"] for _,_,chain in table for s in chain))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--pilot",action="store_true")
    args=ap.parse_args()
    assert __debug__
    main(args.out,args.pilot)
