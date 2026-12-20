"""Recalculate the switching inequality from raw mode coefficients and physical charges."""
import argparse
from pathlib import Path
import math
import numpy as np
from pde_wm.wave10_risk_io import ROOT,entries,records,read
from pde_wm.wave10_risk_summary import seal,combine,fingerprint
from pde_wm.wave10.common import hashes

PIN="f1727f33ff54df8ffa02b8fcd25ad2ad4dc76b20"
STEPS=[1,2,4,8]


def check(x):
    s=x["sign"]
    pre=~x["pre_invalid"]
    valid=pre&np.isfinite(x["actual"])&np.isfinite(x["rate"]).all(0)
    cert=(s!=0)&pre
    f=x["post_force"]
    r=x["initial"]
    # Separate projection onto the old and rotated channel directions at equal amplitudes.
    amp=np.linalg.norm(f[:,:2],axis=-1)
    u=r.reshape(len(r),2,2)
    unit=u/np.linalg.norm(u,axis=2,keepdims=True)
    change=f.reshape(len(f),2,2)-amp[:,None,None]*unit
    test=(change.reshape(len(f),4)*x["component"]).sum(-1)
    np.testing.assert_allclose(test[valid],x["actual"][valid],atol=1.e-10)
    wrong=cert&valid&(s*x["actual"]<=0)
    outside=valid&((x["actual"]<x["lower"])|(x["actual"]>x["upper"]))
    if "rate_valid" in x:
        np.testing.assert_array_equal(x["rate_valid"],valid)
        np.testing.assert_array_equal(x["wrong"],wrong)
        np.testing.assert_array_equal(x["outside"],outside)
    assert np.all((x["switch"]>=7)&(x["switch"]<=12))
    ep=x["energy"]
    assert ep.shape==(8,4,2,len(s))
    flux=ep[:,:,1]-ep[:,:,0]
    delta=np.stack((flux[:,0]-flux[:,1],flux[:,2]-flux[:,3]),axis=1)
    # Only paired differences on and after the switch enter these increments.
    future_valid=np.logical_and.accumulate(np.isfinite(delta),axis=0)&pre[None,None]
    if "future_valid" in x:
        np.testing.assert_array_equal(future_valid,x["future_valid"])
    cum=delta.cumsum(0)[np.array(STEPS)-1]
    mean=(x["component"]*unit.reshape(len(f),4)).sum(-1)*1.05*(-math.sin(.4*math.pi)/(.4*math.pi)-1)
    np.testing.assert_allclose(mean[valid],x["mean"][valid],atol=1.e-10)
    return dict(certificate=cert,observed=x["actual"],mean=mean,proxy=x["nominal_mean"],
                prior_valid=pre,wrong=wrong,outside=outside,unknown=cert&~valid,
                future_valid=future_valid[np.array(STEPS)-1],
                upper=x["upper"],lower=x["lower"],direction=s,valid=valid,alarm=x["alarm"],
                next_excess=cum,delta=delta,pre_cost=x["pre_cost"],local=x["local"],
                initial=x["initial"],after=x["post_force"],rotation=x["rotation"],
                along=x["along"],normal=x["normal"],coefficient=x["component"],switch=x["switch"],
                separation=x["prior_delta"],raw_derivatives=x["rate"],action=x["action"])


def reduce(out):
    jobs=[]
    store=[]
    for group in ("jump","jumpfine"):
        for c,p,chain in entries(ROOT/"v6"/group,PIN):
            q=records(p)
            assert hashes(q)==read(p/"summary.json")["hashes_result"]
            a=check({k:v.numpy() for k,v in q.items()})
            jobs.append(fingerprint((c,p,chain)))
            store.append(a)
            if group=="jumpfine":
                i=len(store)-7
                assert jobs[i]["inputs"]==jobs[-1]["inputs"]
                np.testing.assert_array_equal(store[i]["after"],a["after"])
    assert len(store)==12
    seal(out,combine(store),dict(label="switching",jobs=jobs,steps=STEPS,amplitudes=[1,.5]))
    for k in ("low","fine"):
        for env in ("turb","jets"):
            idx=[i for i,j in enumerate(jobs) if j["config"]["scheme"]==k and j["config"]["env"]==env]
            ok=np.stack([store[i]["certificate"] for i in idx])
            response=np.stack([store[i]["next_excess"] for i in idx])
            sign=np.stack([store[i]["direction"] for i in idx])
            wrong=((response*sign[:,None,None,:]<=0)&ok[:,None,None,:]).sum((0,3))
            print(env,k,"certified",int(ok.sum()),"reversals",wrong.tolist())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    reduce(cli.parse_args().out)
