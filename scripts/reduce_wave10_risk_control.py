"""Aggregate closed development suites, preserving each assignment and both denominator failures."""
import argparse
from pathlib import Path
import numpy as np
import torch
from pde_wm import wave10_risk_control as control
from pde_wm import wave10_risk_oracle as oracle
from pde_wm import wave10_risk_coverage as coverage
from pde_wm.wave10_risk_io import ROOT, entries, read, records
from pde_wm.wave10_risk_summary import combine, endpoints, fingerprint, first, seal, ENDS

PLAN="7b60c2699f5a6673b289f51642f2a934ce8f8f94"
COVER="3b58d09709161500fc2a0c56183a7851cacc489f"


def point(x, oracle_arm=False):
    a=x["executed" if oracle_arm else "action"]
    z=x["cost"][:,0] if oracle_arm else x["zero"]
    b=x["physical"][:,0] if oracle_arm else x["reference"]
    out = endpoints(*(q.numpy() for q in (x["cost"], z, a, x["physical"], x["latent"], x["bad"], b)))
    out.update(peak_action=a.abs().amax((0,3)).numpy(),
               cap_steps=(a.abs().amax(-1) >= .3-2.e-7).sum(0).numpy(),
               first_invalid_cost=first((~torch.isfinite(x["cost"])).numpy()),
               fee=x["fee"].sum(0).numpy())
    np.testing.assert_allclose(out["effort"][-1]*.01,out["fee"],atol=1.e-9)
    return out


def controls(c,x):
    out=point(x)
    h,b,_=x["cost"].shape
    bad=x["solve_bad"]
    out.update(accepted=(x["code"]>0).sum(0).numpy(),
               stored_codes=(x["code"]>=0).sum(0).numpy(),
               first_solve=first(bad.numpy()), first_invalid_observation=first(
                   (~torch.isfinite(x["y"]).all(-1)).numpy()),
               first_bad_iteration=torch.where(bad.any(0),x["bad_iter"].gather(
                   0,bad.int().argmax(0)[None])[0],-1).numpy())
    for k in ("gap","residual","predicted_gain","warm_gain"):
        if k in x:
            out[k+"_mean"]=x[k].double().mean(0).numpy()
            out[k+"_max"]=x[k].double().amax(0).numpy()
    for flag in ("bypass_bad","bypass_latent","field_bad"):
        if flag in x:
            out["first_"+flag]=first(x[flag].numpy())
            out["steps_"+flag]=x[flag].sum(0).numpy()
    t=x["elapsed"]
    for k in ("observe","advance","privileged_simulations"):
        out[k+"_ms"]=t[k].numpy() if k in t else np.zeros(h)
    out["choose_ms"]=np.stack([t[n].numpy() for n in c["arms"]])
    assert out["choose_ms"].shape==(b,h)
    return out


def stack_flat(groups):
    """Preserve different arm counts by split within each task/proposal suite."""
    result={}
    for name,items in groups.items():
        result.update({name+"_"+k:v for k,v in combine(items).items()})
    return result


def collect(jobs,group,out):
    pairs={}
    data={}
    proof=[]
    anchors={}
    if group in ("gates","history","references","fieldpulse"):
        from pde_wm.wave10_risk_history import check_pair
        anchors={(c["env"],c["fit"]):p for c,p,_ in entries(ROOT/"v3/planning",PLAN)}
    for job in jobs:
        c,p,_=job
        m=read(p/"summary.json")
        x=records(p)
        q=fingerprint(job)
        key=c["suite"] if group=="oracle" else c["proposal"]
        q["row"]=len(data.setdefault(key,[]))
        q["suite"]=key
        for name in ("arms","access","elapsed","budget","loop_seconds","optimizer","estimates","matching",
                     "extra_true","preparation_seconds","load_seconds","gradient_steps","finite_margin"):
            if name in m:
                q[name]=m[name]
        if group=="oracle":
            assert oracle.audit(x,c)==m["statistics"]
            pairs[c["env"],key]=(x,m)
            summary=point(x,True)
            for name in ("decision_bad","forecast_alarm"):
                summary["first_"+name]=first(x[name].numpy())
            for name in ("residual","start_cost","objective"):
                if name in x:
                    summary[name+"_mean"]=x[name].double().mean(0).numpy()
                    summary[name+"_max"]=x[name].double().amax(0).numpy()
            if key=="opt":
                summary["strict_descent"]=(x["start_cost"]>x["objective"]).sum(0).numpy()
            report={arm:v["endpoints"][str(c["horizon"])] for arm,v in m["statistics"].items()}
        elif group=="coverage":
            checked=coverage.audit(c,x)
            assert checked["results"]==m["results"] and checked["comparison"]==m["comparison"]
            summary=point(x)
            arrays=checked["arrays"]
            for section in ("stats","pairs"):
                summary.update({section+"_"+k:v.numpy() for k,v in arrays[section].items()})
            for scope,a in arrays["coverage"].items():
                summary.update({scope+"_"+k:v.numpy() for k,v in a.items()})
            for k in ("code","gate_code","bare_code","S","T","D","upper","pred","margin"):
                summary["branch_"+k]=x[k].numpy()
            report=checked["results"]
        else:
            if group=="history":
                from pde_wm.wave10_risk_history import audit
            else:
                audit=control.audit
            report=audit(c,x)
            assert report==m["results"]
            summary=controls(c,x)
            if anchors:
                other=anchors[c["env"],c["fit"]]
                q["pair"]=check_pair((x,m),(records(other),read(other/"summary.json")))
        for j,name in enumerate(m["arms"]):
            gain=report[name]["gain"]
            if gain is None:
                assert not summary["valid"][-1,j].all()
            else:
                np.testing.assert_allclose(gain,summary["gain"][-1,j].mean(),atol=1.e-9)
        proof.append(q)
        data[key].append(summary)
        print(q["job"],key,q["row"],flush=True)
    checks={}
    if pairs:
        for env in ("turb","jets"):
            checks[env]=oracle.check_pair(pairs[env,"menu"],pairs[env,"opt"])
    seal(out,stack_flat(data),dict(label=group,jobs=proof,ends=ENDS,comparison=checks))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=("oracle","planning","references","gates","coverage","history","fieldpulse"))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--history-revision")
    a=parser.parse_args()
    version,revision="v3",PLAN
    if a.group=="coverage":
        version,revision="v7",COVER
    if a.group in ("history","fieldpulse"):
        version,revision="v8",a.history_revision
        assert revision
    collect(entries(ROOT/version/a.group,revision),a.group,a.out)
