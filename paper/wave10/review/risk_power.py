"""Development dispersion and exact finite-block power, with no access to fresh outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
import numpy as np
from paper.wave10.review.risk_inference import (N,ALPHA,FAMILY,critical,exact,clean)

DEP=("factors","phase","planning","pre_lofo","pre_phase","transportfit","pre_transportfit")


def load(path):
    meta=json.loads((path/"manifest.json").read_bytes())
    data=path/"starts.npz"
    assert hashlib.sha256(data.read_bytes()).hexdigest()==meta["data_sha256"]
    with np.load(data,allow_pickle=False) as a:
        keys=("metrics",) if path.name.startswith("pre_") else (
            ("contrast_gain",) if path.name=="planning" else ("gain",))
        return meta,[q["config"] for q in meta["jobs"]],{k:a[k] for k in keys}


def cutoff(power):
    lo,hi=.5,1.
    for _ in range(60):
        mid=(lo+hi)/2
        if exact(critical(),rate=mid)<power:
            lo=mid
        else:
            hi=mid
    return hi


def describe(x,minimum):
    x=np.asarray(x)
    assert x.shape==(3,) and np.isfinite(x).all()
    sd=x.std(ddof=1)
    z=NormalDist().inv_cdf(cutoff(.8))
    return dict(values=x,mean=x.mean(),sd=sd,margin=minimum,
                single_margin_mean_for_80pct_if_normal=minimum+sd*z,
                sensitivity_sd_times_four=minimum+4*sd*z)


def report(root):
    items={name:load(root/name) for name in DEP}
    def select(label,env,variant):
        meta,cs,y=items[label]
        ids=sorted([i for i,c in enumerate(cs) if c["env"]==env and c["variant"]==variant],
                   key=lambda j:cs[j]["fit"])
        assert [cs[i]["fit"] for i in ids]==list(range(len(ids)))
        return [meta["jobs"][i]["inputs"] for i in ids],next(iter(y.values()))[ids]
    def gain(label,e,v):
        q,x=select(label,e,v)
        assert q==select("factors",e,"base")[0]
        return x[:,-1].mean(-1)
    def brier(e):
        # Common four of five core settings. phase_slow is absent in the three-block series.
        a=np.stack([select(k,e,v)[1][:,3,:,-2] for k,v in (
             ("pre_lofo","base"),("pre_lofo","weaker"),("pre_phase","phase_hold"),("pre_phase","amp_hold"))])
        z=a.mean(0)
        return z[:,:4].min(-1)-z[:,5]
    arms=items["planning"][1][0]["arms"]
    _,p=select("planning","turb","base")
    def value(label):
        return p[:,-1,arms.index(label)].mean(-1)
    scale=dict(turb_amplitude=describe(gain("factors","turb","weaker")-gain("factors","turb","base"),5.),
               jets_phase=describe(gain("factors","jets","base")-gain("phase","jets","phase_hold"),10.),
               turb_field_minus_estimate=describe(value("fieldjoint_zero_4")-value("joint_zero_4"),5.),
               turb_field_minus_menu=describe(value("fieldjoint_zero_4")-value("field_zero_4"),5.),
               turb_checked_brier_4settings=describe(brier("turb"),.002),
               jets_checked_brier_4settings=describe(brier("jets"),.002))
    transfer={}
    for env in ("turb","jets"):
        add={}
        for name in ("base","weaker","phase_hold","layout","phase_slow"):
            _,x=select("transportfit",env,name)
            _,a=select("pre_transportfit",env,name)
            add[name]=dict(gain=x[:,-1].mean(),brier=a[0,3,:,-2],mae=a[0,1,:,4])
        transfer[env]=add
    return clean(dict(frozen_sources={k:x[0]["data_sha256"] for k,x in items.items()},
        blocks=N,per_comparison=ALPHA/len(FAMILY),threshold=critical(),
        joint_win_probability_for_80pct=cutoff(.8),joint_win_probability_for_90pct=cutoff(.9),
        single_test_power={str(p):exact(critical(),rate=p) for p in (.5,.6,.65,.7,.75,.8,.85,.9,.95)},
        development_only=scale,single_refit=transfer,
        caution="Overlapping training folds. The normal scale describes one margin only. No OOD power estimate."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results/wave10_risk"))
    parser.add_argument("--out",type=Path,required=True)
    p=parser.parse_args()
    with p.out.open("x",encoding="utf8",newline="\n") as f:
        json.dump(report(p.root),f,allow_nan=False,sort_keys=True,indent=2)
        f.write("\n")
