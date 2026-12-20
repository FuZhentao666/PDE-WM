"""Raw C paths. No local veto or counterfactual enters the executed history."""
import numpy as np

from pde_wm import wave10_risk_panels as panels, wave10_risk_phase as phase
from pde_wm import wave10_risk_prefix as prefix

METHODS=prefix.METHODS
TASKS=("loss20","loss50","flip20","flip50")


def controls(c):
    d={k:v for k,v in c.items() if k not in ("policy","periods")}
    assert c["proposal"]=="contrast"
    return dict(d,stage="control",arms=["raw"],steps=8)


def config(group):
    assert group in ("senstrain","sensx")
    jobs=panels.config("factors") if group=="senstrain" else phase.config("transportfit")
    return [controls(c) for c in jobs]


def sample(c,x):
    assert c["arms"]==["raw"] and c["proposal"]=="contrast" and c["horizon"]==500
    h,n=c["horizon"],c["n"]
    a={k:np.asarray(x[k])[:,0] for k in ("cost","bad","y","action")}
    zero=np.asarray(x["zero"])
    assert zero.shape==a["cost"].shape==a["bad"].shape==(h,n)
    assert a["bad"].dtype==np.bool_ and a["action"].shape==(h,n,8)
    assert a["y"].ndim==3 and a["y"].shape[:2]==(h,n)
    design=[]
    ahead=[]
    with np.errstate(over="ignore",invalid="ignore"):
        for t in (*prefix.DATES,500):
            den=zero[:t].sum(0,dtype=float)
            gap=a["cost"][:t].sum(0,dtype=float)-den
            ok=~a["bad"][:t].any(0)&np.isfinite(gap)&np.isfinite(den)&(den>0)
            if t < 500:
                sensors=prefix._causal(a["y"][:t],a["action"][:t])
                design.append((*sensors,np.where(ok,gap,np.nan)[:,None]))
                ahead.append(np.where(ok,gap<0,np.nan))
    loss=np.where(ok,gap,np.nan)
    loss_event=np.where(ok,gap>0,np.nan)
    flip=[np.where(ok&np.isfinite(before),(gap>0)&(before==1),np.nan) for before in ahead]
    return design*2,dict(loss=np.stack([loss]*4),event=np.stack([loss_event]*2+flip),
                         subset=np.stack(ahead*2),valid=ok,numerator=gap,denominator=den)


def fit(samples):
    roster={(c["env"],c["fit"],c["variant"]):c for c in config("senstrain")}
    store={}
    for c,x in samples:
        key=c["env"],c["fit"],c["variant"]
        assert c==roster[key]
        group=store.setdefault(c["env"],{})
        assert key not in group
        group[key]=(c,x)
    assert store
    return {e:prefix._fit_group([g[k] for k in sorted(g)],sample) for e,g in store.items()}


def evaluate(model,c,x):
    return prefix._evaluate(model,c,x,sample)
