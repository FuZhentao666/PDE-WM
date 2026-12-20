"""NumPy-only checks and conventions shared by the risk study review scripts."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ENDS=(20,50,100,200,500)
ENV=("turb","jets")


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def panel(root,name,*,label=None):
    """Validate shapes, hashes and numeric dtypes before combining any groups."""
    folder=Path(root)/name
    m=json.loads((folder/"manifest.json").read_bytes())
    p=folder/"starts.npz"
    require(sha(p)==m["data_sha256"],name+" content hash")
    with np.load(p,allow_pickle=False) as a:
        require(len(a.files)==len(m["fields"]) and set(a.files)==set(m["fields"]),name+" columns")
        x=dict(a)
    for k,v in x.items():
        require(v.dtype.kind in "biuf" and dict(shape=list(v.shape),dtype=str(v.dtype))==m["fields"][k],
                name+" invalid array "+k)
    if "ends" in m:
        require(tuple(m["ends"])==ENDS,name+" outcome clocks")
    if label is None:
        require(m.get("label",name)==name,name+" wrong label")
    else:
        require(m.get("label")==label,name+" wrong internal label")
    return m,x


def fmt(v):
    if isinstance(v,(float,np.floating)):
        return format(v,".11g") if np.isfinite(v) else ""
    if isinstance(v,(bool,np.bool_)):
        return int(v)
    return v


def write_table(path,rows):
    rows=list(rows)
    require(bool(rows),"empty table "+str(path))
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open("w",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        for row in rows:
            require(row.keys()==rows[0].keys(),"table row schema")
            out.writerow({k:fmt(v) for k,v in row.items()})


def lower_tenth(x):
    """Fractional weight at the empirical 10% boundary. Undefined if any member is invalid."""
    a=np.sort(np.asarray(x,dtype=float).ravel())
    require(a.size>0,"empty tail")
    if not np.isfinite(a).all():
        return np.nan
    k,r=divmod(a.size,10)
    return (10*a[:k].sum()+r*a[k])/a.size


def evaluate(take,h):
    """Audit every input ratio, including invalid denominator and invalid controller branches."""
    require(h in ENDS,"unknown horizon")
    cost,zero,gain,valid,num,den,negative,adverse,effort,nonzero,alarm,physical,latent,ref=[
        np.asarray(take(k)).ravel() for k in ("cost","zero","gain","valid","invalid_numerator",
         "invalid_reference","negative","adverse","effort","nonzero","alarm","physical_alarm",
         "latent_alarm","reference_alarm")]
    n=gain.size
    require(n>0 and all(len(v)==n for v in (cost,zero,valid,num,den,negative,adverse,effort,
                                            nonzero,alarm,physical,latent,ref)),"sample counts")
    require(all(v.dtype==bool for v in (valid,num,den,negative,adverse,alarm,physical,latent,ref)),
            "invalid flag type")
    require(np.array_equal(valid,~(num|den)) and np.array_equal(den,~np.isfinite(zero)|(zero<=0)),
            "failure attribution")
    require(np.all(num|np.isfinite(cost)) and np.all((nonzero>=0)&(nonzero<=h)),"cost, actions")
    require(np.array_equal(valid,np.isfinite(gain)),"incomplete gain mask")
    require(np.array_equal(negative,(cost>zero)&valid) and np.array_equal(adverse,negative|~valid),
            "loss accounting")
    require(np.array_equal(alarm,physical|latent|ref),"alarm accounting")
    np.testing.assert_allclose(gain[valid],100*(zero[valid]-cost[valid])/zero[valid],
                               atol=2.e-10,rtol=2.e-10)
    ok=valid.all()
    return dict(n=n,paid=cost.mean() if not num.any() else None,
                zero=zero.mean() if not den.any() else None,
                gap=(cost-zero).mean() if ok else None,gain=gain.mean() if ok else None,
                tail=lower_tenth(gain) if ok else None,worst=gain.min() if ok else None,
                losses=int(negative.sum()),loss_rate=negative.mean() if ok else None,
                adverse=int(adverse.sum()),invalid=int((~valid).sum()),invalid_num=int(num.sum()),
                invalid_zero=int(den.sum()),alarm=int(alarm.sum()),physical=int(physical.sum()),
                latent=int(latent.sum()),reference=int(ref.sum()),nonzero=nonzero.mean()/h,
                effort=effort.mean(),rms=np.sqrt(effort.mean()/h))


def weights(size,seed):
    idx=np.random.default_rng(seed).integers(size,size=(20000,size))
    return np.stack([(idx==i).mean(1) for i in range(size)],1)


def interval(v,w):
    a=np.asarray(v,float)
    require(a.shape==(w.shape[1],),"use full blocks")
    if not np.isfinite(a).all():
        return (None,None,None)
    lo,hi=np.quantile(w@a,[.025,.975])
    return a.mean(),lo,hi
