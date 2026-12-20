"""Recompute the 12 prespecified comparisons from raw H500 endpoints, with NumPy only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ENVS=("ks","jets","turb")
REFS=("zero","state","direct","fir")
FIXED=("zero","fir")
B=20_000
SEED=20261217


def require(test,what):
    if not test:
        raise ValueError(what)


def bootstrap(x,draws=B,seed=SEED):
    """Resample training labels across data sets. Sample paths per occurrence of a data set.

    Each entry is already a paired difference. Each draw uses the same random
    label indices regardless of which data set was drawn in a slot.
    """
    d,t,n=x.shape
    if not np.isfinite(x).all():
        return (None,)*4
    data,fit,start=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    out=np.zeros(draws)
    # Different implementation from the production pipeline. Draw in small
    # batches, average across sampled training labels and then gather paths.
    for lo in range(0,draws,128):
        m=min(128,draws-lo)
        sets=data.integers(d,size=(m,d))
        indices=fit.integers(t,size=(m,t))
        picks=start.integers(n,size=(m,d,n))
        counts=(indices[...,None]==np.arange(t)).sum(axis=1)
        for slot in range(d):
            v=np.einsum("btn,bt->bn",x[sets[:,slot]],counts, optimize=False)
            out[lo:lo+m]+=np.take_along_axis(v,picks[:,slot,:],axis=1).mean(axis=1)/(d*t)
    return tuple(np.quantile(out,[.025,.975,.025/12,1-.025/12]))


def parse(a,kind,arm,n=256):
    d,t=(5,8) if kind=="cross" else (32,1)
    if arm in FIXED:
        t=1
    require(a.shape==(d,t,n,4) and a.dtype==np.float64,"Bad axis count or dtype")
    cost=a[...,0]
    require(np.all(np.isnan(cost)|(np.isfinite(cost)&(cost>=0))),"Bad cost")
    flags=a[...,1:]
    require(np.isin(flags,[-1,*range(1,501)]).all(),"Out-of-range first alarm")
    if arm=="zero":
        require(np.all(flags[...,2]==-1),"Untreated latent event")
    return cost,(flags>0).any(axis=-1)


def scores(series,kind):
    z=series["zero"][0]
    metrics={}
    for arm,(c,alarm) in series.items():
        with np.errstate(invalid="ignore",divide="ignore"):
            g=np.where(np.isfinite(z)&(z>0),100*(z-c)/z,np.nan)
        bad=alarm|~np.isfinite(g)
        metrics[arm]=(c,g,bad)
    return metrics


def decisions(blocks,ref):
    _,g,alarm=blocks["contrast"]
    _,q,other=blocks[ref]
    bad=alarm|other|blocks["zero"][2]
    failed=bad.any(axis=(1,2))
    deltas=np.array([math.fsum(v.ravel())/v.size if np.isfinite(v).all() else np.nan for v in (g-q)])
    hits=(~failed)&(deltas>0)
    wins=int(hits.sum())
    p=sum(math.comb(32,k) for k in range(wins,33))/2.**32
    return dict(wins=wins,failed_blocks=int(failed.sum()),independent_gain_pp=average(deltas),
                exact_p=p,p53=min(1.,53*p),p191=min(1.,191*p))


def average(values):
    return float(np.mean(values)) if np.isfinite(values).all() else None


def primary(cross,blocks,ref,draws=B):
    a,g,bad=cross["contrast"]
    b,q,_=cross[ref]
    delta=g-q
    gain=average(delta)
    lo,hi,adjlo,adjhi=bootstrap(delta,draws)
    return dict(delta_gain_pp=gain,delta_gain_pp_lo=lo,delta_gain_pp_hi=hi,adjusted_lo=adjlo,adjusted_hi=adjhi,
                absolute_cost_saving=average(b-a),win_rate=average(delta>0) if gain is not None else None,
                tie_rate=average(delta==0) if gain is not None else None,
                delta_negative_or_nonfinite_rate=average(((g<0)|~np.isfinite(g)).astype(float)
                                                         -((q<0)|~np.isfinite(q))),
                start_count=bad.shape[0]*bad.shape[-1],failed_starts=int(bad.any(axis=1).sum()),
                invalid_pairs=int((~np.isfinite(delta)).sum()),**decisions(blocks,ref))


def risk(env,arm,cross):
    c,g,alarm=cross[arm]
    rounded=tail=None
    if np.isfinite(g).all():
        # 25 full observations and 0.6 of the next give 25.6 = 10% of 256.
        u=np.sort(g,axis=-1)
        rounded=average(u[...,:26])
        tail=average((u[...,:25].sum(-1)+.6*u[...,25])/25.6)
    return dict(env=env,arm=arm,raw_cost=average(c),gain_pct=average(g),worst10_pct=rounded,cvar10_pct=tail,
                adverse_rate=average((g<0)|~np.isfinite(g)),alarm_or_invalid_rate=average(alarm),
                raw_cells=g.size,unique_starts=5*256)


def compare(rows,reference):
    by_key={(r["env"],r["reference"]):r for r in reference}
    require(len(by_key)==len(reference)==len(rows)==12,"Unexpected reference table")
    require(set(by_key)=={(v["env"],v["reference"]) for v in rows},"Missing primary contrast")
    for row in rows:
        expected=by_key[row["env"],row["reference"]]
        for k,v in row.items():
            z=expected[k]
            if k in ("env","reference"):
                ok=v==z
            elif v is None:
                ok=z==""
            else:
                atol=1.e-14 if k in ("exact_p","p53","p191") else 1.e-7
                ok=z!="" and math.isclose(float(z),v,rel_tol=1.e-8,abs_tol=atol)
            require(ok,f"Reproduction mismatch in {row['env']} vs {row['reference']} at {k}: {v}, {z}")


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path,items):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,list(items[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def block_upper(counts,alpha):
    """One-sided bound on the mean failure fraction of an independent block."""
    require(len(counts)==32 and all(int(k)==k and 0<=k<=256 for k in counts) and 0<alpha<1,
            "Invalid block size, count or error rate")
    if max(counts)==256:
        return 1.
    return -math.expm1((math.log(alpha)+math.fsum(math.log1p(-x/256) for x in counts))/len(counts))


def block_risk(data):
    for e in ENVS:
        arms=("contrast",*REFS)
        source={k:parse(data[f"block_{e}_{k}"],"block",k) for k in arms}
        scored=scores(source,"block")
        for arm in arms:
            _,g,bad=scored[arm]
            counts=bad[:,0].sum(-1)
            yield dict(env=e,arm=arm,blocks=len(counts),starts=bad.size,
                       invalid=int((~np.isfinite(g)).sum()),alarms=int(source[arm][1].sum()),
                       failed=int(counts.sum()),affected=int((counts>0).sum()),rate=float(bad.mean()),
                       upper95=block_upper(counts,.05),upper15=block_upper(counts,.05/15))


def compute(data):
    expected={f"{kind}_{env}_{arm}" for kind in ("cross","block") for env in ENVS for arm in ("contrast",*REFS)}
    require(len(data)==len(expected) and set(data)==expected,"Unexpected inventory")
    rows,groups=[],[]
    for e in ENVS:
        def get(kind):
            return scores({arm:parse(data[f"{kind}_{e}_{arm}"],kind,arm) for arm in ("contrast",*REFS)},kind)
        cross,blocks=get("cross"),get("block")
        for ref in REFS:
            rows.append(dict(env=e,reference=ref,**primary(cross,blocks,ref)))
        for arm in cross:
            groups.append(risk(e,arm,cross))
    return rows,groups


def audit(folder):
    ids=json.loads((folder/"inventory.json").read_bytes())
    require(ids["datasets"]==[310017,310019,310031,310043,310049] and
            ids["training"]==[211,223,227,229,233,239,241,251] and
            ids["blocks"]==[[511013+137*i,601+2*i] for i in range(32)] and
            ids["starts_per_block"]==256, "Changed assignment")
    labels={f"{e}_{d}" for e in ENVS for d in [*ids["datasets"],*(u[0] for u in ids["blocks"])]}
    for kind in ("banks","receipts"):
        values=list(ids[kind].values())
        require(set(ids[kind])==labels and len(set(values))==111 and
                all(len(v)==64 and set(v)<=set("0123456789abcdef") for v in values),"Input identity")
    for name in ("outcomes.npz","reference.csv"):
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest()==ids["sha256"][name],"Changed "+name)
    with np.load(folder/"outcomes.npz",allow_pickle=False) as data:
        rows,groups=compute(data)
    compare(rows,read_csv(folder/"reference.csv"))
    return rows,groups


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("recomputed"))
    a=p.parse_args()
    values,risks=audit(Path(__file__).resolve().parent)
    a.out.mkdir(exist_ok=True,parents=True)
    write(a.out/"primary.csv",values)
    write(a.out/"risk.csv",risks)
    with np.load(Path(__file__).resolve().parent/"outcomes.npz",allow_pickle=False) as obs:
        write(a.out/"block_risk.csv",list(block_risk(obs)))
    print("Verified all 12 comparisons. Wrote primary.csv, risk.csv and block_risk.csv in",a.out)
