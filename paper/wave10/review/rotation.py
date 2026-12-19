"""Independent paired orientation interactions from a compact anonymous cost archive."""
import argparse
import csv
from pathlib import Path
import numpy as np

HORIZONS = (20, 50, 100, 200, 500)
INFO = ("modal_drive", "modal_lag", "point", "noisy")
RULES = ("clip", "half", "quarter", "linear", "reset", "robust", "plan")
TERMS = ("quadratic", "gradient", "estimation", "local", "transport")
FIELDS = ("cost", "state", "effort", *TERMS)
AMPLITUDES = (.0625,.25,1.)
SCHEMES = ("low", "wide", "fine")
SETTINGS = tuple((scheme,axis,amp) for scheme in (*SCHEMES,"stokes")
                 for axis,amp in (([("none",0.)]+[("parallel",a) for a in AMPLITUDES]
                                   if scheme!="stokes" else [])+
                                  [("transverse",a) for a in AMPLITUDES]))
LABELS = [("zero","zero",-1)] + [(i,p,j) for i in INFO
         for j in (range(32) if i=="noisy" else [-1]) for p in RULES]
INDEX = {(i,p):[c for c,(inf,r,_) in enumerate(LABELS) if (inf,r)==(i,p)] for i in INFO for p in RULES}


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def validate(v):
    require(v.shape==(24,5,3,246,len(FIELDS)) and np.isfinite(v).all(),"Expected 24 complete panels")
    cost = v[...,0]
    require((np.diff(cost,axis=1)>=0).all() and (cost[...,0]>0).all(),"Invalid cumulative costs")
    require(np.all(v[...,0,2]==0.) and np.min(v[...,2])>=0. and
            np.allclose(cost,v[...,1]+v[...,2],rtol=0.,atol=2.e-9),"Invalid state or effort")
    require(np.allclose(cost[...,:1]-cost,v[...,3:].sum(-1),rtol=0.,atol=1.e-8),"Broken saving identity")


def resamples():
    # Each row resamples full histories, including all phases, solvers and rules.
    rng = np.random.Generator(np.random.PCG64(20261217))
    ids = rng.integers(32,size=(20000,32))
    return np.stack([(ids==i).sum(-1) for i in range(32)],axis=-1)/32.


def interval(x,weights):
    require(x.shape in ((3,1),(3,32)),"Invalid replicates")
    if x.shape[1]==1:
        return None,None
    values = np.einsum("ij,j->i",weights,x.mean(0),optimize=False)
    return tuple(np.quantile(values,[.025,.975]))


def gap(panel,info,rule):
    # This difference is in percentage points. Normalize within each phase.
    x = panel[:,INDEX[info,rule]]
    ref = panel[:,INDEX[info,"plan"]]
    saved = ref[:,:,0]-x[:,:,0]
    scale = 100./panel[:,0:1,0]
    delta = saved*scale
    terms = (x[:,:,3:]-ref[:,:,3:])*scale[...,None]
    require(np.allclose(terms.sum(-1),delta,rtol=0.,atol=2.e-8),"Normalized gap disagrees")
    return delta,saved,terms


def contrasts(v):
    validate(v)
    weights = resamples()
    for i,h in enumerate(HORIZONS):
        lookup = {key:row for key,row in zip(SETTINGS,v[:,i])}
        for scheme in SCHEMES:
            for amp in AMPLITUDES:
                for info in INFO:
                    for rule in RULES[:-1]:
                        left = gap(lookup[scheme,"parallel",amp],info,rule)
                        right = gap(lookup[scheme,"transverse",amp],info,rule)
                        did,raw,terms = [r-l for r,l in zip(right,left)]
                        low,high = interval(did,weights)
                        row = dict(scheme=scheme,amplitude=amp,info=info,rule=rule,
                                   reference="plan",horizon=h,histories=did.shape[1],
                                   parallel=left[0].mean(),transverse=right[0].mean(),
                                   change=did.mean(),lo=low,hi=high,saving_change=raw.mean())
                        row.update({t:q for t,q in zip(TERMS,terms.mean((0,1)))})
                        row.update({f"phase{p}":did[p].mean() for p in range(3)})
                        yield row


def save(path,rows):
    with Path(path).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path(__file__).with_name("rotation.npy"))
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    v = np.load(args.input,allow_pickle=False)
    rows = list(contrasts(v))
    require(len(rows)==1080,"Comparison count")
    if args.out:
        save(args.out,rows)
    print("solver, amplitude, reset minus plan, parallel, transverse, change and 95% interval")
    for r in rows:
        if r["info"]=="noisy" and r["rule"]=="reset" and r["horizon"]==500:
            print(r["scheme"],r["amplitude"],*(f"{r[k]:.6f}" for k in ("parallel","transverse","change","lo","hi")))


if __name__=="__main__":
    main()
