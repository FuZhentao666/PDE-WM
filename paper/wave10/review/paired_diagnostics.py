"""Recompute descriptive comparisons, including continuous pulses and grid changes."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np


ENVS = ("turb", "jets")
METHODS = ("zero","C","S","D","FIR","C_checked","C_menu","C_riccati","C_learned","C_pulse",
           "C_joint","S_joint","field_menu","field_pulse","field_joint")
GRIDS = ("low","wide","fine")
M = (2,32,15,64)
G = (2,32,3,2,4)
Q = (2,32,2,16,2)
SHAPES = dict(cost=M, zero=M, effort=M, nonzero=M, valid=M, alarm=M, grid_cost=G, grid_zero=G, grid_valid=G,
              spent=G+(2,), saved=G+(2,), usable=G+(2,), accepted=G+(2,), proposal=G+(2,8),
              bounds=Q+(2,), realized=Q, later=Q+(4,), later_ok=Q+(4,))


def need(test, why):
    if not test:
        raise ValueError(why)


def check(x):
    need(set(x)==set(SHAPES), "missing arrays")
    for k, shape in SHAPES.items():
        v=x[k]
        need(v.shape==shape and v.dtype.kind in "iufb" and np.isfinite(v).all(), "invalid "+k)
    for k in ("usable", "valid", "grid_valid", "later_ok"):
        need(x[k].dtype==bool and x[k].all(), "missing payment, no complete mean "+k)
    for k in ("alarm","accepted"):
        need(x[k].dtype==bool,"not binary")
    need(np.all(x["zero"]>0) and np.all(x["grid_zero"]>0), "denominator")
    need(np.all((x["nonzero"]>=0)&(x["nonzero"]<=500)) and np.all(x["effort"]>=0), "commands")
    need(np.max(abs(x["proposal"]))<=.300001, "proposal bound")
    np.testing.assert_array_equal(x["cost"][:,:,0], x["zero"][:,:,0])
    for k in ("cost","zero"):
        np.testing.assert_array_equal(x[k][:,:,METHODS.index("C_checked"),:4],x["grid_"+k][:,:,0,0])
    low, high = np.moveaxis(x["bounds"],-1,0)
    y=x["realized"]
    need(np.all((low<=y)&(y<=high)), "one-period interval")
    np.testing.assert_allclose(x["later"][...,0], y, atol=3e-10, rtol=0)


def analyze(x):
    check(x)
    tables = {k:[] for k in ("plans","effects","grids","pulses","work")}
    for i,env in enumerate(ENVS):
        idx = np.random.default_rng(7401221+i).integers(32,size=(20000,32))

        def describe(key, v):
            a = v.mean(axis=1)
            lo, hi = np.quantile(a[idx].mean(axis=1), [.025,.975])
            return {key:a.mean(),key+"_lo":lo,key+"_hi":hi}

        gain = 100*(1-x["cost"][i]/x["zero"][i])
        for j,method in enumerate(METHODS):
            v = gain[:,j]
            ordered = np.sort(v,axis=1)
            tail = (ordered[:,:6].sum(axis=1)+.4*ordered[:,6])/6.4
            tables["plans"].append(dict(env=env,method=method,n=v.size,**describe("gain",v),
                losses=int((v<0).sum()),alarm=int(x["alarm"][i,:,j].sum()),tail=tail.mean(),
                nonzero=x["nonzero"][i,:,j].mean()/500,effort=x["effort"][i,:,j].mean()))
        for a,b in (("field_pulse","field_menu"), ("field_joint","field_pulse"),
                    ("field_joint","C_joint"), ("field_joint","S_joint"), ("field_joint","field_menu"),
                    ("C_riccati","C_menu"),("C_learned","C_menu")):
            v = gain[:,METHODS.index(a)]-gain[:,METHODS.index(b)]
            tables["effects"].append(dict(env=env,left=a,right=b,n=v.size,**describe("gain",v)))
        g = 100*(1-x["grid_cost"][i]/x["grid_zero"][i])
        shift = g[:,:,1]-g[:,:,0]
        for j,grid in enumerate(GRIDS):
            z=shift[:,j]
            tables["grids"].append(dict(env=env,grid=grid,n=z.size,
                base=g[:,j,0].mean(),changed=g[:,j,1].mean(),**describe("gain_shift",z),
                sign_flip=int((np.sign(shift[:,0])!=np.sign(z)).sum())))
        for a,b in ((0,1),(0,2),(1,2)):
            for c,case in enumerate(("base", "weaker" if env=="turb" else "phase_hold")):
                for t,h in enumerate((20,50)):
                    def pair(key):
                        return tuple(x[key][i,:,j,c,:,t] for j in (a,b))
                    s,l=pair("saved")
                    f,r=pair("spent")
                    costlier=(f-s>0)!=(r-l>0)
                    change=np.sign(f-s)!=np.sign(r-l)
                    u,v=pair("accepted")
                    p,q=pair("proposal")
                    tables["pulses"].append(dict(env=env,first=GRIDS[a],second=GRIDS[b],condition=case,
                        period=h,n=u.size,sign_flip=int(change.sum()),cleared_both=int((u&v).sum()),
                        decision_flip=int((u!=v).sum()),costlier_flip=int((u&v&costlier).sum()),
                        action_change=np.linalg.norm(p-q,axis=-1).mean()))
        for j,grid in enumerate(("low","fine")):
            for a, scale in enumerate((1.,.5)):
                low, high = np.moveaxis(x["bounds"][i,:,j,:,a],-1,0)
                sign = (low>0).astype(int)-(high<0)
                for t,h in enumerate((1,2,4,8)):
                    y = x["later"][i,:,j,:,a,t]
                    kept = sign*y>0
                    tables["work"].append(dict(env=env,grid=grid,scale=scale,horizon=h,n=y.size,
                        decided=int((sign!=0).sum()),retained=int(kept.sum()),
                        wrong_or_zero=int(((sign!=0)&~kept).sum()),median_width=np.median(high-low)))
    return tables


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    folder=Path(__file__).resolve().parent
    names=("README.md","read.py","values.npz")
    actual="".join(sha256((folder/name).read_bytes()).hexdigest()+"  "+name+"\n" for name in names)
    listed=(folder/"SHA256SUMS").read_text(encoding="ascii")
    need(sorted(listed.splitlines())==sorted(actual.splitlines()), "file change")
    with np.load(folder/"values.npz",allow_pickle=False) as values:
        tables=analyze(dict(values))
    args.out.mkdir(exist_ok=False,parents=True)
    for k,t in tables.items():
        with (args.out/(k+".csv")).open("x",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(t[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(t)
        print(k,len(t))


if __name__=="__main__":
    main()
