"""Exact partial-information decision problem on a finite set of admissible renewals."""
from fractions import Fraction as F
from itertools import product
import time

if __package__:
    from . import risk_renew_witness as w
else:
    import risk_renew_witness as w

need,Z=w.need,w.Z
AXES=("date","y","x","amplitude")
BITS=tuple(product((0,1),repeat=4))


def design(p):
    """Order two orientations by the prior adjoint at the earliest possible renewal only."""
    L=p["L"]
    dates=w.plan(p["age"],L)
    need(dates[0]<=L-2,"clock")
    early=[q["trial"] for q in p["probes"] if q["r"]==dates[0]]
    need(len(early)==2 and all(len(q)==3 for q in early),"early nominations")
    values=[[dates[0],dates[-1]],[q[0] for q in early],[q[1] for q in early],[801,1299]]
    menu=[]
    labels=[]
    for point in BITS:
        r,y,x,a=[pair[k] for k,pair in zip(point,values)]
        arg=dict(r=r,trial=[] if r==L else [y,x,a])
        if arg not in menu:
            menu.append(arg)
        labels.append(menu.index(arg))
    return dict(values=values,menu=menu,labels=labels)


def previous(p):
    tab={}
    for proof in p["proofs"]:
        k=proof["index"]
        q=p["probes"][k]
        key=q["r"],tuple(q["trial"])
        if key not in tab:
            tab[key]=k
    return tab


def prove(field,jets,u,v,p,transform=w.z.m.fft):
    sample=design(p)
    table=previous(p)
    tests=[]
    for j,q in enumerate(sample["menu"]):
        stamp=time.perf_counter()
        old=table.get((q["r"],tuple(q["trial"])))
        if old is None:
            result=w.certify(field,jets,u,v,p["L"],q,transform)
            tests.append(dict(index=j,source=None,seconds=time.perf_counter()-stamp,**result))
        else:
            tests.append(dict(index=j,source=old,seconds=time.perf_counter()-stamp))
    return dict(**sample,tests=tests)


def inspect(p,proof,u):
    sample=design(p)
    need(all(sample[key]==proof[key] for key in sample),"counterfactual design")
    probes=sample["menu"]
    reuse=previous(p)
    stored={q["index"]:q for q in p["proofs"]}
    out=[]
    fee=w.z.a.near(sum(w.z.a.number(t)**2 for t in u)/800,Z)
    for j,(q,test) in enumerate(zip(probes,proof["tests"],strict=True)):
        link=reuse.get((q["r"],tuple(q["trial"])))
        need(test["index"]==j and test["source"]==link and test["seconds"]>=0,"missing source")
        if link is not None:
            need(set(test)=={"index","source","seconds"},"copied proof")
        a=test if link is None else stored[link]
        if "failed" in a:
            need("bills" not in a and "lower" not in a,"partial result")
            out.append(None)
            continue
        need(len(a["bills"])==p["L"]+1 and a["bills"][0]==fee and
             len(a["radii"])==2 and all(0<=x<Z for x in a["radii"]) and a["error"]>0 and
             a["lower"]==sum(a["bills"])-a["error"] and a["upper"]==sum(a["bills"])+a["error"],
             "bill or enclosure")
        out.append((a["lower"],a["upper"]))
    return out


def groups(values,visible):
    """Group by the actual visible coordinate values, so duplicate levels never convey a bit."""
    need(set(visible)<=set(range(4)),"axis")
    cells={}
    for i,loc in enumerate(BITS):
        key=tuple(values[j][loc[j]] for j in visible)
        cells.setdefault(key,[]).append(i)
    return cells


def price(a,b):
    """Excess price relative to knowing the sign. Deterministic and randomized minimax values."""
    need(a>=0 and b>=0,"wrong directions")
    return min(a,b),F(a*b,a+b) if a*b else F()


def solve(values,labels,intervals,visible):
    """Tight for point intervals on this table. For a larger support, keep lower bounds only."""
    cells=groups(values,visible)
    bounds=[0,F(),0,F()]
    count=0
    for pairs in cells.values():
        observed=[intervals[labels[k]] for k in pairs]
        valid=[q for q in observed if q is not None]
        need(all(x<=y for x,y in valid),"empty interval")
        lower=price(max([0]+[x for x,y in valid]),max([0]+[-y for x,y in valid]))
        upper=price(max([0]+[y for x,y in valid]),max([0]+[-x for x,y in valid]))
        count+=int(lower[0]>0)
        bounds=[max(a,b) for a,b in zip(bounds,lower+upper)]
    if any(x is None for x in intervals):
        bounds[2:]=[None,None]
    return dict(cells=len(cells),conflict=count,det_lo=bounds[0],mix_lo=bounds[1],det_hi=bounds[2],mix_hi=bounds[3])
