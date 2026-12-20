"""Small, exact certificate reader for adaptive inspection of raw driver coordinates.

The optional search proposes mixtures and priors. The proof uses integer prices,
integer mass and a finite decision recursion. No optimality claim relies on LP tolerances.
"""
import argparse
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
import gzip
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import risk_cube_review as base
else:
    import risk_cube_review as base

need,c,Z,rt=base.need,base.c,base.Z,base.rt
N=16
ALL=(1<<N)-1
MASS=1<<40
EPS=1.e-10


def instance(d,intervals):
    ids=d["labels"]
    values=d["values"]
    need(len(ids)==N and all(a is not None and (a[0]>0 or a[1]<0) and a[0]<=a[1] for a in intervals),
         "all signs must be strictly certified")
    pairs=[intervals[k] for k in ids]
    target=sum(1<<i for i,(x,y) in enumerate(pairs) if x>0)
    lo=[min(abs(x),abs(y)) for x,y in pairs]
    hi=[max(abs(x),abs(y)) for x,y in pairs]
    # One bit means costly. Its optimal binary decision is to use zero.
    partitions=tuple(sum(1<<i for i,point in enumerate(c.BITS) if point[j])
                     for j,pair in enumerate(values) if pair[0]!=pair[1])
    return partitions,target,lo,hi


@lru_cache(None)
def members(mask):
    return tuple(i for i in range(N) if mask>>i&1)


def best(partitions,target,prices,depth,adversarial=False):
    """Minimum weighted total (or maximum) mismatch, with a realizable pattern as witness."""
    join=max if adversarial else lambda x,y:x+y
    @lru_cache(None)
    def charge(mask):
        if adversarial:
            return max((prices[i] for i in members(mask)),default=0)
        return sum(prices[i] for i in members(mask))
    @lru_cache(None)
    def visit(mask,k):
        row=min((charge(target&mask),0),(charge((~target)&mask),mask))
        if not k or row[0]==0:
            return row
        for test in partitions:
            a,b=mask&test,mask&~test
            if not a or not b:
                continue
            x,m=visit(a,k-1)
            y,n=visit(b,k-1)
            row=min(row,(join(x,y),m|n))
        return row
    return visit(ALL,depth)


@lru_cache(None)
def realizable(tests,pattern,depth,mask=ALL):
    """Can the pattern be represented on this domain by a tree of the given depth?"""
    if pattern&mask in (0,mask):
        return True
    return depth>0 and any(mask&t not in (0,mask) and
                          realizable(tests,pattern,depth-1,mask&t) and
                          realizable(tests,pattern,depth-1,mask&~t) for t in tests)


@lru_cache(None)
def rosters(partitions,depth):
    """Orbits of the revealed coordinate tuple under all choices of an initial query set."""
    all_groups=[]
    for tests in combinations(partitions,min(depth,len(partitions))):
        groups=[ALL]
        for t in tests:
            groups=[j for mask in groups for j in (mask&t,mask&~t) if j]
        all_groups.append(tuple(groups))
    return tuple(all_groups)


def static_best(partitions,target,prices,depth,adversarial=False):
    def fee(mask):
        row=[prices[i] for i in members(mask)]
        return max(row,default=0) if adversarial else sum(row)
    def solve(groups):
        pairs=[min((fee(target&t),0),(fee((~target)&t),t)) for t in groups]
        return (max if adversarial else sum)(c for c,x in pairs),sum(x for c,x in pairs)
    return min(solve(t) for t in rosters(partitions,depth))


def static_map(tests,pattern,depth):
    return any(all(m&pattern in (0,m) for m in group) for group in rosters(tests,depth))


def table(label,weights):
    need(len(weights)==5 and all(type(x) is int for x in weights),"affine certificate")
    for i,row in enumerate(c.BITS):
        val=sum(x*a for x,a in zip(weights,(1,*row)))
        need(val*(1 if label>>i&1 else -1)>0,"no strict separating margin")


def proposal(label,tests):
    if label in (0,ALL):
        return [1 if label else -1,0,0,0,0]
    from scipy.optimize import linprog
    mat=np.array([(1,*row) for row in c.BITS],float)
    sign=np.array([1 if label>>i&1 else -1 for i in range(N)])
    st=linprog(np.zeros(5),A_ub=mat*(-sign[:,None]),b_ub=-np.ones(N),bounds=(None,None),method="highs")
    need(st.success,"no affine proposal")
    weights=[round(float(v)*8) for v in st.x]
    for j in range(4):
        if sum(1<<i for i,b in enumerate(c.BITS) if b[j]) not in tests:
            weights[j+1]=0
    table(label,weights)
    return weights


def convert(p):
    need(min(p)>-1.e-6,"negative LP mass")
    a=[round(max(float(v),0.)*MASS) for v in p]
    a[a.index(max(a))]+=MASS-sum(a)
    need(min(a)>=0,"mass")
    return a


def search(tests,target,lo,hi,depth,precommit=False):
    """Floating column generation at mid prices. The reader below separately certifies each side."""
    from scipy.optimize import linprog
    allowed=static_map if precommit else realizable
    respond=static_best if precommit else best
    uniform=[MASS//N]*N
    if allowed(tests,target,depth):
        return dict(prior=uniform,mixture=[[target,MASS]],calls=0)
    scale=max(hi)
    costs=np.array([(a+b)/(2*scale) for a,b in zip(lo,hi)])
    columns=[0,ALL]
    for _ in range(512):
        payoff=np.array([[costs[i]*(((target^x)>>i)&1) for i in range(N)] for x in columns])
        # Maximize v subject to v <= p dot regret(tree) for each current column.
        fit=linprog(np.r_[np.zeros(N),-1.],A_ub=np.c_[-payoff,np.ones(len(columns))],
                    b_ub=np.zeros(len(columns)),A_eq=np.array([[1]*N+[0]]),b_eq=[1],
                    bounds=[(0,None)]*N+[(None,None)],method="highs",
                    options={"primal_feasibility_tolerance":1.e-9,"dual_feasibility_tolerance":1.e-9})
        need(fit.success,"restricted game")
        p=convert(fit.x[:N])
        weight=[(a+b)*z for a,b,z in zip(lo,hi,p)]
        price,new=respond(tests,target,weight,depth)
        if new in columns or price/(2*scale*MASS)>=fit.x[-1]-EPS:
            mix=convert(-fit.ineqlin.marginals)
            return dict(prior=p,mixture=[[x,n] for x,n in zip(columns,mix) if n],calls=len(columns)-1)
        columns.append(new)
    raise ValueError("active set limit")


def check(tests,target,lo,hi,depth,certificate,precommit=False):
    allowed=static_map if precommit else realizable
    respond=static_best if precommit else best
    p=certificate["prior"]
    mix=certificate["mixture"]
    need(0<=depth<=4 and len(p)==N and all(type(x) is int and x>=0 for x in p) and sum(p)==MASS,
         "dual distribution")
    need(mix and all(type(k) is int and 0<=k<=ALL and type(m) is int and m>0 and
                     allowed(tests,k,depth) for k,m in mix) and sum(m for k,m in mix)==MASS,
         "primal trees")
    dual_lo=respond(tests,target,[w*a for w,a in zip(p,lo)],depth)[0]
    def mismatch(truth):
        return [sum(m for k,m in mix if ((truth^k)>>i)&1) for i in range(N)]
    freq=mismatch(target)
    mix_hi=max(m*b for m,b in zip(freq,hi))
    fixed_lo=respond(tests,target,lo,depth,True)[0]
    fixed_hi=respond(tests,target,hi,depth,True)[0]
    need(dual_lo<=mix_hi and fixed_lo<=fixed_hi and dual_lo<=fixed_lo*MASS,"impossible bounds")
    if fixed_hi==0:
        need(mix_hi==0,"wasted queries")
    return dict(det_lo=fixed_lo,det_hi=fixed_hi,mix_lo=F(dual_lo,MASS),
                mix_hi=min(F(mix_hi,MASS),F(fixed_hi)),trees=len(mix),support=sum(x>0 for x in p))


def witness(items,precommit=False):
    rows=[]
    for key,(_,_,d,intervals,*_) in sorted(items.items()):
        tests,target,lo,hi=instance(d,intervals)
        rules=[search(tests,target,lo,hi,k,precommit) for k in range(5)]
        rows.append(dict(key=list(key),target=target,weights=proposal(target,tests),rules=rules))
    return rows


def audit(items,rows):
    events=[]
    for (key,(spec,_,d,intervals,*_)),row in zip(sorted(items.items()),rows,strict=True):
        tests,target,lo,hi=instance(d,intervals)
        need(row["key"]==list(key) and row["target"]==target and len(row["rules"])==5,"assignment")
        table(target,row["weights"])
        for j,values in enumerate(d["values"]):
            need(values[0]!=values[1] or row["weights"][j+1]==0,"unobservable coordinate")
        games=base.process(spec,d,intervals)
        result=[check(tests,target,lo,hi,k,v) for k,v in enumerate(row["rules"])]
        depth=min(k for k,x in enumerate(result) if x["det_hi"]==0)
        relevant=sum(games[tuple(k for k in range(4) if j!=k)]["mix_lo"]>0 for j in range(4))
        need(depth<=relevant,"invalid decision tree")
        for k,v in enumerate(result):
            # Query at most k coordinates chosen before any responses. Optimize leaf decisions afterwards.
            fixed=[g for a,g in games.items() if len(a)==k]
            best_fixed=min(x["det_lo"] for x in fixed)
            best_fixed_mix=min(x["mix_lo"] for x in fixed)
            need(v["det_lo"]<=best_fixed and v["mix_lo"]<=best_fixed_mix,"inconsistent comparison")
            events.append(dict(spec,k=k,required=relevant,depth=depth,**v,
                        fixed_det_lo=best_fixed,fixed_mix_lo=best_fixed_mix,
                        fixed_det_hi=min(x["det_hi"] for x in fixed),
                        fixed_mix_hi=min(x["mix_hi"] for x in fixed),
                        calls=row["rules"][k]["calls"]))
    return events


def display(row):
    return {k:base.fmt(v,k.endswith("_hi")) if k.endswith(("_lo","_hi")) else v for k,v in row.items()}


def totals(rows):
    for active in (False,True):
        for f in ("all",0,1,2):
            for k in range(5):
                q=[r for r in rows if r["k"]==k and (not active or r["accepted"]) and (f=="all" or r["fit"]==f)]
                count=len(q)
                groups={}
                for m in ("det_lo","det_hi","mix_lo","mix_hi","fixed_det_lo","fixed_det_hi","fixed_mix_lo","fixed_mix_hi"):
                    groups["mean_"+m]=F(sum(x[m] for x in q),count)
                    groups["max_"+m]=max(x[m] for x in q)
                yield dict(fit=f,accepted_only=active,k=k,n=count,positive=sum(v["mix_lo"]>0 for v in q),
                           certain=sum(v["mix_hi"]==0 for v in q),
                           det_improvement=sum(v["det_hi"]<v["fixed_det_lo"] for v in q),
                           mix_improvement=sum(v["mix_hi"]<v["fixed_mix_lo"] for v in q),**groups)


def review(root,out,generate=False):
    items=base.inventory(root)
    src=root/"cube"/"query.json.gz"
    if generate:
        records=witness(items)
        raw=json.dumps(records,separators=(",",":"),allow_nan=False,sort_keys=True).encode()
        with src.open("xb") as f:
            f.write(gzip.compress(raw,mtime=0))
    data=json.loads(gzip.decompress(src.read_bytes()))
    events=audit(items,data)
    need(len(events)==715,"all 143 decisions at each depth")
    rt.write_table(out/"query_events.csv",map(display,events))
    rt.write_table(out/"query_summary.csv",map(display,totals(events)))
    print("verified",len(items),"tables",len(events),"query budgets")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--generate",action="store_true",help="create missing prior and mixture proposals")
    args=p.parse_args()
    review(args.root,args.out,args.generate)
