"""Compute all information subsets and exact worst-case binary regrets from verified prices."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

import numpy as np

if __package__:
    from . import risk_cube as c, risk_two_review as audit
else:
    import risk_cube as c, risk_two_review as audit

r,need,rt,w,Z=audit.r,audit.need,audit.rt,c.w,c.Z
REV="00e09d5fdef8f6e6de9db408a927a3a46a80d6c5"
RUNNER="cfcb780b3bdd827c3652b563d1beb21876a5629909f088c4e75b12fa6c7d8592"
SUBSETS=[tuple(j for j,k in enumerate(mask) if k) for mask in c.BITS]
PRICES=("det_lo","mix_lo","det_hi","mix_hi")


def labels(known):
    return "+".join(c.AXES[j] for j in known) or "none"


def modules():
    h=audit.modules()
    del h["risk_two_response.py"],h["wave10_risk_two.py"]
    h.update({"wave10_risk_cube.py":RUNNER,"risk_cube.py":audit.module_hash(c.__file__)})
    return h


def inventory(root):
    data,_=r.inventory(root)
    keys=sorted(data,key=lambda k:(k[2],k[0],k[1]))
    source=audit.inventory(root,"cube",REV,"corners",data,keys,modules(),"coordinate_development",
                           "Q54 Z144 no future input, paired constant drivers")
    tasks={}
    total=used=0
    for key,x,d,work in source:
        f,s,t=key
        field,h,y,original=data[key]
        i=t-493
        u=y["action"][i,0]
        intervals=c.inspect(original,d,u)
        flags=[-2 if a is None else int(a[0]>0)-int(a[1]<0) for a in intervals]
        np.testing.assert_array_equal(x["signs"],[flags[k] for k in d["labels"]])
        total+=len(intervals)
        count=sum(q["source"] is not None for q in d["tests"])
        used+=count
        schedule=d["values"][0]
        work.update(evaluations=len(intervals),reused=count,failed=sum(a is None for a in intervals),
                    elapsed=sum(z["seconds"] for z in d["tests"]))
        spec=dict(fit=f,start=s,t=t,accepted=y["accepted"][i,0],
                  known_min=schedule[0],known_max=schedule[1],max_unknown=501-t-schedule[0])
        tasks[key]=(spec,work,d,intervals,field,h["jets"],u,y["future"][i],original)
    need(total==1620 and used==249 and len(tasks)==143,"driver roster")
    return tasks


def fmt(x,upper=False):
    """Twelve decimal places rounded out. Inputs use Z units."""
    if x is None:
        return None
    p=F(x,Z)
    n=10**12
    k=-((-p*n)//1) if upper else (p*n)//1
    return ("-" if k<0 else "")+str(abs(k)//n)+"."+str(abs(k)%n).zfill(12)


def process(spec,proof,intervals):
    outcomes={}
    values=proof["values"]
    indices=proof["labels"]
    full=tuple(range(4))
    for axes in SUBSETS:
        result=c.solve(values,indices,intervals,axes)
        if axes==full:
            # A decision maker who knows the whole input can choose by sign. Zero is exact.
            need(result["det_lo"]==result["mix_lo"]==0,"duplicate input")
            result["det_hi"]=result["mix_hi"]=0
        need(result["det_lo"]>=result["mix_lo"] and (result["mix_hi"] is None or
             result["mix_hi"]>=result["mix_lo"] and result["det_hi"]>=result["det_lo"]),"cost order")
        outcomes[axes]=result
    for a,v in outcomes.items():
        for b,t in outcomes.items():
            if set(a)<set(b):
                need(all(t[k]<=v[k] for k in PRICES if v[k] is not None and t[k] is not None),
                     "information made optimal risk worse")
    return outcomes


def summary(rows):
    for active in (0,1):
        for g in ("all",0,1,2):
            part=[(t,u) for t,u in rows if (not active or t["accepted"]) and (g=="all" or t["fit"]==g)]
            for axes in SUBSETS:
                q=[u[axes] for t,u in part]
                scores={}
                for k in PRICES:
                    hi=k.endswith("_hi")
                    a=[m[k] for m in q]
                    good=None not in a
                    scores["mean_"+k]=fmt(F(sum(a),len(a)) if good else None,hi)
                    scores["max_"+k]=fmt(max(a) if good else None,hi)
                n=len(q)
                positive=sum(v["mix_lo"]>0 for v in q)
                zero=sum(v["det_hi"]==0 for v in q)
                yield dict(fit=g,accepted_only=active,visible=labels(axes),n=n,strict=positive,
                           exact_zero=zero,unresolved=n-positive-zero,**scores)


def review(root,out):
    items=inventory(root)
    reports=defaultdict(list)
    panels=[]
    for key,(spec,work,d,intervals,field,jets,u,v,original) in sorted(items.items()):
        reports["work"].append(work)
        solutions=process(spec,d,intervals)
        panels.append((spec,solutions))
        for k,(q,a,test) in enumerate(zip(d["menu"],intervals,d["tests"],strict=True)):
            y,x,amp=q["trial"] or [None]*3
            reports["vertices"].append(dict(spec,index=k,r=q["r"],y=y,x=x,amplitude=amp,
               lo=None if a is None else fmt(a[0]),hi=None if a is None else fmt(a[1],True),
               origin=test["source"],failed=a is None))
        for axes,t in solutions.items():
            prices={k:fmt(t[k],k.endswith("_hi")) for k in PRICES}
            reports["events"].append(dict(spec,visible=labels(axes),groups=t["cells"],conflict=t["conflict"],
                                         previous=original["opposite"],**prices))
        single=[solutions[tuple(k for k in range(4) if k!=j)]["mix_lo"]>0 for j in range(4)]
        counter=solutions[()]["mix_lo"]>0
        reports["coordinates"].append(dict(spec,previous=original["opposite"],cube=counter,
             either=original["opposite"] or counter,**dict(zip(c.AXES,single)),required=sum(single)))
    reports["summary"]=list(summary(panels))
    for k,z in reports.items():
        rt.write_table(out/("cube_"+k+".csv"),z)
        print(k,len(z))
    return reports


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    review(args.root,args.out)
