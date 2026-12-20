"""Certify the extra depth restrictions independently of any proposal heuristic."""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import time
import os
import numpy as np
if __package__:
    from . import risk_cube_review as cube, risk_star as s, risk_cube_grid as probe
else:
    import risk_cube_review as cube, risk_star as s, risk_cube_grid as probe

a,rt,need,w=cube.audit,cube.rt,cube.need,s.w
Z=s.Z
REV="e40a080368ac0e8d59779b0e01db6469d1ed3aa5"
RUNNER="e5c5f9b7bb0d7ed2860e15f4a122487f0989533a070743f359544c872a1d8aff"
PILOT={(0,0,493),(0,10,495)}
MODE="Q54 Z144 oriented stars at independent coordinates"


def modules():
    return dict(a.r.artifacts(),**{"wave10_risk_star.py":RUNNER,
                                    "risk_star.py":a.module_hash(s.__file__)})


def pressure(lower,k):
    """If the center is correct, at least d-k single-coordinate neighbors are wrong."""
    d=len(lower)-1
    need(all(x>0 for x in lower) and 0<=k<d,"strict margins")
    loss=d-k
    return F(loss,1)/(F(loss,lower[0])+sum(F(1,x) for x in lower[1:]))


def masks(data):
    out={}
    for key,(spec,_,d,ints,_,_,_,_,p) in data.items():
        signs=[int(ints[j][0]>0)-int(ints[j][1]<0) for j in d["labels"]]
        order=len(s.dependencies(signs))
        need((order>0)==bool(p["opposite"]),"changed set")
        out[key]=dict(spec,depth=order,available=len(s.active(p)),selected=0<order<len(s.active(p)))
    need(len(out)==143 and sum(v["selected"] for v in out.values())==33,"selection")
    return out


def inventory(root):
    data=cube.inventory(root)
    selection=masks(data)
    keys=sorted((k for k,t in selection.items() if t["selected"]),key=lambda k:(k[2],k[0],k[1]))
    blob={k:(x[4],None,None,x[-1]) for k,x in data.items()}
    postings={}
    for stage,label in (("pilot","star_pilot"),("stars","stars")):
        loc=[key for key in keys if (key in PILOT)==(stage=="pilot")]
        it=a.inventory(root,label,REV,stage,blob,loc,modules(),"star_development",MODE)
        for k,x,proof,work in it:
            spec,_,_,_,field,jets,u,v,p=data[k]
            flags=s.check(proof,p,u)
            np.testing.assert_array_equal(x["flags"],flags)
            work.update(attempted=len(proof["attempts"]),explored=len(proof["rows"]),
                        fallback=proof["table"] is not None,success=flags[0]!=0)
            postings[k]=(spec,field,jets,u,v,p,proof,work)
    need(len(postings)==33,"job coverage")
    return selection,postings


def prices(spec,proof):
    out=[]
    for i,z in enumerate(proof["rows"]):
        b=z["result"]
        ok="failed" not in b
        vals=z["trial"] or [None]*3
        out.append(dict(spec,index=i,r=z["r"],y=vals[0],x=vals[1],b=vals[2],failure=b.get("failed",""),
                        lo=cube.fmt(b["lower"]) if ok else None,
                        hi=cube.fmt(b["upper"],True) if ok else None,sign=s.signed(b)))
    return out


def review(root,out):
    events,post=inventory(root)
    results=[]
    collect=[]
    probes=[]
    work=[]
    paid=[]
    for k,row in sorted(events.items()):
        old=row["depth"]
        d=row["available"]
        found=k in post and post[k][-1]["success"]
        results.append(dict(row,success=found,proved=d if found else old))
        if k not in post:
            continue
        spec,_,_,u,v,p,q,stats=post[k]
        work.append(stats)
        paid.extend(prices(spec,q))
        for i,opt in enumerate(q["attempts"]):
            for j,(point,src) in enumerate(zip(opt["points"],opt["ids"],strict=True)):
                r,y,x,b=point
                probes.append(dict(spec,attempt=i,method=opt["method"],success=opt["success"],index=src,
                                   variable=(["center"]+[cube.c.AXES[l] for l in s.active(p)])[j],
                                   r=r,y=y,x=x,b=b,forecast=opt["estimates"][j]))
        if found:
            opt=q["attempts"][-1]
            values=[q["rows"][j]["result"] for j in opt["ids"]]
            lb=[max(t["lower"],-t["upper"]) for t in values]
            ub=[max(t["upper"],-t["lower"]) for t in values]
            for b in range(d):
                collect.append(dict(spec,method=opt["method"],dimension=d,k=b,min_margin=cube.fmt(min(lb)),
                           lower=cube.fmt(pressure(lb,b)),upper=cube.fmt(pressure(ub,b),True) if b==d-1 else None))
    grouped=Counter((int(q["accepted"]),q["available"],q["depth"],q["proved"]) for q in results)
    by=[dict(accepted=k,available=v,original=b,proved=h,count=t) for (k,v,b,h),t in sorted(grouped.items())]
    for name,items in (("work",work),("events",results),("summary",by),("bills",paid),
                       ("tests",probes),("margins",collect)):
        rt.write_table(out/("star_"+name+".csv"),items)
        print(name,len(items),flush=True)
    print("support",Counter((q["proved"],q["available"]) for q in results),flush=True)


def replay(task):
    now=time.monotonic()
    spec,field,jets,u,v,p,q,work=task
    d=dict(menu=[{k:z[k] for k in ("r","trial")} for z in q["rows"]])
    L=501-spec["t"]
    paths=[[v]*z["r"]+[probe.grid.other.turn(v,z["trial"])]*(L-z["r"]) for z in d["menu"]]
    answers={k:probe.grid.simulate(field,jets,u,np.array(paths),cfg) for k,cfg in probe.grid.other.SPECS.items()} if paths else {}
    out=[]
    for i,z in enumerate(q["rows"]):
        price=z["result"]
        costs={k:val[i] for k,val in answers.items()}
        failed=not all(np.isfinite(x) for x in costs.values())
        miss=not failed and "failed" not in price and not price["lower"]/Z<=costs["low"]<=price["upper"]/Z
        out.append(dict(spec,index=i,failed=failed,nominal_miss=miss,**costs,
                        flip_time=None if failed else np.sign(costs["time"])!=np.sign(costs["low"]),
                        flip_full=None if failed else np.sign(costs["full"])!=np.sign(costs["low"])))
    check={}
    for grid,z in answers.items():
        def valid(opt):
            signs=np.sign(z[opt["ids"]])
            return bool(np.isfinite(signs).all() and signs[0] and (signs[1:]==-signs[0]).all())
        check[grid]=any(valid(b) for b in q["attempts"])
        check["original_"+grid]=valid(q["attempts"][-1]) if work["success"] else None
    return out,dict(spec,success=work["success"],pid=os.getpid(),seconds=time.monotonic()-now,
                    **{k:check.get(k) for k in ("low","time","full","original_low","original_time","original_full")})


def grids(root,out,workers):
    _,post=inventory(root)
    need(1<=workers<=36,"grid budget")
    results={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(replay,x):k for k,x in post.items()}
        for r in as_completed(futures):
            key=futures[r]
            results[key]=r.result()
            print("checked",key,flush=True)
    paths=[z for k in sorted(results) for z in results[k][0]]
    work=[results[k][1] for k in sorted(results)]
    for name,result in (("grid",paths),("grid_work",work)):
        rt.write_table(out/("star_"+name+".csv"),result)
    need(not any(q["nominal_miss"] for q in paths),"independent price outside interval")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--grid",type=int)
    args=p.parse_args()
    if args.grid:
        grids(args.root,args.out,args.grid)
    else:
        review(args.root,args.out)
