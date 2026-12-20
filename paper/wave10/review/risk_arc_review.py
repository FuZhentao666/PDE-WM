"""Verify the continuous kernel, recompute all price intervals and solve the information problems."""
from pathlib import Path
from collections import defaultdict
import argparse
import gzip
import json
import numpy as np
if __package__:
    from . import risk_arc_game as game, risk_cube_review as cube
else:
    import risk_arc_game as game, risk_cube_review as cube

a,patch,need,rt,Z=cube.audit,game.patch,game.need,cube.rt,game.Z
N,P=game.N,game.P
REV="f118ec0723ff05b7b925b46509b12083c46529c1"
RUNNER="db950da46cc09e72ad100c2f6717a1d7c0775ee30a82476e7721802e4be0a94c"


def sources():
    d=a.modules()
    del d["wave10_risk_two.py"]
    d.update({"wave10_risk_patch.py":RUNNER,"risk_last_law.py":a.module_hash(patch.law.__file__),
              "risk_renew_patch.py":a.module_hash(patch.__file__)})
    return d


def inventory(root,pilot=False):
    old=cube.inventory(root)
    refs=a.source(root)
    keys=sorted(k for k,(q,w,d,iv,field,jets,u,v,p) in old.items() if p["opposite"] and q["max_unknown"]==2)
    need(keys==[(0,1,496),(0,11,496),(2,1,498),(2,9,498)],"development cases")
    work=[]
    items={k:{} for k in keys}
    versions=sources()
    for group in (("corner",) if pilot else ("corner","rest")):
        where="arc_"+group
        m,store=rt.panel(root,where)
        jobs=json.loads(gzip.decompress((root/where/"receipts.json.gz").read_bytes()))
        need(any(u.split()[0]=="0" for u in m["exits"].values()) and m["revision"]==REV
             and m["ledger"]==a.rr.digest(jobs),"version or receipt")
        expected=[(y,x,k) for y in range(N) for x in range(N) if (y==x==0)==(group=="corner") for k in keys]
        need(store["signs"].shape==(len(expected),2),"sign map")
        for j,(job,(y,x,k)) in enumerate(zip(jobs,expected,strict=True)):
            f,i,t=k
            spec,_,_,_,field,jets,u,v,p=old[k]
            link=refs[k]
            want=dict(env="turb",scheme="low",role="continuous_development",backend="cpu",kernel=a.prev.BINARY,
                      stage=group,fit=f,origin=i,t=t,source=link,y=y,x=x,
                      precision="Q54 Z144 shifted 8 by 8 arcs, degrees 4 and 3")
            a.old.rw.check_attempt(job,REV)
            end=job["attempts"][-1]
            meta=job["info"]
            need(want==meta["config"]==job["config"] and meta["modules"]==versions and
                 job["job"]==f"{group}_{j:04d}_{a.rr.digest(want)[:10]}" and end["parent_exit"]["code"]==0
                 and end["parent_exit"]["pid"]==end["pid"],"configuration or closure")
            q=meta["proof"]
            signs=store["signs"][j]
            need(meta["input"]==dict(row=a.old.fingerprint(np.stack([field.real,field.imag]))) and
                 meta["receipt"]==a.rr.digest(q) and meta["results"]==dict(signs=a.old.fingerprint(signs)) and
                 (q["x"],q["y"],q["L"])==(x,y,501-t),"input identity")
            np.testing.assert_array_equal(signs,patch.audit(q,v,u))
            need((y,x) not in items[k],"duplicate")
            items[k][y,x]=q
            work.append(dict(fit=f,start=i,t=t,y=y,x=x,job=job["job"],attempts=len(job["attempts"]),
                             seconds=sum(t["seconds"] for t in job["attempts"]),
                             failed=sum("failed" in r for r in q["rows"])))
    return {k:(old[k],items[k]) for k in keys},work


def point(rows,L,v,trial,r):
    if r==L:
        h=rows[0,0]["hold"]
        bill=sum(h["bills"])
        return [bill-h["error"],bill+h["error"]]
    coord=patch.z.produce(v,trial)
    for (y,x),d in rows.items():
        center=patch.center(v,y,x)
        z=[(i-j)/patch.SCALE for i,j in zip(coord,center)]
        if max(z[0]**2+z[1]**2,z[2]**2+z[3]**2)>1:
            continue
        b=d["rows"][2-(L-r)]
        labels=patch.high.LABELS if L-r==2 else patch.z.LABELS
        from math import prod
        u=sum(g*prod(z[j] for j in lab) for g,lab in zip(b["poly"],labels) if g)
        return [u-b["error"],u+b["error"]]
    raise ValueError("uncovered vertex")


def summary(old,rows,id):
    spec,_,design,intervals,field,jets,u,v,p=old
    L=501-spec["t"]
    age=p["age"]
    schedule=a.w.plan(age,L)
    need(schedule==[L-2,L-1,L],"truncated hold")
    for t,h in zip(design["menu"],intervals,strict=True):
        l,r=point(rows,L,v,t["trial"],t["r"])
        need(l<=h[1] and r>=h[0],"inconsistent coordinate proof")
    return dict(id,age=age,den=15-max(age,9),accepted=bool(spec["accepted"]))


def price_reports(meta,lo,hi):
    mass=meta["den"]*int(np.prod(lo.shape[1:]))
    need(mass*max(-int(lo.min()),int(hi.max()))<1<<62,"accounting")
    def weighted(t):
        return int(t.sum())+(meta["den"]-3)*int(t[2].sum())
    def interval(x,y,den):
        return game.fmt(x,den),game.fmt(y,den,True)
    data={}
    def power(t,sign):
        return sum(w*int(np.maximum(t[j]*sign,0).sum())
                   for j,w in enumerate((1,1,meta["den"]-2)))
    for name,g,h,scale in (("cost",weighted(lo),weighted(hi),P),("prob",weighted(lo>0),weighted(hi>0),1),
                           ("positive",power(lo,1),power(hi,1),P),
                           ("negative",power(hi,-1),power(lo,-1),P)):
        data[name+"_lo"],data[name+"_hi"]=interval(g,h,scale*mass)
    return dict(meta,**data,mass=mass,cross=weighted((lo<=0)&(hi>=0)))


def review(root,out,levels=((128,64),(256,128)),pilot=False):
    items,work=inventory(root,pilot)
    tables=defaultdict(list)
    tables["work"]=work
    for key,(old,rows) in items.items():
        f,i,t=key
        _,_,_,_,_,_,_,v,_=old
        label=dict(fit=f,start=i,t=t)
        for (y,x),d in sorted(rows.items()):
            for b in d["rows"]:
                ok="failed" not in b
                tables["disks"].append(dict(label,y=y,x=x,length=b["length"],failed=b.get("failed",""),
                              error=b["error"]/Z if ok else None,low=b["lower"]/Z if ok else None,
                              high=b["upper"]/Z if ok else None))
                if pilot and ok:
                    l,h=game.patch_prices(d,b,v,128,64)
                    print(label,b["length"],b["error"]/Z,l.min()/P,h.max()/P,flush=True)
        if pilot:
            continue
        meta=summary(old,rows,label)
        for n,B in levels:
            lo,hi=game.lattice(rows,v,n,B)
            group=dict(meta,n=n,B=B)
            tables["prices"].append(price_reports(group,lo,hi))
            fixed,curves=game.bounds(lo,hi,meta["den"])
            tables["fixed"].extend(dict(group,**x) for x in fixed)
            tables["curves"].extend(dict(group,**x) for x in curves)
            print("complete",key,n,B,flush=True)
            del lo,hi
    for name,rows in tables.items():
        rt.write_table(out/(("pilot_arc_" if pilot else "arc_")+name+".csv"),rows)
        print(name,len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--small",action="store_true")
    x=p.parse_args()
    review(x.root,x.out,levels=((128,64),) if x.small else ((128,64),(256,128)),pilot=x.pilot)
