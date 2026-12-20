"""Cover every admissible renewal, including the date forced by the maximum segment age."""
import argparse
import json
import gzip
from pathlib import Path
from itertools import product


if __package__:
    from . import risk_arc_review as review
else:
    import risk_arc_review as review

a,game,p,need,Z,P,N,rt=review.a,review.game,review.patch,review.need,review.Z,review.P,review.N,review.rt
REV="692b10af51b9d01bb703af14f64ea00bdf5ef804"
RUNNER="2ab6ac88191f4fad2d9a0b725b1bdc0771b563a0605330e10e9c847e36042be1"


def narrowed(row,v,n,B):
    """An enclosure over a whole arc from the union over all subcells."""
    lo,hi=game.patch_prices(row,row,v,n,B)
    return [int(lo.min())*(Z//P),int(hi.max())*(Z//P)]


def recombine(earlier,dates,late,L,arcs):
    need(set(arcs)==set(product(range(N),repeat=2)),"incomplete arcs")
    for limits in arcs.values():
        if limits is not None:
            need(limits[0]<=limits[1] and (earlier is None or
                 max(earlier[0],limits[0])<=min(earlier[1],limits[1])),"inconsistent domain")
    early=earlier
    if all(x is not None for x in arcs.values()):
        refined=[min(x[0] for x in arcs.values()),max(x[1] for x in arcs.values())]
        early=refined if earlier is None else [max(earlier[0],refined[0]),min(earlier[1],refined[1])]
    return a.two.merge(early,late,dates,L)


def inventory(root):
    data,_=a.r.inventory(root)
    bounds,_=a.table(root,data)
    prior=json.loads(gzip.decompress((root/"two"/"receipts.json.gz").read_bytes()))
    left={k for k,q in bounds.items() if a.two.sign(q)==0}
    candidates={(j["config"]["fit"],j["config"]["origin"],j["config"]["t"]):j for j in prior}
    need(len(left)==6 and set(candidates)==set(bounds),"wrong unresolved set")
    expected=[(y,x,k) for y in range(N) for x in range(N) for k in sorted(left)]
    versions=review.sources()
    del versions["wave10_risk_patch.py"]
    versions["wave10_risk_refine.py"]=RUNNER
    m,store=rt.panel(root,"refine_renew",label="refine")
    ledger=json.loads(gzip.decompress((root/"refine_renew"/"receipts.json.gz").read_bytes()))
    need(any(status.split()[0]=="0" for status in m["exits"].values()) and m["revision"]==REV and
         m["ledger"]==a.rr.digest(ledger) and store["signs"].shape==(384,1),"incomplete refinement")
    items={k:{} for k in left}
    work=[]
    for j,(job,(y,x,k)) in enumerate(zip(ledger,expected,strict=True)):
        f,s,t=k
        z=candidates[k]
        end=z["attempts"][-1]
        ref=dict(job=z["job"],attempt=end["attempt"],config=a.rr.digest(z["config"]),revision=a.REV,
                 summary=end["summary"],records=end["records"])
        want=dict(z["config"],role="refined_development",stage="refine",y=y,x=x,prior=ref,
                  precision="Q54 Z144 shifted 8 by 8 arcs, earliest date order 4")
        a.old.rw.check_attempt(job,REV)
        last=job["attempts"][-1]
        info=job["info"]
        need(job["job"]==f"refine_{j:04d}_{a.rr.digest(want)[:10]}" and
             job["config"]==info["config"]==want and info["modules"]==versions and
             last["parent_exit"]["code"]==0 and last["parent_exit"]["pid"]==last["pid"],"execution")
        d=info["proof"]
        need(d["length"]==2 and d["L"]==501-t and d["y"]==y and d["x"]==x and
             info["input"]==z["info"]["input"] and a.rr.digest(d)==info["receipt"] and
             info["results"]==dict(signs=a.old.fingerprint(store["signs"][j])),"receipt")
        field,h,old,past=data[k]
        if "failed" in d:
            need(store["signs"][j,0]==-2 and "poly" not in d,"incomplete calculation")
        else:
            L=d["L"]
            u=old["action"][t-493,0]
            fee=p.z.a.near(sum(p.z.a.number(g)**2 for g in u)/800,Z)
            need(d["degree"]==4 and len(d["bills"])==L-1 and d["bills"][0]==fee and
                 1<=d["prior"]<=d["error"] and len(d["poly"])==495 and
                 len(d["radii"])==2 and all(0<=g<Z for g in d["radii"]),"order, charge or error")
            lo,hi=p.high.bound(d["poly"]+[0]*506,d["error"])
            need(lo==d["lower"] and hi==d["upper"] and
                 int(lo>0)-int(hi<0)==store["signs"][j,0],"domain bounds")
        items[k][y,x]=d
        work.append(dict(fit=f,start=s,t=t,y=y,x=x,job=job["job"],attempts=len(job["attempts"]),
                         seconds=sum(b["seconds"] for b in job["attempts"]),failure=d.get("failed"),
                         error=d.get("error",0)/Z if "error" in d else None))
    return data,bounds,items,candidates,work


def report(root,out):
    data,bounds,items,jobs,work=inventory(root)
    table=[]
    arc=[]
    for k,rows in sorted(items.items()):
        f,s,t=k
        field,h,y,past=data[k]
        L=501-t
        i=t-493
        v=y["future"][i]
        label=dict(fit=f,start=s,t=t)
        q=jobs[k]["info"]["proof"]
        early=a.two.intersect(q["early"])
        dates=q["dates"]
        old=bounds[k]
        valid={}
        for n,B in ((128,64),(256,128)):
            intervals={}
            for key,d in sorted(rows.items()):
                current=None
                if "failed" not in d:
                    low,high=narrowed(d,v,n,B)
                    if key in valid:
                        low=max(low,valid[key][0])
                        high=min(high,valid[key][1])
                    need(low<=high,"contradictory subcells")
                    current=valid[key]=[low,high]
                intervals[key]=current
                arc.append(dict(label,y=key[0],x=key[1],n=n,B=B,
                                lo=None if current is None else game.fmt(low,Z),
                                hi=None if current is None else game.fmt(high,Z,True)))
            interval=recombine(early,dates,q["late"],L,intervals)
            need(interval is not None and interval[0]/Z<=y["actual"][i,0]<=interval[1]/Z,"original realization")
            for g in past["proofs"]:
                if "failed" not in g:
                    need(g["upper"]>=interval[0] and g["lower"]<=interval[1],"wrong pulse")
            bounds[k]=interval
            table.append(dict(label,n=n,B=B,age=past["age"],dates=len(dates),actual=y["actual"][i,0],
                              old_width=a.width(old),new_width=a.width(interval),sign=a.two.sign(interval),
                              lower=game.fmt(interval[0],Z),upper=game.fmt(interval[1],Z,True)))
    events=list(a.classify(root,data,bounds))
    tables=dict(work=work,arcs=arc,limits=table,events=events,counts=list(a.counts(events)))
    for k,rows in tables.items():
        rt.write_table(out/("refine_"+k+".csv"),rows)
        print(k,len(rows))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args(argv)
    report(args.root,args.out)


if __name__=="__main__":
    main()
