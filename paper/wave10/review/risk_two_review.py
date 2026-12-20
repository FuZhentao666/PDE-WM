"""Verify the two-period population, all support unions and the full Local denominator."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from . import risk_renew_review as r, risk_two_response as two
else:
    import risk_renew_review as r, risk_two_response as two

need,rt,rr,old,prev,w=r.need,r.rt,r.rr,r.old,r.prev,r.w
REV="13167c5bbe232b94982b090ff6ee9419f9c40562"
RUNNER="a305cd1c1daf136bb73fe35527ce9ad671d25368265a3e9775975b69f6e31f7b"
Z=w.Z


def source(root):
    log=json.loads(gzip.decompress((root/"renew"/"receipts.json.gz").read_bytes()))
    refs={}
    for job in log:
        b=job["config"]
        a=job["attempts"][-1]
        for j,t in enumerate(b["periods"]):
            refs[b["fit"],b["origin"],t]=dict(group=b["stage"],job=job["job"],attempt=a["attempt"],
               config=rr.digest(b),revision=r.REV,summary=a["summary"],records=a["records"],index=j)
    return refs


def inventory(root,label,rev,stage,records,keys,modules,role,precision):
    refs=source(root)
    m,store=rt.panel(root,label)
    jobs=json.loads(gzip.decompress((root/label/"receipts.json.gz").read_bytes()))
    need(m["revision"]==rev and m["ledger"]==rr.digest(jobs) and any(
        u.split()[0]=="0" for u in m["exits"].values()),"unchecked family")
    need(len(keys)==len(jobs) and all(len(rows)==len(keys) for rows in store.values()),"wrong denominator")
    for i,(key,job) in enumerate(zip(keys,jobs,strict=True)):
        f,s,t=key
        field,h,y,p=records[key]
        c=job["config"]
        a=job["attempts"][-1]
        old.rw.check_attempt(job,rev)
        d=job["info"]
        expected=dict(env="turb",scheme="low",role=role,backend="cpu",kernel=prev.BINARY,
                      stage=stage,fit=f,origin=s,t=t,source=refs[key],precision=precision)
        need(c==expected==d["config"] and d["modules"]==modules and job["job"]==f"{stage}_{i:04d}_{rr.digest(c)[:10]}"
             and a["pid"]==a["parent_exit"]["pid"] and a["parent_exit"]["code"]==0,"source or exit")
        x={k:b[i] for k,b in store.items()}
        need(d["input"]==dict(row=old.fingerprint(np.stack([field.real,field.imag]))) and
             d["results"]=={k:old.fingerprint(row) for k,row in x.items()} and
             d["receipt"]==rr.digest(d["proof"]),"array payload")
        budget=dict(fit=f,start=s,t=t,job=job["job"],attempts=len(job["attempts"]),
                    seconds=sum(b["seconds"] for b in job["attempts"]))
        yield key,x,d["proof"],budget


def module_hash(src):
    return hashlib.sha256(Path(src).read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")).hexdigest()


def modules():
    hashes=r.artifacts()
    del hashes["risk_impulse.py"],hashes["risk_tailbound.py"]
    hashes.update({"risk_two_response.py":module_hash(two.__file__),"wave10_risk_two.py":RUNNER})
    return hashes


def validate(q,L,dates,v,u):
    early,late=q["early"],q["late"]
    need(q["L"]==L and q["dates"]==dates and len(early) in (1,2),"wrong support")
    fst=two.intersect(early[:1])
    need([j["degree"] for j in early]==([4] if two.sign(fst) else [4,5]),"branch rule")
    need([j["degree"] for j in late]==([3] if L-1 in dates else []),"late component")
    for b in early+late:
        if "failed" in b:
            need("eligible" not in b and "poly" not in b,"failed result")
            continue
        final=b["degree"]==3
        d=b["degree"]
        labels=two.last.LABELS if final else two.LABELS
        need(b["scale"]==Z and b["periods"]==(1 if final else 2) and
             len(b["bills"])==L+1-b["periods"] and
             b["bills"][0]==two.a.near(sum(two.a.number(t)**2 for t in u)/800,Z) and
             len(b["radii"])==2 and all(0<=k<Z for k in b["radii"]) and b["error"]>=b["prior_error"]>=1,
             "clock or residual")
        need(len(b["poly"])==len(labels) and not any(t for t,m in zip(b["poly"],labels) if len(m)>2*d),
             "degree or coefficient count")
        if final:
            new=two.last.narrow(b,v,L in dates)
            need(all(b[k]==y for k,y in new.items()),"late support")
        else:
            need(b["eligible"]==two.restrict(b,v),"early support")
    first=two.intersect(early)
    union=two.merge(first,late,dates,L)
    need(q["interval"]==union,"missing date")
    return [two.sign(t) for t in (fst,first,two.intersect(late),union)]


def width(b):
    return None if b is None else (b[1]-b[0])/Z


def table(root,records,redo=None,fft=two.m.fft):
    eligible=[k for k,(_,h,y,p) in records.items() if p["L"]-min(w.plan(p["age"],p["L"]))==2]
    keys=sorted([k for k in eligible if not records[k][3]["opposite"]],key=lambda k:(k[2],k[0],k[1]))
    need(len(keys)==34 and len(eligible)==38,"scope")
    items=inventory(root,"two",REV,"both",records,keys,modules(),"two_period_development",
                    "Q54 Z144 state order 4 then 5 if ambiguous, last order 3")
    out=defaultdict(list)
    bounds={}
    matched=0
    for key,x,b,work in items:
        f,s,t=key
        i=t-493
        field,h,y,p=records[key]
        L=501-t
        v,u=y["future"][i],y["action"][i,0]
        dates=w.plan(int(y["age"][i,0]),L)
        signs=validate(b,L,dates,v,u)
        np.testing.assert_array_equal(signs,x["signs"])
        interval=bounds[key]=b["interval"]
        actual=float(y["actual"][i,0])
        if interval is not None:
            need(interval[0]/Z<=actual<=interval[1]/Z,"actual outside")
            for g in p["proofs"]:
                if "failed" not in g:
                    need(g["upper"]>=interval[0] and g["lower"]<=interval[1],"witness outside")
        e,l=b["early"],b["late"]
        out["work"].append(dict(work,elapsed=b["seconds"],four=signs[0],early=signs[1],late=signs[2],
                                joint=signs[3],width=width(interval),early_width=width(two.intersect(e)),
                                fifth=len(e)==2,stopped=sum("failed" in c for c in e+l)))
        for z in e+l:
            domain=z.get("eligible")
            out["order"].append(dict(fit=f,start=s,t=t,degree=z["degree"],error=z.get("error",0)/Z if domain else None,
                                     seconds=z["seconds"],failed=z.get("failed"),sign=two.sign(domain),width=width(domain)))
        if redo and (redo=="all" or redo==f"{f}.{s}.{t}"):
            start=w.flow.unpack(field[None],64,21)[0]
            new=two.prove(start,two.a.field(h["jets"]),u,v,dates,L,fft)
            need(prev.trimmed(new)==prev.trimmed(b),"integer replay")
            matched+=1
            print("verified",key,flush=True)
    need(not redo or matched>0,"redo selector")
    return bounds,out


def classify(root,records,bounds):
    data,_=prev.inventory(root)
    audit=defaultdict(list)
    for key,payload in sorted(data.items()):
        prev.decisions(key,*payload,audit)
    events={(q["fit"],q["start"],q["t"]):q for q in audit["events"] if q["local_path"]}
    need(len(events)==44 and not set(events)&set(records),"late population")
    for a in audit["actions"]:
        if a["arm"]!="local":
            continue
        key=a["fit"],a["start"],a["t"]
        n=int(a["unknown"])
        d=a["D"]
        opposite=False
        lo=hi=None
        s=0
        if n==1:
            q=events[key]
            lo,hi,s,opposite=q["lower"],q["upper"],q["sign"],q["opposite"]
            need(not q["miss"] and not q["wrong"] and a["accepted"]==q["pass_now"],"wrong terminal branch")
        elif n>=2:
            p=records[key][3]
            need(n==p["L"]-min(w.plan(p["age"],p["L"])),"unregistered period")
            opposite=p["opposite"]
            limit=bounds.get(key)
            if limit is not None:
                lo,hi=[v/Z for v in limit]
                s=two.sign(limit)
        need(not (s and opposite) and (not s or s*d>0),"contradiction")
        kind="known" if not n else ("ambiguous" if opposite else
               "costly" if s>0 else "saves" if s<0 else "open")
        yield dict(fit=key[0],start=key[1],t=key[2],max_unknown=n,accepted=a["accepted"],actual=d,
                   lower=lo,upper=hi,clear=s,opposite=opposite,classification=kind)


def counts(data):
    for active in (False,True):
        for m in (*range(8),"uncertain","all"):
            q=[x for x in data if (not active or x["accepted"]) and (x["max_unknown"]==m or m=="all"
                                     or (m=="uncertain" and x["max_unknown"]>=1))]
            sizes={k:sum(x["classification"]==k for x in q) for k in ("known","ambiguous","costly","saves","open")}
            need(sum(sizes.values())==len(q),"unclassified")
            yield dict(accepted_only=active,max_unknown=m,n=len(q),**sizes,actual_positive=sum(x["actual"]>0 for x in q),
                       charged_ambiguous=sum(x["actual"]>0 and x["opposite"] for x in q))


def review(root,out,redo=None,fft=two.m.fft):
    data,_=r.inventory(root)
    bounds,results=table(root,data,redo,fft)
    local=list(classify(root,data,bounds))
    need(len(local)==384 and len({(x["fit"],x["start"],x["t"]) for x in local})==384,"population")
    results.update(events=local,counts=list(counts(local)))
    for k,rows in results.items():
        rt.write_table(out/("two_"+k+".csv"),rows)
        print(k,len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--redo",help="all or fit.start.t")
    p.add_argument("--kernel",type=Path,help="trusted locally compiled transform")
    args=p.parse_args()
    fn=two.m.fft
    if args.kernel:
        if __package__:
            from . import risk_fixed_fft as kernel
        else:
            import risk_fixed_fft as kernel
        fn=kernel.Transform(args.kernel)
        kernel.parity(fn)
    review(args.root,args.out,args.redo,fn)
