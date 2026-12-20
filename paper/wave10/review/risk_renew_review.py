"""Audit causal nominations and sign proofs against the complete older Local population."""
import argparse
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np

if __package__:
    from . import risk_last_review as prev, risk_renew_witness as w
else:
    import risk_last_review as prev, risk_renew_witness as w

old,need,rr,rt=prev.old,prev.need,prev.rr,prev.rt
REV="93419bd90db68bcb74378221d289367e4074556e"
RUNNER="28b7da69b2429d524c0f784f0dc176e94a2a8fc4b7aa2adedf5c1bd7e1feea23"
TEST={(0,0),(0,5),(0,10)}
Z=w.Z


def artifacts():
    h=prev.artifacts("field")
    del h["wave10_risk_last.py"],h["wave10_risk_tail_feedback.py"]
    h["wave10_risk_renew.py"]=RUNNER
    for name in ("risk_impulse.py","risk_renew_witness.py"):
        src=Path(__file__).with_name(name)
        h[name]=hashlib.sha256(src.read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")).hexdigest()
    return h


def subset(y):
    return [t for t in range(493,501) if 501-t-min(w.plan(int(y["age"][t-493,0]),501-t))>=2]


def inventory(root):
    history,_=old.load(root)
    links=json.loads(gzip.decompress((root/"tail"/"ledger.json.gz").read_bytes()))
    originals={(b["info"]["config"]["fit"],b["info"]["config"]["origin"]):b
               for g in ("guard","taudit") for b in links[g]["jobs"]
               if b["info"]["config"]["env"]=="turb" and b["info"]["config"]["scheme"]=="low"}
    periods={k:subset(history["turb","low",*k][1]) for k in originals}
    need(len(originals)==48 and sum(map(len,periods.values()))==143,"old denominator")
    expected=[(g,i,k) for g in ("test","main") for i,k in enumerate(sorted(
        (k for k,x in periods.items() if x and (k in TEST)==(g=="test")),key=lambda s:(-len(periods[s]),*s)))]
    m,x=rt.panel(root,"renew")
    log=json.loads(gzip.decompress((root/"renew"/"receipts.json.gz").read_bytes()))
    need(m["revision"]==REV and m["ledger"]==rr.digest(log) and len(expected)==len(log)==36,"ledger")
    by=artifacts()
    rows=x["arrivals"]
    need(rows.shape==(143,2,43,22) and np.isfinite(rows).all(),"arrivals")
    offset=0
    work=[]
    records={}
    for item,(stage,i,key) in zip(log,expected,strict=True):
        a=item["attempts"][-1]
        c=item["config"]
        d=item["info"]
        old.rw.check_attempt(item,REV)
        need(any(t.split()[0]=="0" for t in m["exits"][stage].values()) and
             a["pid"]==a["parent_exit"]["pid"] and a["parent_exit"]["code"]==0 and
             item["job"]==f"{stage}_{i:04d}_{rr.digest(c)[:10]}","exit or scheduling")
        original=originals[key]
        b=original["info"]
        cfg=b["config"]
        link=original["attempts"][-1]
        ref=dict(group=cfg["stage"],job=original["job"],attempt=link["attempt"],records=link["records"],
                 revision=old.POLICY,summary=link["summary"],config=rr.digest(cfg))
        want=dict(stage=stage,env="turb",fit=key[0],origin=key[1],backend="cpu",periods=periods[key],
                  role="renewal_development",trace=ref,scheme="low",kernel=prev.BINARY,
                  precision="held adjoint complex128, extremes Q54 and Z144")
        need(c==want==d["config"] and d["modules"]==by and b["source_id"]==d["source"],"source")
        proof=d["audit"]
        block=rows[offset:offset+len(proof)]
        offset+=len(proof)
        need(d["receipt"]==rr.digest(proof) and [v["t"] for v in proof]==periods[key] and
             d["results"]==dict(arrivals=old.fingerprint(block)),"audit payload")
        work.append(dict(fit=key[0],start=key[1],job=item["job"],attempts=len(item["attempts"]),
                         seconds=sum(v["seconds"] for v in item["attempts"]),events=len(block),
                         search_s=sum(v["search_seconds"] for v in proof),
                         elapsed=sum(v["elapsed"] for v in proof)))
        h,y,n=history["turb","low",*key]
        for row,field in zip(proof,block,strict=True):
            t=row["t"]
            j=t-493
            current=y["future"][j]
            audit=w.audit(row,current)
            need(n==40 and row["age"]==y["age"][j,0] and row["L"]==501-t and
                 all(row[p]==q for p,q in audit.items()),"prior or audit")
            for name in ("held","immediate"):
                target=y["hold" if name=="held" else name][j,0]
                need(abs(row[name]-target)<1.e-10,"timing")
            records[key+(t,)]=(field[0]+1j*field[1],h,y,row)
    need(offset==len(records)==143,"event overlap")
    return records,work


def report(records):
    events,points,grad=[],[],[]
    for (f,s,t),(field,h,y,a) in sorted(records.items()):
        i=t-493
        ident=dict(fit=f,start=s,t=t)
        u=y["action"][i,0]
        v=y["future"][i]
        drives=w.plan(a["age"],a["L"])
        truth=float(y["actual"][i,0])
        actual=next((k for k,b in enumerate(y["future"][i:]) if not np.array_equal(b,v)),a["L"])
        need(actual in drives,"actual clock")
        both=a["opposite"]
        events.append(dict(ident,age=a["age"],max_unknown=a["L"]-min(drives),dates=len(drives),
                           actual_known=actual,take=y["accepted"][i,0],fee=u@u/800,
                           immediate=a["immediate"],actual=truth,held=a["held"],positive=a["positive"],
                           negative=a["negative"],opposite=both,stopped=a["stopped"],
                           candidates=len(a["probes"]),elapsed=a["elapsed"]))
        proofs={x["index"]:x for x in a["proofs"]}
        directions={x["r"]:x for x in a["derivatives"]}
        for r,b in directions.items():
            grad.append(dict(ident,r=r,unknown=a["L"]-r,adjoint=b["test"],coarse=b["difference"],
                             fine=b["half"],gap=abs(b["test"]-b["half"]),
                             extrapolated=abs(b["test"]-(4*b["half"]-b["difference"])/3)))
        fee=w.z.a.near(sum(w.z.a.number(x)**2 for x in u)/800,Z)
        for k,p in enumerate(a["probes"]):
            x=proofs.get(k)
            selected=x is not None and "failed" not in x
            control=p["trial"]
            estimate=a["held"]
            if control:
                delta=w.coordinates(control,v)-v
                estimate+=np.asarray(directions[p["r"]]["gradient"])@delta
            need(abs(estimate-p["estimate"])<=1.e-11,"linear response")
            if selected:
                need(x["bills"][0]==fee and len(x["radii"])==2,"action or branches")
            row=control or [None]*3
            points.append(dict(ident,index=k,r=p["r"],periods=a["L"]-p["r"],y=row[0],x=row[1],amp=row[2],
                               estimate=p["estimate"],price=p["price"],selected=x is not None,
                               low=x["lower"]/Z if selected else None,high=x["upper"]/Z if selected else None,
                               failed=x.get("failed","") if x else "",opposite=both))
    return dict(events=events,points=points,adjoint=grad)


def review(root,out):
    records,work=inventory(root)
    tables=report(records)
    tables["work"]=work
    for name,data in tables.items():
        rt.write_table(out/("renew_"+name+".csv"),data)
        print(name,len(data))
    return tables


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    review(args.root,args.out)
