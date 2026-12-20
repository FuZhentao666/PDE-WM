"""Independent physical-space cross-check of every multi-period renewal probe and actual continuation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import time

import numpy as np

if __package__:
    from . import risk_renew_review as audit, risk_last_grid as other
else:
    import risk_renew_review as audit, risk_last_grid as other

w,need,rt=audit.w,audit.need,audit.rt
flow=other.flux


def simulate(field,jets,u,paths,spec):
    n,k,l=spec
    op=other.Advective(spec)
    z=flow.unpack(field[None],n,k)
    pulse=(u[:,None,None]*flow.unpack(jets,n,k)).sum(0)
    m=len(paths)
    a=np.repeat(z,2*m,axis=0)
    bills=np.full(m,.00125*np.sum(u**2))
    for i,timepoints in enumerate(np.swapaxes(paths,0,1)):
        f=np.stack([flow.forcing(q,n) for q in timepoints]*2)
        if not i:
            f[m:]+=pulse
        a,q=op.period(a,f)
        bills+=q[m:]-q[:m]
    return bills


def replay(key,field,jets,command,future,record,truth,prior,ints):
    tic=time.perf_counter()
    f,s,t=key
    labels=dict(fit=f,start=s,t=t)
    v=future[0]
    limit=len(future)
    rows=record["probes"]
    proposals=[np.stack([v]*p["r"]+[other.turn(v,p["trial"])]*(limit-p["r"])) for p in rows]
    paths=np.stack([future]+proposals)
    results={k:simulate(field,jets,command,paths,cfg) for k,cfg in other.SPECS.items()}
    proofs={b["index"]:b for b in record["proofs"]}
    if ints:
        spectrum=flow.unpack(field[None],64,21)[0]
        for i,b in proofs.items():
            fresh=w.certify(spectrum,w.z.a.field(jets),command,v,limit,rows[i])
            need(dict(index=i,**fresh)==b,"integer budget discrepancy")
    # Rebuild the old nominal Local arrival from period 493. Keep the original arrival in grid contrasts.
    first,controls,drives=prior
    op=other.Advective(other.SPECS["low"])
    arrival=flow.unpack(first[None],64,21)
    maps=flow.unpack(jets,64,21)
    for u,b in zip(controls,drives,strict=True):
        src=flow.forcing(b,64)+(u[:,None,None]*maps).sum(axis=0)
        arrival,_=op.period(arrival,src[None])
    diff=float(np.max(np.abs(arrival-flow.unpack(field[None],64,21))))
    need(diff<1.e-10,"incoming field")
    cases=[]
    for k,p in enumerate([dict(price=truth)]+rows):
        j=k-1
        data={name:x[k] for name,x in results.items()}
        finite=all(np.isfinite(r) for r in data.values())
        primary=data["low"]
        gap=abs(primary-p["price"]) if finite else None
        proof=proofs.get(j)
        missed=False
        if finite and proof and "failed" not in proof:
            missed=not (proof["lower"]/w.Z<=primary<=proof["upper"]/w.Z)
        cases.append(dict(labels,index=j,selected=proof is not None,opposite=record["opposite"],
                          price=p["price"],**data,finite=finite,nominal_miss=missed,disc=gap,
                          flip_time=None if not finite else np.sign(data["time"])!=np.sign(primary),
                          flip_full=None if not finite else np.sign(data["full"])!=np.sign(primary)))
    return cases,dict(labels,pid=os.getpid(),integers=ints,seconds=time.perf_counter()-tic,
                      arrival=diff,records=len(cases),certificates=len(proofs))


def review(root,out,workers,ints=False,limit=None):
    data,_=audit.inventory(root)
    need(1<=workers<=36,"worker count")
    calls=[]
    for key,(field,h,y,a) in sorted(data.items())[:limit]:
        f,s,t=key
        i=t-493
        past=h["incoming"][s],y["executed"][:i,0],y["future"][:i]
        calls.append((key,field,h["jets"],y["action"][i,0],y["future"][i:],a,y["actual"][i,0],past,ints))
    done={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(replay,*z):k for k,z in enumerate(calls)}
        for j in as_completed(jobs):
            k=jobs[j]
            done[k]=j.result()
            print("checked",k,done[k][1],flush=True)
    events=[x for k in sorted(done) for x in done[k][0]]
    work=[done[k][1] for k in sorted(done)]
    rt.write_table(out/"renew_grid.csv",events)
    rt.write_table(out/"renew_grid_work.csv",work)
    need(all(not x["nominal_miss"] and (x["disc"] or 0)<1.e-8 for x in events),"nominal mismatch")
    print("closed",len(work),len(events),"invalid",sum(not x["finite"] for x in events))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--integers",action="store_true")
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    review(args.root,args.out,args.workers,args.integers,args.limit)
