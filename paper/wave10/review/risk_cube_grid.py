"""Reintegrate the paired coordinate interventions at the same arrivals with an advective RHS."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import time
import os
import numpy as np

if __package__:
    from . import risk_cube_review as reader, risk_renew_grid as grid
else:
    import risk_cube_review as reader, risk_renew_grid as grid

c,need,Z,rt=reader.c,reader.need,reader.Z,reader.rt


def replay(task):
    spec,work,d,intervals,field,jets,u,v,_=task
    tick=time.perf_counter()
    L=501-spec["t"]
    keys={k:spec[k] for k in ("fit","start","t")}
    paths=np.array([[v]*q["r"]+[grid.other.turn(v,q["trial"])]*(L-q["r"]) for q in d["menu"]])
    values={k:grid.simulate(field,jets,u,paths,cfg) for k,cfg in grid.other.SPECS.items()}
    vertices=[]
    for i,q in enumerate(intervals):
        costs={k:r[i] for k,r in values.items()}
        finite=all(np.isfinite(x) for x in costs.values())
        miss=bool(finite and q is not None and not q[0]/Z<=costs["low"]<=q[1]/Z)
        vertices.append(dict(keys,index=i,**costs,finite=finite,nominal_miss=miss,
                   flip_time=None if not finite else np.sign(costs["time"])!=np.sign(costs["low"]),
                   flip_full=None if not finite else np.sign(costs["full"])!=np.sign(costs["low"])))
    changes=[]
    for known in reader.SUBSETS:
        certified=c.solve(d["values"],d["labels"],intervals,known)
        observed={}
        for name,row in values.items():
            if not np.isfinite(row).all():
                observed[name]=None
                continue
            ratios=[float(x).as_integer_ratio() for x in row]
            scale=max(b for a,b in ratios)
            units=[(a*(scale//b),)*2 for a,b in ratios]
            q=c.solve(d["values"],d["labels"],units,known)
            observed[name]=float(q["mix_lo"]/scale)
        changes.append(dict(keys,visible=reader.labels(known),strict=certified["mix_lo"]>0,**observed))
    return vertices,changes,dict(keys,pid=os.getpid(),seconds=time.perf_counter()-tick)


def review(root,out,workers):
    data=reader.inventory(root)
    need(1<=workers<=36,"workers")
    done={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(replay,a):key for key,a in data.items()}
        for j in as_completed(jobs):
            k=jobs[j]
            done[k]=j.result()
            print("checked",k,done[k][-1],flush=True)
    rows=[q for k in sorted(done) for q in done[k][0]]
    losses=[q for k in sorted(done) for q in done[k][1]]
    work=[done[k][2] for k in sorted(done)]
    for k,a in (("grid",rows),("grid_regret",losses),("grid_work",work)):
        rt.write_table(out/("cube_"+k+".csv"),a)
    need(len(rows)==1620 and len(losses)==2288 and not any(v["nominal_miss"] for v in rows),"nominal check")
    print("verified",len(work),len(rows),len(losses),"invalid",sum(not x["finite"] for x in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    review(args.root,args.out,args.workers)
