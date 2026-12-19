"""Exact all-start sensitivity using the raw primary endpoints. No endpoint replacement."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import bounds
from scripts.build_wave10_review_packet import book,extract,PHASES
import numpy as np


def prefixes(row,found):
    c=row["configuration"]
    s=PHASES.get(c.get("preregistration",{}).get("phase"))
    if c["kind"]!="panel" or s is None or c["env"]!="turb":
        return
    d,t=c["ds"],c["seed"]
    group=(book.DATASETS if s=="cross" else tuple(k for k,_ in book.BLOCKS)).index(d)
    for arm,name in (("contrast","contrast_extended_0.25_history"),("zero","zero")):
        if arm=="contrast" and t==42:
            continue
        data=row["metrics"]["rows"][name]
        hist=data["by_horizon"]
        costs=np.asarray(hist["500"]["raw_cost"],float)
        fit=book.TRAIN.index(t) if s=="cross" and arm=="contrast" else 0
        for i in np.flatnonzero(np.isnan(costs)):
            path=np.asarray([hist[str(h)]["raw_cost"][i] for h in (20,50,100,200)],float)
            bounds.require(np.all(np.isfinite(path)) and path[0]>0 and np.all(np.diff(path)>=0)
                           and int(data["first_physical"][i])>200 and int(data["first_nonfinite"][i])>200,
                           "Missing or alarmed prefix")
            key=(s,arm,group,fit,int(i))
            info=dict(split=s,env="turb",arm=arm,group_index=group,fit_index=fit,
                      start_index=int(i),horizon=200,cost=float(path[-1]))
            bounds.require(found.setdefault(key,info)==info,"Different shared prefix")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    out=a.out or a.results/"wave10_archive/evidence"
    found={}
    data=extract(a.results,observe=lambda r:prefixes(r,found))
    observed=[found[k] for k in sorted(found)]
    rows=bounds.compute(data)
    pairs=bounds.differences(data,observed)
    out.mkdir(exist_ok=True,parents=True)
    bounds.write(out/"completion.csv",rows)
    bounds.write(out/"prefixes.csv",observed)
    bounds.write(out/"completion_pairs.csv",pairs)
    print("Optimistic score bounds",len(rows),"paired",len(pairs))


if __name__=="__main__":
    main()
