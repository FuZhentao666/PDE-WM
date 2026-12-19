"""Reconstruct majority-event sensitivity directly from the independent shards."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import majority as m
from scripts.build_wave10_path_packet import withdrawal,core


def verify(products,path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        votes=[r for r in csv.DictReader(f) if r["left"]=="reversal" and r["right"]=="majority"]
    assignments=list(core.ASSIGNMENTS)
    ref={(r["environment"],int(r["dataset"])):r for r in votes}
    m.require(len(ref)==len(votes)==len(products["majority_blocks"])==96,"Missing event")
    for r in products["majority_blocks"]:
        vote=ref[r["env"],assignments[r["block"]]]
        win=r["events"]*2>r["n"] and r["bad"]==0
        m.require(int(vote["failed_starts"])==r["bad"] and int(vote["win"])==int(win),
                  "Changed original decision")
        if not r["bad"]:
            m.require(float(vote["first"])*r["n"]==r["events"],"Different count of events")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    archive=a.results/"wave10_archive"
    store=defaultdict(dict)
    withdrawal(a.results,store)
    data={name:np.stack([r[d] for d in core.ASSIGNMENTS]) for name,r in store.items()}
    products=m.compute(data)
    verify(products,archive/"replication/batch_events.csv")
    target=a.out or archive/"evidence"
    target.mkdir(parents=True,exist_ok=True)
    m.write(target,products)
    print("Sensitivity tables", {k:len(v) for k,v in products.items()})


if __name__=="__main__":
    main()
