"""Compare the marginal failure bounds from per-start records and per-arm counts."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import recompute as reader
from scripts import build_wave10_review_packet as packet
from scripts.build_wave10_evidence import require, rows


def verify(records,detail,blocks):
    index={(r["environment"],r["arm"],int(r["dataset"])):r for r in detail}
    require(len(index)==len(detail) and len(blocks)==32 and len(records)==15,"Unexpected panel")
    for row in records:
        group=[index[row["env"],row["arm"],d] for d,_ in blocks]
        counts=[int(r["failure"]) for r in group]
        require(all(r["n"]=="256" and int(r["assigned_training"])==t for r,(_,t) in zip(group,blocks,strict=True))
                and row["failed"]==sum(counts) and row["affected"]==sum(k>0 for k in counts)
                and row["invalid"]==sum(int(r["invalid"]) for r in group)
                and 0<=row["alarms"]<=row["failed"]<=row["alarms"]+row["invalid"]
                and row["rate"]==sum(counts)/8192,"Changed failure accounting")
        for name,charge in (("upper95",1),("upper15",15)):
            # Compare against the defining integer inequality using the product of survivor counts.
            target=math.prod(256-c for c in counts)/(20*charge*256**32)
            require(math.isclose((1-row[name])**32,target,rel_tol=4.e-12),"Different risk bound")


def run(results,out):
    data=packet.extract(results)
    detail=rows(results/"wave10_archive/replication/per_arm.csv")
    items=list(reader.block_risk(data))
    verify(items,detail,packet.book.BLOCKS)
    out.mkdir(parents=True,exist_ok=True)
    reader.write(out/"block_risk.csv",items)
    print("Verified",len(items),"arms on",sum(r["starts"] for r in items),"start-arm pairs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    run(a.results,a.out or a.results/"wave10_archive/evidence")
