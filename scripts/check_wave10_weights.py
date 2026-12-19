"""Validate sensitivity summaries against the original block assignments."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from paper.wave10.review import weights
from scripts.build_wave10_review_packet import extract


def verify(products,reference):
    with reference.open(encoding="utf-8-sig",newline="") as f:
        events=[r for r in csv.DictReader(f) if r["left"]=="contrast"]
    lookup={(r["environment"],r["right"],int(r["dataset"])):r for r in events}
    weights.need(len(lookup)==len(events)==len(products["weight_blocks"])==384,"Missing assignments")
    for r in products["weight_blocks"]:
        v=lookup.pop((r["env"],r["reference"],r["dataset"]))
        weights.need(int(v["training_label"])==r["label"] and int(v["win"])==r["paired"] and
                     int(v["failed_starts"])==r["failures"],"Incorrect primary block")
        if not r["invalid"]:
            weights.need(math.isclose(float(v["first"]),r["paired_pp"],rel_tol=1.e-10,abs_tol=1.e-10),
                         "Changed gain")
    weights.need(not lookup,"Extra rows")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    archive=a.results/"wave10_archive"
    products=weights.compute(extract(a.results))
    verify(products,archive/"replication/batch_events.csv")
    dest=a.out or archive/"evidence"
    dest.mkdir(parents=True,exist_ok=True)
    weights.write(dest,products)
    for r in products["weight_blocks"]:
        if r["paired"]!=r["pooled"]:
            print(r)


if __name__=="__main__":
    main()
