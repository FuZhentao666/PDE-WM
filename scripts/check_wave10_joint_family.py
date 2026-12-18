"""Sensitivity over all 187 directional success events, preserving the earlier 155."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import check_wave10_families as base, check_wave10_ks_signs as ks
from scripts.check_wave10_families import exact, ensure, read

CHARGE = 187


def recalculate(row):
    entry = dict(row)
    _,adj,limit,passes = exact(row["wins"],CHARGE)
    entry.update(all_size=CHARGE,all_adjusted_p=adj,all_lower=limit,all_passes=passes,
                 changes=int(passes!=row["passes"]))
    ensure(passes<=entry["passes"],"Pooled inference promoted an event")
    return entry


def additional(folder):
    ks.tables(folder,ks.files(folder))
    for row in read(folder/"sign_tests.csv"):
        wins = int(row["wins"])
        p,adjusted,lower,registered = exact(wins,32)
        event = "/".join(row[k] for k in ("event","model","observer","variant"))
        entry = recalculate(dict(family="ks_blocks",environment="ks",event_or_left=event,right="",
                                 wins=wins,blocks=32,raw_p=p,original_size=32,adjusted_p=adjusted,
                                 lower=lower,passes=registered))
        for field,target in (("simultaneous_lower","lower"),("pooled_lower","all_lower"),("pooled","all_adjusted_p"),
                             ("passes","passes"),("passes_pooled","all_passes")):
            ensure(math.isclose(float(row[field]),entry[target],rel_tol=1.e-11,abs_tol=1.e-13),"Inconsistent KS bound")
        yield entry


def run(archive,out):
    previous,report = base.audit(archive)
    rows = [recalculate(r) for r in previous]
    rows.extend(additional(archive/"ks_blocks"))
    sizes = dict(base.FAMILIES,ks_blocks=32)
    ensure(report["assigned"]==155 and Counter(r["family"] for r in rows)==sizes and
           len(rows)==CHARGE==len({tuple(r[k] for k in ("family","environment","event_or_left","right"))
                                   for r in rows}),"Missing or duplicated test")
    summary = dict(assigned=CHARGE,votes=32*CHARGE,blocks_per_test=32,
                   threshold=min(w for w in range(33) if exact(w,CHARGE)[3]),families={})
    for name,count in sizes.items():
        group = [r for r in rows if r["family"]==name]
        summary["families"][name] = dict(tests=count,passes=sum(r["passes"] for r in group),
                                         retained=sum(r["all_passes"] for r in group),
                                         threshold=min(w for w in range(33) if exact(w,count)[3]))
    summary.update(passed=sum(r["passes"] for r in rows),retained=sum(r["all_passes"] for r in rows))
    out.mkdir(exist_ok=True,parents=True)
    with (out/"sensitivity.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (out/"audit.json").write_bytes((json.dumps(summary,indent=2,allow_nan=False)+"\n").encode())
    print(summary)
    return summary


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    a = args.results/"wave10_archive"
    run(a,args.out or a/"joint_family")
