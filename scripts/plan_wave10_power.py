#!/usr/bin/env python3
"""Use only identified development variance components for sample-size planning."""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10.study import write_csv


def halfwidth_factor(size, power=.8, alpha=.05):
    return NormalDist().inv_cdf(1.-alpha/(2*size))+NormalDist().inv_cdf(power)


def sensitivity(v,d,s,n,tests=12):
    se = (float(v["dataset"])/d+float(v["train"])/s+float(v["trajectory"])/(d*n)
          +float(v["interaction"])/(d*s)+float(v["residual"])/(d*s*n))**.5
    return halfwidth_factor(tests)*se


def plan(path):
    with open(path,encoding="utf-8",newline="") as f:
        records = {r["pair"]:r for r in csv.DictReader(f)}
    out = []
    for env in ("ks","jets","turb"):
        gain = "0.5" if env=="ks" else "0.25"
        schedule = "stationary" if env=="ks" else "multi_jump"
        root = f"observer/{env}/{schedule}/bw/default/"
        lhs = f"{root}contrast_extended_{gain}/h500"
        for arm in ("state","direct","fir","zero"):
            name = f"{arm}_extended_{gain}" if arm!="zero" else arm
            row = records[f"{lhs} vs {root}{name}/h500"]
            if not math.isclose(sensitivity(row,3,5,256,1),float(row["mde_d3_s5_n256"]),rel_tol=1.e-7):
                raise ValueError("Failed to reconstruct the unadjusted planning calculation")
            out.append(dict(environment=env,amplitude=gain,reference=arm,development_pp=float(row["effect"]),
                            **{key:float(row[key]) for key in ("dataset","train","trajectory","interaction","residual")},
                            **{f"mde_{d}x{s}x{n}":sensitivity(row,d,s,n) for d,s,n in (
                                (3,5,256),(3,5,512),(3,8,256),(5,8,256),(5,8,512),(5,12,256))}))
    return out


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,default=ROOT/"results/wave10_archive/development/power.csv")
    ap.add_argument("--output",type=Path,default=ROOT/"results/wave10_archive/planning/observer_mde.csv")
    args = ap.parse_args()
    rows=plan(args.input)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_csv(args.output,rows)
    print("Normal-approximation sensitivity in percentage points with 12 comparisons")
    for row in rows:
        print(row["environment"],row["reference"],
              *[round(row[k],4) for k in ("development_pp","mde_3x5x256","mde_3x5x512","mde_5x8x256")])
