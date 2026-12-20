"""Offline reproduction of the locked eight tests, with optional per-start replay."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
BASIC=("decisions","margins","resources")
EXTENDED=("start_audit","methods","pairs","physics_blocks","timing_blocks","costs",
          "forecasts","forecast_bins","forecast_rank","forecast_pairs","grid_starts","grid_outcomes",
          "grid_signs","grid_pulses","jump_instant","jump_retention","jump_matched")
MODULES=("start_audit","confirm_control","confirm_prediction","confirm_resolution")


def compare(left,right):
    """Allow small floating differences while keeping IDs, integer counts and blanks exact."""
    with left.open(encoding="utf8",newline="") as a, right.open(encoding="utf8",newline="") as b:
        changed=0
        n=0
        for n,(s,t) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True),1):
            for j,(x,y) in enumerate(zip(s,t,strict=True),1):
                if x==y:
                    continue
                if n==1 or not x or not y or x.lstrip("-").isdigit() and y.lstrip("-").isdigit():
                    raise ValueError(f"Changed value in {left.name} row {n}, column {j}")
                if not (math.isfinite(float(x)) and math.isfinite(float(y)) and
                        math.isclose(float(x),float(y),rel_tol=2.e-9,abs_tol=2.e-11)):
                    raise ValueError(f"Different values in {left.name} row {n}, column {j}")
                changed+=1
    if n<2:
        raise ValueError("empty "+left.name)
    return n-1,changed


def run(root, out, starts=None, workers=1, compare_to_release=True):
    if not 1<=workers<=4:
        raise ValueError("Use 1 to 4 readers")
    env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
             OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
             MKL_THREADING_LAYER="SEQUENTIAL", NUMEXPR_NUM_THREADS="1")
    root=root.resolve()
    out=out.resolve()
    def execute(name,*args):
        subprocess.run([sys.executable,"-B","-P","-m","paper.wave10.review.risk_"+name,*map(str,args)],
                       env=env,check=True,cwd=ROOT)
    execute("registration",root/"registration","--release")
    if starts is not None:
        starts=starts.resolve(strict=True)
    out.mkdir(parents=True,exist_ok=False)
    execute("receipts","verify",root,out)
    execute("block_audit",root,out)
    expected=set(BASIC)
    if starts is not None:
        def read(name):
            print("Reading",name,flush=True)
            execute(name,root,starts,out)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(read,MODULES))
        expected.update(EXTENDED)
    if {p.stem for p in out.glob("*.csv")}!=expected:
        raise ValueError("unexpected output inventory")
    if compare_to_release:
        for name in sorted(expected):
            file=name+".csv"
            n,changes=compare(out/file,root/"confirmation"/file)
            print(file,n,"data rows",changes,"small floating differences")
    print("Completed",len(expected),"tables, output",out,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"results"/"wave10_risk")
    parser.add_argument("--starts",type=Path,help="risk-starts.zip or directory of released NPZ files")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--out",type=Path,required=True,help="new directory only")
    parser.add_argument("--rebuild",action="store_true",help="skip final CSV comparison when first exporting tables")
    args=parser.parse_args()
    run(args.root,args.out,args.starts,args.workers,not args.rebuild)
