"""Verify the inertia of finite cost differences by exact independent recursions."""
from pathlib import Path
import argparse
import csv
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review.horizons import examples


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    rows=examples()
    dest=args.results/"wave10_archive/theory/horizons.csv"
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("rates","horizon","case","positive","negative","null"))
        w.writerows(rows)
    print("Exact finite-horizon matrix checks",len(rows))


if __name__=="__main__":
    main()
