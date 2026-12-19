"""Exact all-start sensitivity using the raw primary endpoints. No endpoint replacement."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import bounds
from scripts.build_wave10_review_packet import extract


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    out=a.out or a.results/"wave10_archive/evidence"
    rows=bounds.compute(extract(a.results))
    out.mkdir(exist_ok=True,parents=True)
    bounds.write(out/"completion.csv",rows)
    print("Optimistic score bounds",len(rows))


if __name__=="__main__":
    main()
