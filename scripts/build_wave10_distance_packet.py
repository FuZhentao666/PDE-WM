"""Package the paired distances and compare every branch to the intervention release."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import distances
from scripts.wave10_review_storage import write_packet


def build(results,interventions,out):
    source=ROOT/"paper/wave10/review"
    archived=results/"wave10_archive/separation"
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        base=Path(tmp)/"reader"
        base.mkdir()
        for src,name in ((source/"distances.py","distances.py"),(source/"DISTANCES.md","README.md"),
                         (archived/"paired.csv","paired.csv"),(archived/"paths.npz","distances.npz")):
            data=src.read_bytes()
            (base/name).write_bytes(data if name.endswith(".npz") else data.replace(b"\r\n",b"\n"))
        distances.main(base,interventions,None)
        file=Path(tmp)/"package.zip"
        write_packet(base,file)
        with ZipFile(file) as z:
            distances.need(z.testzip() is None and len(z.namelist())==4,"Packet check failed")
        file.replace(out)
    print(out.name,out.stat().st_size,"bytes",hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--interventions",type=Path,default=ROOT/"output/review/interventions-audit.zip")
    p.add_argument("--out",type=Path,default=ROOT/"output/review/distances-audit.zip")
    a=p.parse_args()
    build(a.results,a.interventions,a.out)
