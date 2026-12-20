"""Assemble an anonymous set of external control endpoints, split digests and reference tables."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import native as reader
from scripts import summarize_wave10_cg_veto as public
from scripts.wave10_review_storage import write_arrays,write_packet

SOURCE = ROOT/"paper/wave10/review"


def assemble(arrays,folder,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as d:
        base = Path(d)
        work = base/"data"
        work.mkdir()
        write_arrays(work/"endpoints.npz",arrays)
        for name in reader.FILES[1:]:
            (work/name).write_bytes((folder/name).read_bytes().replace(b"\r\n",b"\n"))
        for new,old in (("README.md","NATIVE.md"),("native.py","native.py")):
            (work/new).write_bytes((SOURCE/old).read_bytes().replace(b"\r\n",b"\n"))
        manifest = dict(format=1,draws=reader.DRAWS,seed=reader.SEED,
                        sha256={k:hashlib.sha256((work/k).read_bytes()).hexdigest() for k in reader.FILES})
        (work/"inventory.json").write_bytes((json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())
        evidence = reader.run(work,base/"checked")
        path = base/"native.zip"
        write_packet(work,path)
        path.replace(target)
    print(evidence,target.name,target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())


def build(results,target):
    folder = results/"wave10_archive/cg_veto"
    assemble(public.arrays(folder),folder,target)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path,default=ROOT/"output/review/native-audit.zip")
    args = parser.parse_args()
    build(args.results,args.out)
