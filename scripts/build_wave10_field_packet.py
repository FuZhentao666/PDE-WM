"""Check the independent replay against its parent and package the small physical problem."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import field_check as verify
from scripts import export_wave10_field_case as capture
from scripts.wave10_review_storage import write_packet

SOURCE=ROOT/"paper/wave10/review"


def build(results,out,charges=None):
    source=results/"wave10_archive/field_case"
    capture.inspect(source)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as d:
        folder=Path(d)/"material"
        folder.mkdir()
        for k in ("fields.npz","trials.npz"):
            shutil.copyfile(source/k,folder/k)
        for src,dst in [(source/"endpoints.csv","reference.csv"),(SOURCE/"FIELD.md","README.md"),
                        (SOURCE/"field_trial.py","field_trial.py"),(SOURCE/"field_check.py","field_check.py")]:
            (folder/dst).write_bytes(src.read_bytes().replace(b"\r\n",b"\n"))
        (folder/"inventory.json").write_text(json.dumps(verify.inventory(folder),sort_keys=True,indent=2)+"\n",
                                              encoding="ascii",newline="\n")
        subprocess.run([sys.executable,"-B","-I",folder/"field_check.py","--charges",
                        charges or out.parent/"charges-audit.zip","--out",Path(d)/"verified"],check=True)
        packet=Path(d)/"ready.zip"
        write_packet(folder,packet)
        packet.replace(out)
    print(out.name,out.stat().st_size,verify.checksum(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"output/review/field-audit.zip")
    p.add_argument("--charges",type=Path)
    args=p.parse_args()
    build(args.results,args.out,args.charges)
