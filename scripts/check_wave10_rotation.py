"""Post hoc orientation contrasts and a NumPy-only audit of all shear H20--500 arrays."""
import argparse
import csv
from io import BytesIO
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import rotation as ro
from scripts import export_wave10_shear as export


def arrays(folder):
    labels = export.ident(ro.LABELS)
    lookup = {}
    for record in export.records(folder):
        c,m = record["configuration"],record["metrics"]
        key = (c["scheme"],c["axis"],c["amplitude"])
        ro.require(key not in lookup and labels==m["labels"],"Changed context or column order")
        ro.require(all(np.all(np.array(m["first_"+k])==-1) for k in ("nonfinite","monitor","physical")),
                   "A branch failed, extend the analysis explicitly")
        lookup[key] = np.stack([np.stack([m["by_horizon"][str(h)][k] for k in ro.FIELDS],axis=-1)
                                for h in ro.HORIZONS])
    ro.require(set(lookup)==set(ro.SETTINGS),"Incomplete shear panels")
    return np.stack([lookup[key] for key in ro.SETTINGS]).astype("<f8")


def compare(rows,folder):
    fields = ("scheme","axis","amplitude","info","rule","horizon")
    with (folder/"paired.csv").open(encoding="utf8",newline="") as f:
        by_rule = {tuple(r[k] for k in fields):float(r["gain"]) for r in csv.DictReader(f)
                   if r["comparison"]=="policy" and r["ref_rule"]=="plan"}
    ro.require(len(rows)==1080 and len(by_rule)==2880,"Incomplete comparison")
    for r in rows:
        for axis in ("parallel","transverse"):
            key = tuple(str({**r,"axis":axis}[k]) for k in fields)
            ro.require(abs(r[axis]-by_rule[key])<1.e-9,"Disagreement on a policy comparison")


def packet(dest,v):
    source = ROOT/"paper/wave10/review"
    data = BytesIO()
    np.save(data,v,allow_pickle=False)
    items = {"rotation.py":(source/"rotation.py").read_bytes().replace(b"\r\n",b"\n"),
             "README.md":(source/"ROTATION.md").read_bytes().replace(b"\r\n",b"\n"),
             "rotation.npy":data.getvalue()}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(dest,"w") as z:
        for name,body in sorted(items.items()):
            info = zipfile.ZipInfo(name)
            info.compress_type=zipfile.ZIP_DEFLATED
            info.create_system=3
            info.external_attr=0o100644<<16
            z.writestr(info,body)
    with zipfile.ZipFile(dest) as z:
        ro.require(z.testzip() is None and set(z.namelist())==set(items),"Bad packet")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=export.DEST)
    p.add_argument("--packet",type=Path)
    args = p.parse_args()
    v = arrays(args.out)
    rows = list(ro.contrasts(v))
    compare(rows,args.out)
    ro.save(args.out/"orientation.csv",rows)
    if args.packet:
        packet(args.packet,v)
    print(len(rows),"paired changes in policy differences verified")


if __name__=="__main__":
    main()
