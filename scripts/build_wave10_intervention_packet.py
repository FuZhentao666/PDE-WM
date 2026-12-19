"""Build the anonymous local-decision packet from both closed intervention ledgers."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from paper.wave10.review import interventions as reader
from scripts import export_wave10_veto as veto, export_wave10_margin as margin
from scripts.wave10_review_storage import write_arrays,write_packet

SOURCE=ROOT/"paper/wave10/review"
EXPORT={"veto":veto,"margin":margin}
ASSIGNMENTS=veto.s.BLOCKS
require=reader.require


def raw_columns(r,study,arm,part,cols):
    m=r["metrics"]
    v=m["rows"][arm]
    def matrix(source):
        data=np.column_stack([source[k] if k!="initial" else m["initial"] for k in cols])
        return data.astype("<f8")
    if part=="path":
        return np.stack([matrix(v["by_horizon"][str(h)]) for h in reader.HORIZONS[study]])
    if part=="window":
        return np.stack([matrix(r["windows"][arm][str(h)]) for h in reader.HORIZONS[study]])
    if part=="order":
        return matrix(r["checks"][arm]["order"])
    return matrix(v["work"] if part=="work" else v)


def collect(archive):
    arrays={k:np.empty(shape,dtype="<f8") for k,shape in reader.schema()}
    parents={}
    for s in reader.STUDIES:
        seen=set()
        for r in EXPORT[s].records(archive/s):
            c=r["configuration"]
            row=(c["train_ds"],c["seed"],c["ds"],c["evaluation"])
            b=ASSIGNMENTS.index(row)
            e=c["env"]
            j=reader.SOLVERS.index(c["scheme"])
            key=e,b,j
            require(key not in seen and e in reader.TASKS,"Block contributed twice")
            seen.add(key)
            m=r["metrics"]
            require(set(m["rows"])==set(reader.ARMS[s]),"Unexpected intervention")
            if s=="veto":
                parents[key]=(m["input_id"],m["sources"]["contrast"])
            else:
                require(parents[key]==(m["parent_id"],m["sources"]["contrast"]) and
                        c["subset"]==list(range(16)),"Mismatched intervention subset")
            for arm in reader.ARMS[s]:
                for part,cols in reader.layout(s,arm).items():
                    array=arrays["_".join((s,e,arm,part))]
                    values=raw_columns(r,s,arm,part,cols)
                    require(values.shape==array[b,j].shape,"Assignment size changed")
                    array[b,j]=values
        require(len(seen)==192,"Incomplete panel")
    return arrays


def reference(archive,keys):
    tables=sorted(set(k[:2] for k in keys))
    ref={}
    for s,table in tables:
        with (archive/s/(table+".csv")).open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                arm=row["left"] if table in ("paired","window_pair") else row["arm"]
                key=(s,table,row["env"],row.get("scheme",""),row.get("horizon","500"),
                     arm,row.get("right",""),row["metric"])
                if key in keys:
                    require(key not in ref and row["blocks"]=="32","Mismatched reference entry")
                    ref[key]=tuple(row[k] for k in ("mean","ci_low","ci_high"))
    require(ref.keys()==keys,"Missing comparisons "+str(sorted(keys-ref.keys())[:2]))
    return ref


def prepare(directory,arrays,ref):
    write_arrays(directory/"starts.npz",arrays)
    reader.dump(directory/"estimates.csv",ref)
    for name,target in (("interventions.py","interventions.py"),("INTERVENTIONS.md","README.md")):
        (directory/target).write_bytes((SOURCE/name).read_bytes().replace(b"\r\n",b"\n"))
    hashes={k:sha256((directory/k).read_bytes()).hexdigest()
            for k in ("starts.npz","estimates.csv","interventions.py","README.md")}
    labels=["training_set","training_label","starts","noise"]
    inventory={"sha256":hashes,"blocks":[dict(zip(labels,block)) for block in ASSIGNMENTS],
               "prefixes":reader.HORIZONS,"solvers":reader.SOLVERS,
               "columns":{s:{k:reader.layout(s,k) for k in reader.ARMS[s]} for s in reader.STUDIES}}
    (directory/"inventory.json").write_bytes((json.dumps(inventory,indent=2,sort_keys=True)+"\n").encode())
    reader.main(directory,None)


def build(root,out):
    archive=root/"wave10_archive"
    arrays=collect(archive)
    ref=reference(archive,reader.results(arrays).keys())
    with TemporaryDirectory() as scratch:
        folder=Path(scratch)
        prepare(folder,arrays,ref)
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=out.with_suffix(".zip.preparing")
        write_packet(folder,tmp)
        with ZipFile(tmp) as z:
            require(z.testzip() is None and len(z.namelist())==5,"Unexpected packet contents")
        tmp.replace(out)
    print(len(ref),"checks",out.stat().st_size,"bytes",sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path,default=ROOT/"output/review/interventions-audit.zip")
    opt=parser.parse_args()
    build(opt.results,opt.out)
