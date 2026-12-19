"""Export all paired distance ledgers and six prespecified first starts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_separation_ledger as lg
from pde_wm.wave10.common import sha
from scripts import replay_wave10_separation as worker
from scripts.replay_wave10_crossing import put, array_bytes

PIN="18a96e5296a28508b2cf9bf7a4f5dc5def1bb093"
SOURCE="68a0f9381b4a76072bfeb29b952049e87834c104f6ba0a07329fb220ab928a83"
EXAMPLES=(0,1,64,65,128,129)
LABELS=worker.margin.LABELS
need=lg.need


def measure(raw,meta):
    lg.validate_shape(raw)
    flags=lg.alarms(meta,LABELS)
    with np.errstate(invalid="ignore",over="ignore"):
        data=lg.compute(raw,flags)
    lg.validate_parent(data,meta,LABELS)
    return data


def check_examples(raw,book):
    need(set(raw)==set(lg.FIELDS),"Missing example measurements")
    for j,i in enumerate(EXAMPLES):
        x={k:v[j] for k,v in raw.items()}
        lg.validate_shape(x,n=1)
        alarms={k:book[k][i,:,:1] for k in ("numerical","physical","latent")}
        with np.errstate(invalid="ignore",over="ignore"):
            sample=lg.compute(x,alarms)
        for k,v in sample.items():
            need(np.array_equal(v,book[k][i,:,:1],equal_nan=True),"Changed example trajectory "+k)


def write(path,book,examples):
    with ZipFile(path,"x") as z:
        for k in lg.KEYS:
            put(z,k+".npy",array_bytes(book[k]))
        for k in lg.FIELDS:
            put(z,"example_"+k+".npy",array_bytes(examples[k]))


def read(path):
    with np.load(path,allow_pickle=False) as npz:
        need(len(npz.files)==len(lg.KEYS)+len(lg.FIELDS) and
             set(npz.files)==set(lg.KEYS)|{"example_"+k for k in lg.FIELDS},"Changed archive fields")
        book={k:npz[k] for k in lg.KEYS}
        examples={k:npz["example_"+k] for k in lg.FIELDS}
    need(all(v.shape==(worker.TOTAL,lg.A,lg.N) for v in book.values()),"Missing paired distances")
    need(all(len(v)==len(EXAMPLES) for v in examples.values()),"Incomplete examples")
    check_examples(examples,book)
    return book


def export(parents,veto,work,out):
    need(worker.version()==SOURCE,"Different replay implementation")
    jobs=worker.assignments(parents,veto)
    need(all((work[j["configuration"]["experiment_id"]]/"receipt.json").is_file() for j in jobs),
         "Wait for all distance assignments")
    rows=[]
    examples=[]
    observations=[]
    for i,parent in enumerate(jobs):
        name=parent["configuration"]["experiment_id"]
        folder=work/name
        hardware=worker.parent.read(folder/"receipt.json")["binding"]["hardware"]
        rec=worker.receipt(parent,folder,SOURCE,hardware)
        need(rec["version"]==PIN and len(hardware)>0,"Missing version or execution target")
        with np.load(folder/"distance.npz",allow_pickle=False) as obj:
            data={k:obj[k] for k in obj.files}
        reduced=measure(data,parent["metrics"])
        observations.append(reduced)
        if i in EXAMPLES:
            examples.append({k:np.ascontiguousarray(v[...,:1,:]) for k,v in data.items()})
        rows.append({k:rec[k] for k in ("binding","seconds","method","checks","result","pytorch","version")})
        if (i+1)%16==0:
            print("Checked",i+1,flush=True)
    records={k:np.stack([u[k] for u in observations]) for k in lg.KEYS}
    times={k:np.stack([u[k] for u in examples]) for k in lg.FIELDS}
    check_examples(times,records)
    out.mkdir(parents=True,exist_ok=False)
    path=out/"paths.npz"
    write(path,records,times)
    check=read(path)
    need(all(np.array_equal(v,check[k],equal_nan=True) for k,v in records.items()),"Damaged export")
    info=dict(procedure=worker.PROTOCOL,source=SOURCE,commit=PIN,files=sha(path),jobs=rows,
              examples=EXAMPLES,labels=LABELS,periods=worker.TOTAL*lg.A*lg.N*lg.H)
    (out/"manifest.json").write_text(json.dumps(info,sort_keys=True,indent=2,allow_nan=False)+"\n",
                                     encoding="ascii",newline="\n")
    print("Verified paired decisions",info["periods"],flush=True)


def load(parents,veto,folder):
    jobs=worker.assignments(parents,veto)
    info=json.loads((folder/"manifest.json").read_bytes())
    need(info["source"]==worker.version()==SOURCE and info["procedure"]==worker.PROTOCOL
         and info["commit"]==PIN and tuple(info["examples"])==EXAMPLES and tuple(info["labels"])==LABELS
         and info["periods"]==worker.TOTAL*lg.A*lg.N*lg.H and info["files"]==sha(folder/"paths.npz"),
         "Wrong distance fingerprint")
    records=read(folder/"paths.npz")
    for i,(job,row) in enumerate(zip(jobs,info["jobs"],strict=True)):
        hardware=row["binding"]["hardware"]
        need(row["binding"]==worker.binding(job,SOURCE,hardware) and row["version"]==PIN and
             row["checks"]==25*lg.N*lg.H and row["method"] in ("expanded","paired") and row["seconds"]>0,
             "Reordered or incomplete histories")
        lg.validate_parent({k:v[i] for k,v in records.items()},job["metrics"],LABELS)
    return jobs,records,info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parents",type=Path,default=worker.MARGIN)
    p.add_argument("--veto",type=Path,default=worker.VETO)
    p.add_argument("--work",type=Path,default=worker.WORK)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    export(args.parents,args.veto,args.work,args.out)
