"""Rebuild both external reward clocks and independently recount local reversals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import native as reader
from scripts import export_wave10_cg_veto as ledger
from pde_wm.wave10.study import read_gz

need = reader.need


def fingerprint(folder):
    """Recover ordered fields on all historical splits, keeping just two content digests per start."""
    parent = folder.parent/"cg_blocks"
    old,banks,_ = ledger.ex.records(parent)
    receipt = read_gz(folder/"preflight.json.gz")
    need(ledger.ident(receipt["study"])==receipt["id"]==ledger.BANK,"Wrong receipt")
    slots = receipt["study"]["roster"]
    out = np.empty((3,2,24128,32),np.uint8)
    for t,task in enumerate(reader.TASKS):
        for p,(precision,label) in enumerate((("f32","initial_ids_f32"),("f64","initial_ids"))):
            values = list(old[task][precision])
            for ds,_ in ledger.ex.prior.BLOCKS:
                for k in ("train","validation","test"):
                    values.extend(banks[task,ds][label][k])
            for ds,_ in ledger.ex.prior.BLOCKS:
                values.extend(slots[f"{task}_{ds}"]["fields"][precision])
            out[t,p] = np.frombuffer(bytes.fromhex("".join(values)),np.uint8).reshape(-1,32)
    return out


def empty():
    shape = (3,32,19,2,256)
    arrays = {"initial":np.full((3,32,256),np.nan)}
    for k in reader.DATES:
        arrays[k] = np.full((3,32,19,256),-1,np.int16)
    for k in reader.COMMON+reader.TRIAL:
        integer = k in ("steps","nonzero","project_bad","native_bad","disagree_early","disagree_end")
        arrays[k] = np.full(shape,-1,np.int16) if integer else np.full(shape,np.nan)
    return arrays


def put(x,key,index,value):
    raw = np.asarray(value,float)
    if x[key].dtype==np.int16:
        need(np.isfinite(raw).all() and np.array_equal(raw,raw.astype(np.int16)),"Bad integer endpoint")
    x[key][index] = raw


def arrays(folder):
    x = empty()
    x["fingerprint"] = fingerprint(folder)
    seen = set()
    count = 0
    for row in ledger.stream(folder):
        cfg = row["configuration"]
        t,b,m = reader.TASKS.index(cfg["env"]),cfg["block"],cfg["method"]
        ds,label,bank = reader.assigned(b)
        need(ds==cfg["ds"] and bank==cfg["bank"] and cfg["seed"]==(label if m in reader.METHODS[:3] else 42),
             "Unexpected training or bank label")
        for r,entry in row["outcomes"].items():
            arm = ("zero","zero") if r=="zero" else (m,r)
            j = reader.ARMS.index(arm)
            key = (t,b,j)
            if r=="zero" and key in seen:
                # The export reader checks the entire repeated zero record by digest.
                continue
            need(key not in seen and set(entry["alarms"])==set(reader.DATES),"Duplicate policy or missing alarm")
            seen.add(key)
            if j==0:
                x["initial"][t,b] = entry["initial"]
            for k,y in entry["alarms"].items():
                put(x,k,key,y)
            for h,end in enumerate(reader.ENDS):
                data = entry["by_horizon"][str(end)]
                required = reader.COMMON+(reader.TRIAL if r in reader.CLOCKS else ())
                need(set(data)==set(required),"Unexpected clock or missing endpoint")
                for k in required:
                    put(x,k,(*key,h),data[k])
        count += 1
    need(count==576 and len(seen)==3*32*19,"Missing external policy")
    return x


def recount(x,rows):
    """Reconstruct the diagnostic from field changes, effort and charges, without the local sums."""
    need(len(rows)==72,"Missing external comparisons")
    for row in rows:
        t = reader.TASKS.index(row["task"])
        obj = row["objective"]
        j = reader.ARMS.index((row["proposal"],row["rule"]))
        end = row["horizon"]
        h = reader.ENDS.index(end)
        need(obj==row["rule"],"Diagnostic without matching reward")
        def col(k,a=j):
            return x[k][t,:,a,h]
        z,c = col(obj,0),col(obj)
        u = col("norm2")
        delta = col("sum_field_delta")
        valid = np.isfinite(z)&(z>0)&np.isfinite(c)
        if obj=="project":
            local = delta-.01*u/8
            eligible = valid
        else:
            local = 256*(delta-col("last_field_delta"))-u
            eligible = valid&(col("last_norm2")==0)
        clean = np.ones_like(eligible)
        for a in (0,j):
            for k in ("numerical","physical","latent"):
                alarm = x[k][t,:,a]
                clean &= (alarm<0)|(alarm>end)
        flip = eligible&(c>z)&(local>0)
        for key,mask,majority in (("reversals",flip,"majority"),("clean_reversals",clean&flip,"clean_majority")):
            need(row[key]==int(mask.sum()) and row[majority]==int((mask.sum(1)>128).sum()),
                 "Different direct reversal count")
        if valid.all():
            signed = 100*(1.-c/z)
            saving = 100*local/z
            need(np.isclose(row["local"],saving.mean(),rtol=2.e-9,atol=1.e-8) and
                 np.isclose(row["history"],(signed-saving).mean(),rtol=2.e-9,atol=1.e-8),
                 "Different field and effort decomposition")
        else:
            need(row["local"] is None and row["history"] is None,"Survivor-only savings")


def report(folder):
    x = arrays(folder)
    tables = reader.evaluate(x)
    recount(x,tables["checks"])
    reader.write(folder,tables)
    summary = dict(jobs=576,blocks=96,proposal_starts=576*256,assigned_starts=24576,
                   historically_disjoint=False,shared_f32=len(tables["links"]),
                   original_arms=480,privileged=96,native_replays=2304,
                   seed=reader.SEED,resamples=reader.DRAWS,preflight=ledger.BANK,
                   rows={k:len(v) for k,v in tables.items()})
    (folder/"validation.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8",newline="\n")
    print("Recounted",len(tables["checks"]),"checks under matching objectives")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ledger.DEST)
    report(p.parse_args().out)
