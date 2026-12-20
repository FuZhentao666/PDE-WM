"""Compare the new Jets receipts with an independent regeneration of the assigned inputs."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import build_wave10_input_packet as primary
from scripts import replay_wave10_refit_inputs as draw


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def reference(ds, preparation, panel):
    sizes = dict(train_100=256, val_id=32, test_id=256, test_ood=256, test_drift=256)
    p, m = preparation["metrics"], panel["metrics"]
    need(ds==preparation["dataset_seed"]==panel["dataset_seed"] and
         preparation["environment"]==panel["environment"]=="jets" and
         m["prepare_id"]==primary.digest(p), "Unlinked jobs")
    # A failed numerical fit still contributes to the risk study. An unavailable
    # input bank or teacher stream precludes a claim of complete reconstruction.
    need(set(p["initial_id"])==set(p["starts"])==set(p["split_hashes"])==set(sizes)
         and "bank" in p and len(m["continuations"])==8, "Incomplete input records")
    starts = {}
    for k,n in sizes.items():
        ids = p["starts"][k]
        need(n==len(ids)==len(set(ids)), "Split size mismatch")
        starts[k] = dict(tensor=p["initial_id"][k], ordered=primary.digest(ids))
    bank = p["bank"]
    need(bank["eval_seed"]==740000+ds and bank["hashes"]["initial"]==starts["test_id"]["tensor"]
         and bank["input_id"]==primary.digest(bank["hashes"]), "Mismatched test bank")
    teachers = []
    for j, rec in enumerate(m["continuations"]):
        need(rec["training_seed"]==5_000_000+100*ds+j and rec["ds"]==ds and rec["split"]=="train_100",
             "Unassigned teacher")
        teachers.append(rec["input_id"])
    need(len(set(teachers))==8, "Repeated teacher inputs")
    return dict(env="jets",dataset=ds,sizes=sizes,starts=starts,fields=p["split_hashes"],
                bank=bank["hashes"],input_id=bank["input_id"],teachers=teachers)


def references(archive, history=None):
    from scripts import export_wave10_precision as export
    records = export.records(archive/"jets_precision", history=history)
    return [reference(ds,*pair) for ds,(pair,_) in zip(draw.SEEDS,records,strict=True)]


def validate(rows, generated):
    need(tuple(row["dataset"] for row in rows)==draw.SEEDS and
         (generated["generated"],generated["starts"],generated["splits"],generated["teachers"])==
         (320,337920,1600,2560) and generated["complete"] is True and
         generated["threads"]==1 and 1<=generated["workers"]<=320 and
         0<generated["process_seconds"]<math.inf, "Incomplete generation")
    need(generated["source"]==sha256(primary.code()).hexdigest(), "Changed generator")
    expected = {str(row["dataset"]):primary.digest(row) for row in rows}
    actual = generated["receipts"]
    missing = set(actual).symmetric_difference(expected)
    changed = [k for k in expected if k in actual and expected[k]!=actual[k]]
    need(not missing and not changed,
         f"Input discrepancy for {len(missing)} absent or extra and {len(changed)} changed recipes "
         f"{sorted(missing)[:4]} {changed[:4]}")
    return rows


def platform_check(doc, draws=None):
    expected={"initial":4325376, "gaussian":4325376, "states":166848,
              "evaluation_noise":4617216, "forcing":384000, "filter_spec":2112,
              "fixed_gaussian":4325376, "fixed_gaussian_and_filter":4325376,
              "change_gaussian_locally":4325376}
    source=sha256(primary.code()).hexdigest()
    diagnostic=sha256((primary.SOURCE/"precision.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    need(doc["diagnostic"]==diagnostic and len(doc["blocks"])==2, "Missing platform records")
    totals={k:dict(entries=0,changed=0,maximum=0.) for k in expected}
    for ds,block in zip(draw.SEEDS[:2],doc["blocks"],strict=True):
        w,v=block["windows"],block["linux_avx2"]
        need(w["reference"]==v["reference"] and w["reference"]["cpu"]=="AVX512" and
             v["local"]["cpu"]==w["local"]["cpu"]=="AVX2" and
             v["local"]["inputs"]==v["reference"]["inputs"] and
             v["local"]["bank"]==v["reference"]["bank"],"Changed Linux comparison")
        if draws is not None:
            need(w["reference"]["inputs"]==draws[str(ds)],"Platform mismatch with independent draw")
        for item in (w,v):
            need(all(r["code"]==source and r["seed"]==ds for r in (item["reference"],item["local"])),
                 "Different platform inputs")
            need(set(item["comparison"])==set(expected),"Missing comparison")
            for k,m in item["comparison"].items():
                need(m["entries"]==expected[k] and 0<=m["changed"]<=expected[k] and
                     0<=m["max_absolute"]<math.inf and (m["changed"]==0)==(m["max_absolute"]==0),
                     "Invalid discrepancy")
                if item is w:
                    t=totals[k]
                    t["changed"]+=m["changed"]
                    t["entries"]+=m["entries"]
                    t["maximum"]=max(t["maximum"],m["max_absolute"])
                if item is v or k in ("states","forcing","filter_spec","fixed_gaussian","fixed_gaussian_and_filter"):
                    need(m["changed"]==0,"Unexpected differences in "+k)
        q=w["comparison"]
        need(q["change_gaussian_locally"]==q["initial"] and
             q["initial"]["changed"]>q["gaussian"]["changed"]>0, "Failed field intervention")
    return totals


def checked(archive, *, history=None, receipt=None):
    path = receipt or archive/"evidence/refit_inputs.json"
    generated=json.loads(path.read_bytes())
    platform_check(json.loads((archive/"evidence/refit_precision.json").read_bytes()),generated["receipts"])
    return validate(references(archive,history), generated)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ROOT/"results/wave10_archive")
    p.add_argument("--history",type=Path)
    p.add_argument("--receipt",type=Path)
    a = p.parse_args()
    rows=checked(a.archive,history=a.history,receipt=a.receipt)
    print("Matched",len(rows),"Jets datasets, 1600 split payloads, 320 test banks and 2560 teacher inputs")
