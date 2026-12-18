#!/usr/bin/env python3
"""Audit the chain of independent input certificates. Never use measured outcomes."""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10.study import write_gz,read_gz,write_csv,digest
from pde_wm.wave10.locked_evidence import require
from pde_wm.wave10 import internal_study as plan


def proof(folder):
    """Collect every original certificate and renewal, including unchanged rounds."""
    db={}
    for series in ("internal","replica"):
        records=[]
        for where in sorted((folder/"cfs_audit").glob(series+"_*")):
            prior=json.loads((where/"before.json").read_text(encoding="utf-8"))
            audit=json.loads((where/"audit.json").read_text(encoding="utf-8"))
            records.append(dict(id=where.name,prior=prior,audit=audit))
        last=json.loads((folder/"certificates"/(series+".json")).read_text(encoding="utf-8"))
        db[series]=dict(rounds=records,last=last)
    return db


def script_digests():
    data=(ROOT/"scripts/verify_wave10_cfs.py").read_bytes().replace(b"\r\n",b"\n")
    options=(data,data.replace(b"\n",b"\r\n"),data.rstrip(b"\n")+b"\r\n")
    return {hashlib.sha256(x).hexdigest() for x in options}


def check_chain(payload,pins,samples=None):
    """Check old and new receipts, permitting only the recorded nanosecond changes."""
    require(plan.sealed() and plan.LOCK==pins["protocol_sha256"] and plan.config_digest()==pins["config_sha256"],
            "Registration differs")
    allowed=script_digests()
    table=[]
    for series in ("internal","replica"):
        want={f"data/wave10/d{c['ds']}/{ {'turb':'ns2d_turb_switch','jets':'ns2d_jets_switch','ks':'ks1d_burnin'}[c['env']] }_dataset.pt"
              for c in plan.recipes(series+"_generate")}
        data=payload[series]
        previous=None
        stable=None
        for record in data["rounds"]:
            initial,a=record["prior"],record["audit"]
            require(a["series"]==series and record["id"].startswith(series+"_"),"Wrong certificate collection")
            require(a["checker"] in allowed and a["pins"]==pins,"Changed verification program or frozen study")
            require(initial["registration"]==plan.LOCK and all(pins[k]==initial["source"][k] for k in
                    ("git_commit","source_sha256")),"Unexpected producer version")
            require(digest(initial)==a["before"] and (previous is None or previous==a["before"]),
                    "Broken certificate chain")
            require(set(initial["files"])==set(a["payloads"])==want,"Some input files were not checked")
            if stable is None:
                stable=a["payloads"]
            require(stable==a["payloads"],"Dataset digest changed across verifications")
            fresh={k:v.copy() for k,v in initial["files"].items()}
            if samples is not None:
                for key,item in fresh.items():
                    require(samples[key]["actual_sha256"]==stable[key] and digest(samples[key])==item[2],
                            "Different recorded generator output")
            for path,(past,current) in a["mtime_ns"].items():
                require(past==fresh[path][1] and current!=past,"Incorrect timestamp history")
                fresh[path][1]=current
            previous=digest(dict(initial,files=fresh))
            require(previous==a["after"],"An update differs in more than its timestamp")
            table.append(dict(series=series,round_id=record["id"],time_utc=a["time_utc"],files=len(want),
                              timestamps=len(a["mtime_ns"]),before=a["before"],after=a["after"],
                              digest_set=digest(stable)))
        require(previous and previous==digest(data["last"]),"No verified chain to final certificate")
    return table


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--collect",type=Path,help="Root with certificates and cfs_audit from the production host")
    ap.add_argument("--out",type=Path)
    ap.add_argument("--with-generators",action="store_true",help="After release verify against published job records")
    args=ap.parse_args()
    folder=args.results/"wave10_archive"/"planning"
    dest=args.out or folder
    pins=json.loads((folder/"source_lock.json").read_text(encoding="utf-8"))
    payload=proof(args.collect) if args.collect else read_gz(folder/"cfs_receipts.json.gz")
    samples=None
    if args.with_generators:
        from pde_wm.wave10.records import read_records
        stems=[f"confirm_{e}_{d}_inputs" for e in plan.ENVS for d in plan.DATA_SEEDS]
        stems.extend(f"replica_{e}_{j}" for e in plan.ENVS for j in range(8))
        samples={r["metrics"]["path"]:r["metrics"] for r in read_records(args.results,stems)
                 if r["configuration"]["kind"]=="generate"}
        require(len(samples)==111,"Expected 111 generated banks")
    rows=check_chain(payload,pins,samples)
    if args.collect or args.out:
        dest.mkdir(exist_ok=True,parents=True)
        write_gz(dest/"cfs_receipts.json.gz",payload)
        write_csv(dest/"cfs_checks.csv",rows)
    print(len(rows),"rounds",sum(row["files"] for row in rows),"byte checks",
          sum(row["timestamps"] for row in rows),"changed timestamps, no content change")


if __name__=="__main__":
    main()
