"""Package the remaining start-level evidence for the offline family recount."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import ballots as reader
from paper.wave10.review import multiplicity as reference
from scripts.wave10_review_storage import write_arrays
from scripts import build_wave10_path_packet as path_builder
from scripts import check_wave10_cg_signs as cg,check_wave10_ks_signs as ks
from scripts import check_wave10_phase_signs as phase_audit

need=reader.need
N=reader.N


def add(store,name,ds,*columns):
    need(ds not in store[name],"Repeated assignment "+name)
    x=np.column_stack([np.asarray(z,float) for z in columns])
    need(len(x)==N,"Lost a start")
    store[name][ds]=x.astype("<f8")


def replication(results,store):
    def save(env,d,paths):
        if env in reader.FLOWS:
            extra=set(k for k in paths if type(k) is str)-set(reader.NAMES)
            need(extra==set(reader.EXTRA),"Missing registered replication arms")
            for k in extra:
                tr=paths[k]
                c=tr.cost[500]
                add(store,f"rep_{env}_{k}",d,c,(tr.first_alarm<=500)|~np.isfinite(c))
    path_builder.withdrawal(results,defaultdict(dict),observe=save)


def phase(results,store):
    archive=results/"wave10_archive"
    folder=archive/"phase"
    lock=phase_audit.parse((archive/"planning/phase_lock.json").read_bytes())
    jobs,banks=phase_audit.eligibility(folder,lock)
    uses=dict(reader.panels())
    for r in phase_audit.records(folder):
        c=jobs.pop(r["experiment_id"])
        phase_audit.check_attempts(r,c,lock)
        env,d,j=c["env"],c["ds"],c.get("jet")
        m=r["metrics"]
        panel=phase_audit.panel(m,c,banks[f"{env}_{d}"])
        for name,row in m["rows"].items():
            tag=uses.get((env,j,name))
            if tag:
                h=row["by_horizon"]["500"]
                add(store,tag,d,h["raw_cost"],panel.failures[name])
    need(not jobs,"Incomplete phase data")


def external(results,store):
    folder=results/"wave10_archive/cg_blocks"
    meta=json.loads((folder/"manifest.json").read_bytes())
    for env in reader.EXTERNAL:
        groups,_=cg.read_evaluations(folder,env,meta["shards"][env])
        for d,rows in groups.items():
            base=rows["linear"]
            zero=base["zero_cost"]
            for k in reader.CG:
                obs=base if k=="zero" else rows[k]
                need(obs["zero_cost"]==zero and obs["zero_failure"]==base["zero_failure"] and
                     obs["zero_truncated"]==base["zero_truncated"],"Changed untreated cost or flag")
                c=zero if k=="zero" else obs["raw_cost"]
                bad=[cg.observation(obs,j,k=="zero")[1] for j in range(N)]
                extra=np.zeros(N,bool) if k=="zero" else np.asarray(obs["first_latent"])!=-1
                add(store,f"control_{env}_{k}",d,c,bad,extra)


def squared_error(a,b):
    if not all(map(ks.valid,a+b)):
        return None
    # A libm pow call can round differently across operating systems.
    diff=(x-y for x,y in zip(a,b,strict=True))
    return math.fsum(delta*delta for delta in diff)


def histories(results,store):
    folder=results/"wave10_archive/ks_blocks"
    meta=json.loads((folder/"manifest.json").read_bytes())
    used=set(reader.variants())
    def capture(tag,m,record):
        h=m["by_horizon"]["500"]
        get=ks.decoder(record)
        c=np.asarray(get(h["raw_cost"]),float)
        flags=~np.isfinite(c)
        for name in ("first_physical","first_nonfinite","first_latent","first_filter","first_observer"):
            if m.get(name) is not None:
                flags|=np.asarray(m[name])!=-1
        cols=[c,flags]
        if type(tag) is tuple:
            if tag[2] in ("whole","carry","zero") and tag[3:]==(-4,-4):
                cols.extend([m["first_rel_l2"],m["path_rel_l2"]])
            if tag[0]=="linear" and tag[2]=="whole":
                cols.append([squared_error(a,b) for a,b in zip(record["gradient"],truth,strict=True)])
        add(store,reader.key(tag),d,*cols)
    for d in ks.PAIRS:
        with gzip.open(folder/f"d{d}.jsonl.gz","rb") as handle:
            content=handle.read()
        batch=[json.loads(line) for line in content.splitlines()]
        need(meta["shards"][f"d{d}"]==dict(jobs=len(batch),sha256=sha256(content).hexdigest()),"Changed KS batch")
        ks.verify_block(d,batch)
        truth,=[r["mixed"]["physical_gradient"] for r in batch if r["configuration"]["phase"]=="derivative"]
        for row in batch:
            c=row["configuration"]
            m=row["metrics"]
            if c["phase"]=="feedback":
                capture("zero",m["rows"]["zero"],row)
                capture("fir",m["rows"]["fir_extended_0.5_history"],row)
            if c["phase"]=="eval" and tuple(c["arm"]) in used:
                capture(tuple(c["arm"]),m,row)


STUDIES={"replication":replication,"phase":phase,"cg_blocks":external,"ks_blocks":histories}


def collect(results,study):
    data=defaultdict(dict)
    STUDIES[study](results,data)
    s,step=reader.SEEDS[study]
    keys=[s+i*step for i in range(reader.B)]
    need(all(sorted(rows)==keys for rows in data.values()),"Wrong independent labels")
    print(study,len(data),"distinct inputs",flush=True)
    return {name:np.stack([rows[i] for i in keys]) for name,rows in sorted(data.items())}


def labels(results,file):
    a=results/"wave10_archive"
    records=[]
    for name in reader.SIZES:
        source="batch_events" if name in ("replication","phase") else "events"
        for r in reference.read(a/name/(source+".csv")):
            k,i,v=reference.event(name,r)
            need(v==int(r["win"]),"Recorded decision differs from margins")
            failures=next(int(r[x]) for x in ("failed_starts","alarms","failed") if x in r)
            records.append((*k,int(r["dataset"]),int(r["win"]),failures,
                            r.get("expanded_win",""),r.get("expanded_alarms","")))
    need(len(records)==len(set(records))==5600,"Missing or repeated label")
    with file.open("x",encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow((*reader.KEY,"dataset","win","failed","expanded_win","expanded_alarms"))
        w.writerows(sorted(records))


def build(results,dest):
    arrays={}
    for k in STUDIES:
        arrays.update(collect(results,k))
    reader.validate(arrays)
    write_arrays(dest/"ballot-inputs.npz",arrays)
    labels(results,dest/"assigned.csv")
    reader.main(dest,None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--review",type=Path,default=ROOT/"output/review")
    a=p.parse_args()
    with TemporaryDirectory(dir=a.review) as d:
        root=Path(d)
        import shutil
        for k in ("primary","paths"):
            name=k+"-audit.zip"
            shutil.copyfile(a.review/name,root/name)
        build(a.results,root)
        for name in ("ballot-inputs.npz","assigned.csv"):
            (root/name).replace(a.review/name)
