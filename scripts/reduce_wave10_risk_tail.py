"""Export the complete compact terminal cost study after checking parent records."""
import argparse
import gzip
import json
from pathlib import Path

from pde_wm.wave10 import common
from pde_wm import wave10_risk_tail as p, wave10_risk_tail_feedback as t
from pde_wm.wave10_risk_io import ROOT, entries, read, records, digest
from pde_wm.wave10_risk_summary import combine, seal
from scripts.audit_wave10_risk_work import export_attempt

EXPERIMENT = "a1d903370a23e09d5a095e97cea76171ea485510"
ALL = ("warm","reach","drytail","taudit","guard")


def release(out, dry=False):
    groups = ("warm","drytail") if dry else ALL
    ledger = {}
    arrays = {}
    for name in groups:
        folder = ROOT/"tail18"/name
        prefix = name in ("warm","reach")
        revision = t.PREFIX if prefix else EXPERIMENT
        exits = {v.name:v.read_text().strip() for v in (ROOT/"logs").glob("tail18_"+name+"*.exit")}
        assert exits and any(v.split()[0]=="0" for v in exits.values())
        rows = entries(folder,revision)
        assert [c for c,f,s in rows]==p.roster(name,None if prefix else t.PREFIX)
        jobs = []
        for c,f,chain in rows:
            a = chain[-1]
            assert a["pid"]==a["parent_exit"]["pid"] and a["parent_exit"]["code"]==0
            meta = read(f/"summary.json")
            x = records(f)
            assert meta["config"]==c and common.hashes(x)==meta["results" if prefix else "hashes"]
            q = {k:v.numpy() for k,v in x.items()}
            check = p.audit(c,x) if prefix else t.review(q)
            assert check==meta["check"]
            block = name+"_"+c["env"]
            items = arrays.setdefault(block,[])
            jobs.append(dict(job=f.parent.name, index=len(items), info=meta, attempts=[export_attempt(s) for s in chain]))
            items.append(q)
        ledger[name] = dict(revision=revision, jobs=jobs, plan=common.sha(folder/"plan.json"), exits=exits)
        print("checked",name,len(jobs),flush=True)
    packed = {block+"_"+k: a for block,rows in arrays.items() for k,a in combine(rows).items()}
    seal(out, packed, dict(label="tail_pilot" if dry else "tail", ledger=digest(ledger), groups=groups,
                           arms=t.RULES, source=t.PREFIX, policy=EXPERIMENT))
    with (out/"ledger.json.gz").open("xb") as f:
        raw = json.dumps(ledger, sort_keys=True, separators=(",",":"), allow_nan=False).encode()
        f.write(gzip.compress(raw,mtime=0))
    print("arrays",len(packed),sum(a.nbytes for a in packed.values()),flush=True)


if __name__=="__main__":
    p0 = argparse.ArgumentParser(description=__doc__)
    p0.add_argument("out",type=Path)
    p0.add_argument("--dry",action="store_true")
    a = p0.parse_args()
    release(a.out, a.dry)
