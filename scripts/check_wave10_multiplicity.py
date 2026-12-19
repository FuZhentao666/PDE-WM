"""Derive the directional decisions from block margins and assess label sensitivity."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.wave10_review_storage import write_packet
from paper.wave10.review import multiplicity as audit

SOURCE=ROOT/"paper/wave10/review"
FEEDBACK=("env","stage","train_ds","training","ds","evaluation","refine","n","h","arm",
          "other","gain","any_event","excess","held_before_excess")


def inputs(archive,study):
    folder=archive/study
    if study=="return":
        for suffix in ("by_block","paired_by_block"):
            for r in audit.read(folder/(suffix+".csv")):
                if r["h"]!="500":
                    continue
                if suffix=="paired_by_block" and (r["stage"]!="utility" or r["arm"]!="W_g90"):
                    continue
                yield {k:r.get(k,"") for k in FEEDBACK}
    else:
        name="batch_events" if study in ("phase","replication") else "events"
        for r in audit.read(folder/(name+".csv")):
            yield {k:v for k,v in r.items() if k not in ("win","expanded_win","expanded_alarms")}


def check_votes(archive,votes):
    expected={}
    for study in audit.SIZES:
        folder=archive/study
        if study=="return":
            for r in audit.read(folder/"events.csv"):
                i=audit.dataset(study,r["train_ds"])
                for k in audit.EVENTS:
                    key=((study,r["env"],k,""),i)
                    audit.need(key not in expected,"Duplicate feedback entry")
                    expected[key]=int(r[k])
            continue
        name="batch_events" if study in ("phase","replication") else "events"
        for r in audit.read(folder/(name+".csv")):
            k,i,_=audit.event(study,r)
            audit.need((k,i) not in expected,"Duplicate source ballot")
            expected[k,i]=int(r["win"])
    observed={(key,i):v for key,group in votes.items() for i,v in enumerate(group)}
    audit.need(observed==expected and len(expected)==6112,"Different event by label")


def write(path,rows):
    with path.open("w",newline="",encoding="ascii") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build(archive,out,packet=None):
    data={s:list(inputs(archive,s)) for s in audit.SIZES}
    v=audit.parse(data)
    check_votes(archive,v)
    ref=list(audit.read(archive/"all_families/sensitivity.csv"))
    rows=list(audit.conclusions(v))
    audit.match(ref,rows)
    sens=[row for pooled in (False,True) for row in audit.fragility(v,pooled)]
    out.mkdir(exist_ok=True,parents=True)
    write(out/"vote_changes.csv",rows)
    write(out/"shared_failures.csv",sens)
    print("Recounted",len(rows)*32,"block outcomes across",len(rows),"tests")
    for r in sens:
        print(r["correction"],r["labels_changed"],r["common_min"],r["per_test_min"])
    if not packet:
        return
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for s,values in {**data,"reference":ref}.items():
            audit.write(folder/(s+".csv"),values)
        for k,name in (("multiplicity.py","multiplicity.py"),("MULTIPLICITY.md","README.md")):
            (folder/name).write_bytes((SOURCE/k).read_bytes().replace(b"\r\n",b"\n"))
        checks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
        (folder/"inventory.json").write_bytes((json.dumps(checks,indent=2,sort_keys=True)+"\n").encode())
        refreshed,limits=audit.run(folder)
        audit.need(rows==refreshed and limits==sens,"Packet changed recount")
        packet.parent.mkdir(exist_ok=True,parents=True)
        temp=packet.with_suffix(".zip.preparing")
        write_packet(folder,temp)
        with ZipFile(temp) as z:
            audit.need(z.testzip() is None and len(z.namelist())==10,"Incomplete archive")
        temp.replace(packet)
    print(packet.stat().st_size,hashlib.sha256(packet.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    p.add_argument("--packet",type=Path)
    a=p.parse_args()
    root=a.results/"wave10_archive"
    build(root,a.out or root/"all_families",a.packet)
