"""Link generated split, teacher, exogenous and actual primary panel input digests."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10.records import read_records
from scripts.build_wave10_example import render
from scripts.build_wave10_supplement import clean_text,SOURCE
from scripts.wave10_review_storage import write_packet
from scripts.wave10_report_tables import TRAIN,BLOCKS,DATASETS

ENVS=("ks","jets","turb")


def require(c,reason):
    if not c:
        raise ValueError(reason)


def digest(v):
    return sha256(json.dumps(v,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def validate(env,ds,group,seen):
    gen,=group["generate"]
    bank,=group["bank"]
    prepare,=group["prepare"]
    labels=(*TRAIN,42) if ds in DATASETS else (dict(BLOCKS)[ds],42)
    require(len(group["teach"])==8 and len(group["panel"])==len(labels),"Missing downstream links")
    gen=gen["metrics"]
    s=gen["sizes"]
    require(s==dict(train_100=256 if env=="jets" else 400,val_id=64 if env=="turb" else 32,
                    test_id=256,test_ood=256,**({} if env=="ks" else {"test_drift":256})),
            "Wrong split sizes")
    require(gen["ds"]==ds and set(s)==set(gen["hashes"])==set(gen["initial_id"])==set(gen["starts"]),
            "Broken generation record")
    inputs={}
    for k,n in s.items():
        ids=gen["starts"][k]
        require(n==len(ids)==len(set(ids)) and not seen.intersection(ids),"Repeated start within a plant")
        seen.update(ids)
        inputs[k]=dict(tensor=gen["initial_id"][k],ordered=digest(ids))
    b=bank["metrics"]
    require(b["eval_seed"]==740000+ds and b["horizon"]==500 and b["n"]==256 and
            b["hashes"]["initial"]==inputs["test_id"]["tensor"] and digest(b["hashes"])==b["input_id"],
            "Wrong paired bank")
    teacher={}
    streams={}
    anchor=prepare["metrics"]["anchor_id"]
    require(prepare["metrics"]["split_id"]==gen["hashes"]["train_100"],"Training split mismatch")
    for job in group["teach"]:
        c,m=job["configuration"],job["metrics"]
        j=c["shard"]
        require(j not in teacher and c["n"]==256 and c["horizon"]==192 and m["training_seed"]==5000000+100*ds+j
                and m["split"]=="train_100" and m["anchor_id"]==anchor,"Teacher mismatch")
        teacher[j]=m["input_id"]
        streams[j]=m["stream_id"]
    require(set(teacher)==set(range(8)) and len(set(teacher.values()))==8,"Repeated teacher")
    stream=digest([streams[j] for j in range(8)])
    require(sorted(r["configuration"]["seed"] for r in group["panel"])==sorted(labels),
            "Repeated or unassigned training label")
    assigned=set()
    untreated=group["panel"][0]["metrics"]["zero_id"]
    for job in group["panel"]:
        m,c=job["metrics"],job["configuration"]
        t=c["seed"]
        require(c["n"]==256 and c["horizon"]==500 and c["refine"]==1 and c["intensity"]==1.
                and c.get("sensors","default")=="default" and c["schedule"]==bank["configuration"]["schedule"]
                and t in labels and t not in assigned and m["input_id"]==b["input_id"] and
                m["evaluation_seed"]==b["eval_seed"] and m["zero_id"]==untreated,
                "Wrong input or unmatched untreated trajectory")
        assigned.add(t)
        scale=.5 if env=="ks" else .25
        for name in (("fir",) if t==42 else ("contrast","state","direct")):
            key=f"{name}_extended_{scale}_history"
            require(key in m["observer"] and key in m["rows"],"Missing matched observer")
            info=m["observer"][key]
            require(info["seed"]==t and info["anchor_id"]==anchor and info["stream_id"]==stream and
                    m["rows"][key]["input_id"]==b["input_id"],"Observer input mismatch")
    require(assigned==set(labels),"Incomplete fit labels")
    return dict(env=env,dataset=ds,sizes=s,starts=inputs,fields=gen["hashes"],bank=b["hashes"],
                input_id=b["input_id"],teachers=[teacher[j] for j in range(8)])


def references(results):
    base=[f"confirm_{e}_{d}_{stage}" for e in ENVS for d in DATASETS for stage in ("inputs","gpu_main")]
    base.extend(f"replica_{e}_{j}" for e in ENVS for j in range(8))
    groups=defaultdict(lambda:defaultdict(list))
    for row in read_records(results,base):
        c=row["configuration"]
        kind=c["kind"]
        if kind not in ("generate","prepare","teach","bank","panel"):
            continue
        stage=c["preregistration"]["phase"]
        if kind=="panel" and stage not in ("internal_gpu_main","replica_main"):
            continue
        if kind=="teach" and stage not in ("internal_teach","replica_teach"):
            continue
        if kind=="bank" and (c["schedule"]!=("stationary" if c["env"]=="ks" else "multi_jump") or
                             c["cohort"]!="confirm" or c["refine"]!=1 or c["intensity"]!=1):
            continue
        groups[c["env"],c["ds"]][kind].append(row)
    ds=(*DATASETS,*dict(BLOCKS))
    require(set(groups)=={(e,d) for e in ENVS for d in ds},"Incomplete input assignment")
    seen={e:set() for e in ENVS}
    out=[validate(e,d,groups[e,d],seen[e]) for e in ENVS for d in ds]
    require(len({r["input_id"] for r in out})==111,"Shared primary bank")
    print("Distinct starts by task",{k:len(v) for k,v in seen.items()})
    return out


def code():
    text=render().decode()
    body=text[:text.index("def episodes(env,full)")]+(SOURCE/"inputs.py.in").read_text(encoding="utf8")
    src=clean_text("regenerate.py",body.encode())
    compile(src,"regenerate.py","exec")
    return src


def csv_summary(folder,rows):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"input_digests.csv").open("w",encoding="ascii",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(("env","dataset","splits","starts","panels","eval_seed","initial","forcing","noise","mask",
                      "teachers","input_id","reference"))
        for r in rows:
            env,ds=r["env"],r["dataset"]
            out.writerow((env,ds,len(r["sizes"]),sum(r["sizes"].values()),9 if ds in DATASETS else 2,740000+ds,
                          *(r["bank"][key] for key in ("initial","forcing","noise","mask")),
                          digest(r["teachers"]),r["input_id"],digest(r)))


def verify(rows,replay):
    expected={f"{r['env']}_{r['dataset']}":dict(changed=[],receipt=digest(r)) for r in rows}
    starts={env:sum(sum(r["sizes"].values()) for r in rows if r["env"]==env) for env in ENVS}
    require(len(expected)==len(rows)==111 and replay["regenerated"]==111 and replay["complete"] is True,
            "Need all 111 regenerated assignments")
    require(replay["matched"] is True and replay["starts"]==starts and replay["checks"]==expected,
            "Input replay digest mismatch")


def sources(rows,refits=None):
    raw = (json.dumps(rows,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    files = {"regenerate.py":code(), "inputs.json":clean_text("inputs.json",raw),
            "precision.py":clean_text("precision.py",(SOURCE/"precision.py").read_bytes()),
            "README.md":clean_text("README.md",(SOURCE/"INPUTS.md").read_bytes())}
    if refits is not None:
        extra = (json.dumps(refits,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        files["refits.json"]=clean_text("refits.json",extra)
    return files


def packet(rows,out,refits=None):
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as t:
        root=Path(t)
        d=root/"inputs"
        d.mkdir()
        for name, data in sources(rows,refits).items():
            (d/name).write_bytes(data)
        file=root/"output.zip"
        write_packet(d,file)
        file.replace(out)
    print(out.name,out.stat().st_size,sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    p.add_argument("--packet",type=Path)
    p.add_argument("--with-refits",action="store_true",help="Include the 320 verified fresh Jets assignments")
    p.add_argument("--verify",type=Path,help="Compare a full regeneration summary to all reference entries")
    a=p.parse_args()
    ref=references(a.results)
    if a.verify:
        verify(ref,json.loads(a.verify.read_bytes()))
        print("All input references matched the regenerated receipts")
    if a.out or not (a.packet or a.verify):
        csv_summary(a.out or a.results/"wave10_archive/evidence",ref)
    if a.packet:
        extra=None
        if a.with_refits:
            from scripts.check_wave10_refit_inputs import checked
            extra=checked(a.results/"wave10_archive")
        packet(ref,a.packet,extra)
