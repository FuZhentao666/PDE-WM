"""Check the offline archive, then run selected readers as isolated processes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

PACKETS={
    "primary":("recompute.py","inventory.json","outcomes.npz","reference.csv"),
    "paths":("paths.py","checks.json","paths.npz","published.csv"),
    "replay":("replay.py","charges.npz","endpoints.csv","discordance.csv","differences.csv","transitions.csv","inventory.json"),
    "seeds":("seeds.py","trials.npz","endpoints.csv","changes.csv","first_events.csv","discordance.csv",
             "decisions.csv","events.csv","paired.csv"),
    "devices":("devices.py","cpu.npz","blocks.csv","arm_blocks.csv","paired.csv","alarms.csv","inventory.json"),
    "rotation":("rotation.py","rotation.npy"),
    "distances":("distances.py","distances.npz","paired.csv"),
    "refits":("refits.py","panels.npz","reference.csv","risk.json","inventory.json","width.npz","width.json"),
    "charges":("charges.py","panel.npz","reference.csv","inventory.json"),
    "field":("field_check.py","field_trial.py","fields.npz","trials.npz","reference.csv","inventory.json"),
    "native":("native.py","endpoints.npz","links.csv","blocks.csv","policies.csv","checks.csv",
              "failures.csv","matching.csv","inventory.json"),
    "interventions":("interventions.py","starts.npz","estimates.csv","inventory.json"),
    "feedback":("feedback.py","feedback.npz","costs.csv","poles.csv","signs.csv","tests.csv","inventory.json"),
    "multiplicity":("multiplicity.py","inventory.json","reference.csv","replication.csv",
                    "phase.csv","return.csv","cg_blocks.csv","ks_blocks.csv","signed_replay.csv"),
}
BASE=("primary","paths","rotation")
NUMERIC=("check_shear","horizons","ratio","transport","earlier","margins","driven","rollout","windows","preview","flips","joint","critical","ordering","contraction","expansion","two_step")
MATCH=("completion","completion_pairs","majority_size","majority_blocks","majority_margins","orientation","weights","weight_blocks","block_risk")
EXTRA=("completion","majority","ballots","weights")
DERIVED=("ballot-inputs.npz","assigned.csv")
ALL=(*PACKETS,*EXTRA,*NUMERIC)
STATIC=("audit.py","brief.py","README.md","bounds.py","majority.py","prefixes.csv","ballots.py","BALLOTS.md","weights.py","two_step.csv","two_optima.csv","two_turns.csv",*DERIVED,
        *(s+".py" for s in NUMERIC),*(s+".csv" for s in MATCH))


def need(condition,reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root):
    info=json.loads((root/"manifest.json").read_bytes())
    need(set(info)=={"format","partial","sha256"} and type(info["partial"]) is bool and
         info["format"]==1,"Unexpected supplement manifest")
    packets=BASE if info["partial"] else tuple(PACKETS)
    files=set(STATIC)|{k+"-audit.zip" for k in packets}
    need(files==set(info["sha256"]),"Incomplete supplement")
    for name in sorted(files):
        p=root/name
        need(p.is_file() and not p.is_symlink() and digest(p)==info["sha256"][name],"Modified "+name)
    return packets


def extract(packet,key,folder):
    """Use only the known flat members, with no archive member used as a path."""
    expected=(*PACKETS[key],"README.md")
    with ZipFile(packet) as z:
        need(sorted(z.namelist())==sorted(expected),"Unexpected contents in "+key)
        folder.mkdir()
        for name in expected:
            (folder/name).write_bytes(z.read(name))
    return folder/expected[0]


def match(expected,actual):
    """Compare integers and labels exactly. Accept last-bit variation for real data."""
    with expected.open(encoding="utf-8-sig",newline="") as f,actual.open(encoding="utf-8-sig",newline="") as g:
        count=0
        for i,(x,y) in enumerate(zip(csv.reader(f),csv.reader(g),strict=True)):
            for a,b in zip(x,y,strict=True):
                if a==b:
                    continue
                message=f"Different {expected.name}, row {i+1}: {a!r} and {b!r}"
                need(i and a and b and not (re.fullmatch("-?[0-9]+",a) or re.fullmatch("-?[0-9]+",b)),message)
                u,v=map(float,(a,b))
                need(math.isfinite(u) and math.isfinite(v) and math.isclose(u,v,rel_tol=2.e-8,abs_tol=1.e-10),
                     message)
            count+=1
        need(count>1,"Empty "+expected.name)
    return count-1


def shared(primary,paths):
    """The withdrawal endpoints reuse the untreated and uninterrupted paths."""
    import numpy as np
    n=0
    absent=0
    for env in ("ks","jets","turb"):
        for k,t in (("zero",0),("contrast",500)):
            p=primary[f"block_{env}_{k}"]
            u=paths[f"cut_{env}_{t}"]
            need(p.shape==(32,1,256,4) and u.shape==(32,256,4),"Mismatched common panel")
            p=p[:,0]
            valid=np.isfinite(p[...,0])
            need(np.array_equal(p[...,0],u[...,1],equal_nan=True),"Changed endpoint or ordering")
            first=np.where(p[...,1:]<0,501,p[...,1:]).min(-1)
            need(np.array_equal(first,u[...,2]),"Different alarm times")
            n+=valid.size
            absent+=int((~valid).sum())
    return dict(matched=n,missing=absent)


def crosscheck(root):
    import numpy as np
    from io import BytesIO
    def load(stem,array):
        with ZipFile(root/(stem+"-audit.zip")) as z:
            return np.load(BytesIO(z.read(array+".npz")),allow_pickle=False)
    with load("primary","outcomes") as p, load("paths","paths") as b:
        return shared(p,b)


def link(out):
    """Compare start-derived decisions with decisions from signed block summaries."""
    header=("family","environment","event_or_left","right")
    def collect(path,feedback=False):
        data={}
        names=("env","event") if feedback else header
        columns=tuple(str(j) if feedback else f"block_{j}" for j in range(32))
        with path.open(encoding="ascii",newline="") as f:
            reader=csv.reader(f)
            need(tuple(next(reader))==(*names,*columns),"Misaligned vote columns")
            for r in reader:
                k=tuple(r[:len(names)])
                if feedback:
                    k=("return",*k,"")
                values=tuple(r[len(names):])
                need(k not in data and len(values)==32 and set(values)<={"0","1"},"Invalid block votes")
                data[k]=values
        return data
    earlier=collect(out/"ballots.csv")
    action=collect(out/"feedback/signs.csv",True)
    joint=collect(out/"multiplicity/votes.csv")
    need(len(earlier)==175 and len(action)==16 and len(joint)==191 and
         set(earlier)|set(action)==set(joint),"Incomplete cross-family vote linkage")
    for k,v in (earlier|action).items():
        need(joint[k]==v,"Inconsistent derived votes for "+repr(k))
    return 32*len(joint)


def device_link(out):
    def index(path):
        with path.open(encoding="ascii",newline="") as f:
            rd=csv.reader(f)
            need(next(rd)==["family","environment","event_or_left","right",*(f"block_{i}" for i in range(32))],
                 "Wrong platform vote header")
            entries={}
            for fields in rd:
                tag=tuple(fields[:4])
                if (tag[0]=="replication" and tag[2] in {"contrast","reversal"}):
                    need(tag not in entries and len(fields)==36 and set(fields[4:])<={"0","1"},
                         "Unexpected platform votes")
                    entries[tag]=fields[4:]
            return entries
    pair=index(out/"devices/original.csv")
    need(len(pair)==15 and pair==index(out/"ballots.csv"),"Platform vote disagreement")
    return 32*len(pair)


def seed_link(out):
    """Check the original voting stream before comparing the alternate schedule."""
    with (out/"ballots.csv").open(encoding="ascii",newline="") as f:
        original={}
        for r in csv.DictReader(f):
            if r["family"]=="cg_blocks":
                key=r["environment"],r["event_or_left"],r["right"]
                need(key not in original,"Duplicate original block")
                original[key]=[r["block_"+str(i)] for i in range(32)]
    need(len(original)==54,"Missing external block")
    with (out/"seeds/votes.csv").open(encoding="ascii",newline="") as f:
        for r in csv.DictReader(f):
            key=r["env"],r["first"],r["second"]
            row=[r["original_"+str(i)] for i in range(32)]
            need(set(row)<={"0","1"} and original.pop(key,None)==row,"Original block votes diverge")
    need(not original,"Absent external direction")
    return 1728


def audit(root,out,only=()):
    packets=inventory(root)
    have=(*packets,*EXTRA,*NUMERIC)
    selected=only or have
    need(len(selected)==len(set(selected)) and set(selected)<=set(have),"Unavailable or repeated check")
    partial=len(packets)!=len(PACKETS)
    if partial:
        print("INTERIM ARCHIVE with three empirical packets",flush=True)
    out.mkdir(parents=True,exist_ok=False)
    logs=out/"logs"
    logs.mkdir()
    env={**os.environ,**{k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}}
    checked={}
    with TemporaryDirectory() as work:
        for k in selected:
            args=[]
            tests={}
            if k in packets:
                script=extract(root/(k+"-audit.zip"),k,Path(work)/k)
                if k=="rotation":
                    tests["orientation"]=out/"orientation.csv"
                    args=["--out",tests["orientation"]]
                else:
                    args=["--out",out/k]
                    if k=="primary":
                        tests["block_risk"]=out/"primary/block_risk.csv"
                    if k=="field":
                        args.extend(["--charges",root/"charges-audit.zip"])
                    if k=="distances":
                        args.extend(["--interventions",root/"interventions-audit.zip"])
                    if k=="seeds":
                        args.extend(["--ballots",root/"ballot-inputs.npz"])
                    if k in ("devices","replay"):
                        args.extend(["--primary",root/"primary-audit.zip"])
                    if k=="devices":
                        args.extend(["--paths",root/"paths-audit.zip"])
            elif k=="weights":
                script=root/"weights.py"
                args=[root/"primary-audit.zip","--out",out/"weights"]
                tests={name:out/"weights"/(name+".csv") for name in MATCH[6:8]}
            elif k=="ballots":
                script=root/"ballots.py"
                args=["--out",out/"ballots.csv"]
            elif k=="completion":
                script=root/"bounds.py"
                tests={name:out/(name+".csv") for name in MATCH[:2]}
                args=[root/"primary-audit.zip","--prefixes",root/"prefixes.csv",
                      "--out",tests["completion"],"--paired-out",tests["completion_pairs"]]
            elif k=="majority":
                script=root/"majority.py"
                args=[root/"paths-audit.zip","--out",out/"majority"]
                tests={name:out/"majority"/(name+".csv") for name in MATCH[2:5]}
            else:
                script=root/(k+".py")
            cmd=[sys.executable,"-I","-B","-X","utf8"]
            if k in NUMERIC or k=="multiplicity":
                cmd.append("-S")
            print("Checking",k,flush=True)
            with (logs/(k+".txt")).open("xb") as f:
                subprocess.run([*cmd,script,*args],cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
            checked[k]={name:match(root/(name+".csv"),target) for name,target in tests.items()}
    reuse=crosscheck(root) if {"primary","paths"}<=set(selected) else None
    linked=link(out) if {"ballots","feedback","multiplicity"}<=set(selected) else None
    device_votes=device_link(out) if {"ballots","devices"}<=set(selected) else None
    seed_votes=seed_link(out) if {"ballots","seeds"}<=set(selected) else None
    info={"paired_stream_votes":seed_votes,"paired_device_votes":device_votes,"linked_votes":linked,"partial":partial,"complete_run":len(checked)==len(ALL),"checks":checked,"overlap":reuse,
          "input_manifest":digest(root/"manifest.json")}
    if "primary" in checked:
        flags = ["--complete"] if info["complete_run"] else []
        subprocess.run([sys.executable,"-I","-S","-B","-X","utf8",root/"brief.py",out,
                        *flags,"--checked",*checked], env=env, check=True)
    (out/"verified.json").write_bytes((json.dumps(info,indent=2,sort_keys=True)+"\n").encode())
    print("Verified",len(checked),"readers. Results in",out)
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("recomputed"),help="New output directory")
    p.add_argument("--only",nargs="+",choices=ALL)
    a=p.parse_args()
    audit(Path(__file__).resolve().parent,a.out.resolve(),a.only)
