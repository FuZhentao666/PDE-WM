"""Offline verification of the new family, without project imports or simulator access."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path

REV="bcb37baffedb8db71c4e7aefaf38d1229231ac53"
LOCK="3eed30d18b97c50b3888d5f6108f7bcebf570e16bab5155801c14b8860be9c5c"
INPUTS="ea4dab1bc6a1b64ef91d156cf9f075962b91eb4115d3f0b20fb5c04fccfdde18"
HEADS=("contrast","state","direct","fir")
CONDITIONS=("base","weaker","amp_hold","phase_hold","phase_slow","mix_shift","mix_hidden")


def need(ok,why):
    if not ok:
        raise ValueError(why)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def digest(x):
    return sha(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())


def checked(p,want):
    data=p.read_bytes()
    need(sha(data)==want,"changed "+p.name)
    return json.loads(data)


def check_claims(jobs,audit):
    found=defaultdict(list)
    streams=defaultdict(list)
    blocks={}
    for c,d in zip(jobs["retrain"],jobs["deposit"],strict=True):
        name=(c["env"],c["block"])
        need(name not in blocks and name[0] in ("turb","jets") and name[1] in range(32),"repeated block")
        need(d==dict(c,phase="prepare",backend="cpu") and c["phase"]=="fit" and
             (c["teacher_n"],c["shards"],c["teacher_horizon"],c["updates"])==(256,8,192,800),
             "different refit protocol")
        blocks[name]=c
        streams["dataset"].append(c["ds"])
        streams["seed"].append(c["seed"])
    need(len(blocks)==len(audit["claims"])==64,"missing refits")
    for c in jobs["examine"]:
        key=(c["env"],c["fit"])
        need(c["role"]=="confirmation" and c["refit"]==[blocks[key]["ds"],blocks[key]["seed"]],"wrong fit")
        found[key].append(c)
    for (e,b),cfg in blocks.items():
        group=found[e,b]
        q=audit["claims"][f"refit_{e}_{b:02d}"]
        need(len(group)==24 and {digest(c) for c in group}==set(q["expected"]),"incomplete interventions")
        need({c["variant"] for c in group if c["stage"]=="labels" and c["scheme"]=="low"
              and c["periods"]==[20,50,250] and c["n"]==256 and c["horizon"]==500}==set(CONDITIONS),
             "wrong prediction dates or starts")
        for k in ("initial","noise"):
            need(len({c[k] for c in group})==1,"unpaired disturbance")
            streams[k].append(group[0][k])
        p=q["proof"]
        need(p["input_id"]==digest(p["inputs"]) and p["seed"]==group[0]["noise"],"input identity")
        streams["input"].append(p["input_id"])
        for k in ("starts","projected"):
            need(len(p[k])==256,"incomplete parent bank")
            streams[k].extend(p[k])
        for k in ("anchor","stream","replay"):
            streams[k].append(q[k])
        need(set(HEADS)==set(q["weights"])==set(q["model_files"]),"missing observer")
        for name in HEADS:
            m=q["model_files"][name]
            need(m["anchor_id"]==q["anchor"] and m["stream_id"]==q["stream"] and
                 m["state_id"]==q["weights"][name] and m["objective"]==name and
                 m["seed"]==(42 if name=="fir" else cfg["seed"]),"observer evidence")
            streams["observer"].append(m["state_id"])
    for k,v in streams.items():
        need(len(v)==len(set(v)),"repeated "+k)
    report=audit["report"]
    need(report["assignments"]==128 and report["replay_mismatches"]==0 and
         not any(report[k] for k in ("matches","seed_matches","assignment_gaps")),"input collision")
    for key,q in report["counts"].items():
        need(not q["shared_with_history"] and not q["repeated_in_new"] and
             q["occurrences"]==q["distinct"],"input collision "+key)
    return {k:len(v) for k,v in streams.items()}


def verify(folder,release=False):
    p=Path(folder)
    lock=checked(p/"lock.json",LOCK)
    sources=checked(p/"sources.json",lock["sources"])
    need(lock["revision"]==REV and lock["protocol"]==sources["files"]["docs/WAVE10_RISK_PREREGISTRATION.md"],
         "protocol or revision change")
    jobs={}
    for g,n in (("deposit",64),("retrain",64),("examine",1536)):
        a=lock["assignments"][g]
        roster=checked(p/(g+".json"),a["sha"])
        need(roster["group"]==g and roster["git"]==REV and
             n==a["size"]==len(roster["jobs"])==len({digest(c) for c in roster["jobs"]}) and
             digest(roster["jobs"])==a["digest"],"assignment "+g)
        jobs[g]=roster["jobs"]
    audit=checked(p/"inputs.json",INPUTS)
    need(audit["pass"] and audit["lock"]==LOCK and audit["history"]==lock["history"] and
         audit["locked"]==lock["registered"],"actual input evidence")
    counts=check_claims(jobs,audit)
    if release:
        r=json.loads((p/"release.json").read_bytes())
        need(r["proof"]["lock"]==LOCK and r["proof"]["inputs"]==INPUTS and
             set(jobs)==set(r["proof"]["groups"]) and r["opened"]>lock["registered"],"release")
    return counts


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--release",action="store_true")
    opts=cli.parse_args()
    print(verify(opts.folder,opts.release))
