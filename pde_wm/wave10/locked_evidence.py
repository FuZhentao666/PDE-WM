"""Verify all production identities before releasing independent endpoints."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from . import internal_study as plan
from .records import read_records
from .study import digest

OBSERVER = ("observer","fir","load_filter","continuation")
OUTCOME = ("eval","panel","switch")


def require(test,message):
    if not test:
        raise ValueError(message)


def tag(c):
    return c["preregistration"]["phase"]


def condition(c):
    return (c["env"],c["ds"],c["schedule"],c["cohort"],c.get("refine",1),float(c.get("intensity",1.)))


def verify_source(record,pins):
    for k in ("git_commit","source_sha256"):
        require(record[k]==pins[k],"Independent source revision changed")
    require(record["status"]=="complete" and record["exit_code"]==0,
            "Missing or failed job "+record["experiment_id"])
    require(record["device"]==record["configuration"].get("device","cpu"),"Wrong execution device")
    require(record["runtime"]>0 and record["node"] and record["pid"],"Missing execution metadata")


def verified_protocols(results):
    manifest=json.loads((Path(results)/"wave10_manifest.json").read_text(encoding="utf-8"))
    name="wave10_archive/records/protocols.jsonl.gz"
    stamp=manifest["files"][name]
    blob=gzip.decompress((Path(results)/name).read_bytes())
    lines=blob.splitlines()
    require(len(lines)==stamp["records"] and hashlib.sha256(blob).hexdigest()==stamp["uncompressed_sha256"],
            "Mismatch in protocol archive")
    out={}
    for line in lines:
        row=json.loads(line)
        ds=row.get("dataset_seed")
        if ds not in plan.RESERVED:
            continue
        key=(row["env"],ds)
        require(key not in out,"Multiple protocols for one independent bank")
        out[key]=row
    return out


def validate_rows(raw,protocols,pins,expected):
    """Accept only a complete, prespecified job collection. Never choose a survivor subset."""
    require(set(raw)==set(expected),"Unexpected or missing confidential jobs")
    samples,anchors,streams,world,observers,banks={},{},{},{},{},{}
    rows=Counter()
    for eid,c in expected.items():
        r=raw[eid]
        require(c==r["configuration"] and eid==r["experiment_id"],"Registered arguments changed")
        verify_source(r,pins)
        key=c["env"],c["ds"]
        kind=c["kind"]
        m=r["metrics"]
        rows[tag(c)]+=1
        if kind=="generate":
            require(m["ds"]==key[1] and m["checked_development_starts"]>0,"Seed or separation mismatch")
            require(m["generator"][-4:]==["--seed",str(key[1]),"--device","cpu"],"Generator seed mismatch")
            require(m["sizes"]["test_id"]==m["sizes"]["test_ood"]==plan.N,"Holdout size changed")
            samples[key]=m
        elif kind=="prepare":
            anchors[key]=m
        elif kind=="teach" and not (c.get("collect_grid") or c.get("collect_harmonics")):
            require(m["split"]=="train_100" and m["training_seed"]==5_000_000+100*key[1]+c["shard"],
                    "Bad continuation split or seed")
            streams[key,c["shard"]]=m["stream_id"]
        elif kind in OBSERVER:
            ref=key,c["objective"],c["coverage"],c["sensors"],c["seed"]
            require(ref not in observers and all(c[k]==m[k] for k in
                    ("env","ds","seed","objective","coverage","sensors","device")),"Observer fit mismatch")
            require(m["state_id"] and (kind!="observer" or m["updates"]==m["final"]["step"]==800),
                    "Observer checkpoint selection changed")
            observers[ref]=m
        elif kind=="train":
            require(c["epochs"]==m["epochs"] and m["best_epoch"]%5==0 and 0<=m["best_epoch"]<=m["epochs"]
                    and m["seed"]==c["seed"] and m["dataset_seed"]==key[1],"Invalid world model selection")
            world[key,c["method"],c["seed"]]=m
        elif kind=="bank":
            require(condition(c) not in banks,"Repeated scenario cache")
            banks[condition(c)]=m
    require(set(samples)==set(anchors),"Missing calibration")
    for key,m in samples.items():
        protocol=protocols[key]
        a=anchors[key]
        require(protocol["dataset_sha256"]==m["actual_sha256"]==a["dataset_sha256"],"Changed dataset checksum")
        require(digest(protocol["train"])==m["hashes"]["train_100"]==a["split_id"],"Changed training entries")
        require(digest(protocol["validation"])==m["hashes"]["val_id"],"Changed validation entries")
        require(digest(protocol["anchor"])==a["anchor_id"] and protocol["pod_seed"]==20301 and
                protocol["classical_seed"]==20302,"POD or classical fit changed")
    for (key,objective,coverage,sensors,t),m in observers.items():
        train=samples[key]["hashes"]["train_100"]
        gid=train if coverage=="offline" else digest([streams[key,k] for k in range(8)])
        require(m["stream_id"]==gid and m["anchor_id"]==anchors[key]["anchor_id"],"Observer stream changed")
    for (key,method,t),m in world.items():
        require(m["anchor_id"]==anchors[key]["anchor_id"] and m["split_id"]==anchors[key]["split_id"],
                "Unmatched world-model dynamics")
    for (e,d,s,cohort,refine,f),m in banks.items():
        sample=samples[e,d]
        split="test_"+s if cohort=="short" else "test_id"
        require(m["n"]==plan.N and sample["initial_id"][split]==m["hashes"]["initial"],"Different start set")
        require(m["eval_seed"]==(d if cohort=="short" else 740000+d),"Incorrect evaluation seed")
        if cohort=="short":
            require(m["hashes"]["noise"]==sample["test_inputs"][split]["eval_noise"],"Short noise draws changed")
        if refine>1:
            other=banks[e,d,s,cohort,1,f]
            require(other["input_id"]==m["input_id"] and other["period"]==m["period"]
                    and other["dt"]==refine*m["dt"] and other["substeps"]*refine==m["substeps"],
                    "Time or input changed across solver resolutions")
    for eid,c in expected.items():
        m=raw[eid]["metrics"]
        kind,key=c["kind"],(c["env"],c["ds"])
        if kind=="teach":
            if "stream" in m:
                require(streams[key,c["shard"]]==m["stream"],"Rerecorded teacher changed")
            else:
                require(m["anchor_id"]==anchors[key]["anchor_id"],"Teacher anchor changed")
        if kind not in OUTCOME:
            continue
        b=banks[condition(c)]
        require(m["input_id"]==b["input_id"] and m["evaluation_seed"]==b["eval_seed"],"Input cache differs")
        if kind=="eval":
            if c["method"]=="dmdc":
                require(m["classical_id"]==digest(protocols[key]["dmdc"]),"Classical parameters changed")
            elif c["method"]!="zero":
                fit=world[key,c["method"],c["seed"]]
                require(m["checkpoint_state"]==fit["state_id"] and m["selected_epoch"]==fit["best_epoch"] and
                        m["anchor_id"]==fit["anchor_id"],"Different MPC checkpoint")
            if "observer_seed" in c:
                ref=(key,c["objective"],c["coverage"],c.get("sensors","default"),c["observer_seed"])
                require(m["observer"]==observers[ref],"Changed estimator used for a state intervention")
        elif kind=="panel":
            arms={"_".join(map(str,a)):a for a in c["arms"]}
            require(set(m["rows"])=={"zero",*arms} and set(m["observer"])==set(arms),"Missing controller arm")
            for label,a in arms.items():
                ref=(key,a[0],a[1],c.get("sensors","default"),c["seed"])
                require(m["observer"][label]==observers[ref],"Deployed observer differs from its frozen fit")
        elif kind=="switch":
            origin=raw[c["source"]]["metrics"]
            require(m["zero_id"]==origin["zero_id"] and m["source_id"]==origin["observer"][c["target"]]["state_id"]
                    and m["source_actions"]==origin["rows"][c["target"]]["action_sha256"],
                    "Changed withdrawal action source")
            for stop,label in (("500",c["target"]),("0","zero")):
                for h,stats in origin["rows"][label]["by_horizon"].items():
                    replay=m["rows"][stop]["by_horizon"][h]
                    require(all(replay[q]==stats[q] for q in
                            ("raw_cost","zero_cost","gain","state_cost","action_cost","physical_failures")),
                            "Replay no longer matches the endpoint controls")
        for item in ([m] if kind=="eval" else m["rows"].values()):
            require(item["period"]==b["period"] and item["pde_dt"]==b["dt"] and item["pde_substeps"]==b["substeps"]
                    and item["n"]==c["n"] and item["horizon"]==c["horizon"] and item["offset"]==c.get("offset",0)
                    and item["input_id"]==b["input_id"],"Trajectory slicing or physical time changed")
    return dict(counts=dict(rows),samples=samples,scenario_count=len(banks),observers=len(observers),
                world_models=len(world),anchors=len(anchors),trials=len(raw))


def get_rows(results,series,pins):
    require(plan.sealed() and pins["protocol_sha256"]==plan.LOCK and
            pins["config_sha256"]==plan.config_digest(),"Study or recipes changed")
    phases={"internal":plan.PHASES,"replica":plan.replication.PHASES}[series]
    expected={}
    for p in phases:
        for c in plan.recipes(p):
            require(c["experiment_id"] not in expected,"Overlapping registrations")
            expected[c["experiment_id"]]=c
    manifest=json.loads((Path(results)/"wave10_manifest.json").read_text(encoding="utf-8"))
    prefix="confirm_" if series=="internal" else "replica_"
    stems=[Path(k).name.split(".")[0] for k in manifest["files"] if Path(k).name.startswith(prefix)]
    raw={r["experiment_id"]:r for r in read_records(results,stems)}
    info=validate_rows(raw,verified_protocols(results),pins,expected)
    from .holdout import verify_independence
    samples=list(info.pop("samples").values())
    info["distinct_starts"]=verify_independence(samples)
    info["source"]=pins
    return raw,info,samples
