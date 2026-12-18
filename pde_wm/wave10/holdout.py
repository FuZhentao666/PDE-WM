"""Independent data generation and integrity checks for the internal study.

Execution is gated by a published, hashed recipe. Import and synthetic tests
cannot generate a bank. A retry never replaces a corrupted or changed bank.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .common import ENVS, SPECS, atomic, base, dataset, hashes, ident, load, sha, tensor_id

SOURCE = Path(__file__).resolve().parents[2]


def generator_args(env,ds,n,target):
    count,h,s,sigma,val = SPECS[env]
    return ["--env",ENVS[env],"--out-dir",str(target),"--total-trajs",str(count),
            "--horizon",str(h),"--num-sensors",str(s),"--noise-std",str(sigma),
            "--val-trajs",str(val),"--test-trajs",str(n),"--seed",str(ds),"--device","cpu"]


def fingerprint(env,data,n):
    meta = data["meta"]
    count,h,s,sigma,val = SPECS[env]
    desired = dict(env=ENVS[env],num_sensors=s,noise_std=sigma,horizon=h,
                   burnin_steps=40 if env=="ks" else 0,num_val_trajs=val,
                   num_100_trajs=count,num_test_trajs=n,action_dim=8)
    if any(meta.get(k)!=v for k,v in desired.items()):
        raise ValueError("Incorrect independent bank metadata")
    sizes = dict(train_100=count,val_id=val,test_id=n,test_ood=n)
    if env in ("jets","turb"):
        sizes["test_drift"]=n
    starts, protocols = {},{}
    for k, size in sizes.items():
        part = data[k]
        if tuple(part["u"].shape[:2]) != (size,h+1) or tuple(part["a"].shape[:2]) != (size,h):
            raise ValueError("Unexpected split size")
        starts[k]=[tensor_id(t) for t in part["u"][:,0]]
        protocols[k]=ident(hashes(part))
    all_ids = [item for values in starts.values() for item in values]
    if len(set(all_ids))!=len(all_ids):
        raise ValueError("Repeated initial state across independent splits")
    return dict(sizes=sizes,dataset_env=desired["env"],starts=starts,hashes=protocols,
                initial_id={k:tensor_id(data[k]["u"][:,0]) for k in sizes},
                test_inputs={k:hashes(data[k]) for k in sizes if k.startswith("test_")},
                n_distinct=len(all_ids),protocol=desired)


def verify_independence(summaries):
    """Checks are within PDE. Different PDEs may intentionally share their random streams."""
    from collections import defaultdict
    seen, ids = defaultdict(set),set()
    for info in summaries:
        e,d=info["dataset_env"],info["ds"]
        if (e,d) in ids:
            raise ValueError("Duplicate dataset")
        ids.add((e,d))
        if set(info["sizes"])!=set(info["starts"]):
            raise ValueError("Missing split identity")
        for k,count in info["sizes"].items():
            seq=info["starts"][k]
            if count!=len(seq) or len(set(seq))!=count or seen[e].intersection(seq):
                raise ValueError("Cross-dataset or cross-split collision")
            seen[e].update(seq)
    return {k:len(a) for k,a in seen.items()}


def move_new(source, target):
    """Atomic publication on one filesystem without an overwrite."""
    if target.exists():
        raise FileExistsError(str(target))
    # An exclusive hard link prevents a replacement in a concurrent retry.
    os.link(source,target)


def inspect_bank(env,ds,n,raw):
    """A payload checksum always refers to the final serialized file."""
    dest=dataset(env,ds)
    info=fingerprint(env,load(raw),n)
    seen=set()
    for development in (42,202709):
        previous = load(dataset(env,development))
        for k in info["sizes"]:
            seen.update(tensor_id(t) for t in previous[k]["u"][:,0])
    if seen.intersection(t for values in info["starts"].values() for t in values):
        raise ValueError("An independent start was seen during development")
    info.update(checked_development_starts=len(seen),ds=ds,path=str(dest),
                generator=generator_args(env,ds,n,dest.parent),actual_sha256=sha(raw),
                generator_lf_sha256=hashlib.sha256((SOURCE/"scripts"/"generate_datasets.py")
                                                 .read_bytes().replace(b"\r\n",b"\n")).hexdigest())
    return info


def publish(source,target):
    if target.exists():
        if not source.samefile(target):
            raise ValueError("A different file already occupies the reserved path")
    else:
        move_new(source,target)


def generate(out, *, env, ds, n, protocol, device="cpu"):
    from .internal_study import RESERVED,N,PROTOCOL,sealed
    if not sealed() or protocol!=PROTOCOL or ds not in RESERVED or n!=N or device!="cpu":
        raise ValueError("Internal holdout not sealed")
    dest = dataset(env,ds)
    dest.parent.mkdir(exist_ok=True,parents=True)
    evidence = base(env,ds)/"generated.json"
    pending = base(env,ds)/"publish.json"
    if not pending.exists():
        if dest.exists() or evidence.exists():
            raise ValueError("Refusing to adopt an unregistered bank")
        # Write the checksum and original staging location BEFORE publishing.
        # A retry may complete the two exclusive hard links, never replace them.
        work = dest.parent/(".generation_"+env+"_"+Path(out).name)
        work.mkdir(exist_ok=False)
        script = SOURCE/"scripts"/"generate_datasets.py"
        subprocess.run([sys.executable,"-u",str(script),*generator_args(env,ds,n,work)],
                       cwd=Path.cwd(),check=True)
        raw = work/dest.name
        info=inspect_bank(env,ds,n,raw)
        atomic(pending,dict(staging=work.name,info=info))
    record=json.loads(pending.read_text())
    stage=record["staging"]
    if Path(stage).name!=stage or not stage.startswith(".generation_"+env+"_attempt_"):
        raise ValueError("Invalid dataset staging path")
    raw=dest.parent/stage/dest.name
    info=inspect_bank(env,ds,n,raw)
    if record["info"]!=info:
        raise ValueError("Reserved input or generation procedure changed")
    meta=raw.with_name(ENVS[env]+"_meta.json")
    publish(raw,dest)
    publish(meta,dest.with_name(meta.name))
    if evidence.exists():
        if json.loads(evidence.read_text())!=info:
            raise ValueError("Mismatched verification record")
    else:
        atomic(evidence,info)
    return info


def preflight(phase,source):
    """Verify the complete split before fitting. All later stages check its identity."""
    from .common import ROOT
    from .internal_study import recipes, DATA_SEEDS, ENVS as tasks, LOCK
    prefix=phase.split("_")[0]
    report=ROOT/"certificates"/f"{prefix}.json"
    summaries=[]
    files={}
    if prefix=="replica":
        # Include the earlier independent seeds in the cross-collision check.
        for d in DATA_SEEDS:
            for e in tasks:
                summaries.append(json.loads((base(e,d)/"generated.json").read_text()))
    for job in recipes(prefix+"_generate"):
        e,d=job["env"],job["ds"]
        run=json.loads((ROOT/"jobs"/job["experiment_id"]/"status.json").read_text())
        info=json.loads((base(e,d)/"generated.json").read_text())
        if (run["status"]!="complete" or run["configuration"]!=job or run["metrics"]!=info
                or info["ds"]!=d or info["dataset_env"]!=ENVS[e]
                or any(run[k]!=v for k,v in source.items())):
            raise ValueError("A generation job differs from the frozen recipe")
        raw=dataset(e,d)
        if phase.endswith("_prepare") and sha(raw)!=info["actual_sha256"]:
            raise ValueError("A reserved dataset changed before preparation")
        st=raw.stat()
        files[raw.as_posix()]=[st.st_size,st.st_mtime_ns,ident(info)]
        summaries.append(info)
    counts=verify_independence(summaries)
    receipt=dict(registration=LOCK,source=source,counts=counts,files=files)
    if report.exists():
        if json.loads(report.read_text())!=receipt:
            raise ValueError("Input identity changed after the split audit")
    elif phase.endswith("_prepare"):
        atomic(report,receipt)
    else:
        raise ValueError("Complete the preparation gate first")
    print("Reserved input identities checked",prefix,counts,flush=True)
    return receipt
