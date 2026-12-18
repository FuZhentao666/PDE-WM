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
    return dict(sizes=sizes, dataset_env=desired["env"], starts=starts, hashes=protocols,
                n_distinct=len(all_ids), protocol=desired)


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


def generate(out, *, env, ds, n, protocol, device="cpu"):
    from .internal_study import DATA_SEEDS, N, PROTOCOL, sealed
    if not sealed() or protocol!=PROTOCOL or ds not in DATA_SEEDS or n!=N or device!="cpu":
        raise ValueError("Internal holdout not sealed")
    dest = dataset(env,ds)
    dest.parent.mkdir(exist_ok=True,parents=True)
    evidence = base(env,ds)/"generated.json"
    recipe = generator_args(env,ds,n,dest.parent)
    if not dest.is_file():
        if evidence.exists():
            raise ValueError("Existing bank is missing its data")
        # Stage in the data directory to preserve atomic publication across mounts.
        work = dest.parent/(".generation_"+env+"_"+Path(out).name)
        work.mkdir(exist_ok=False)
        script = SOURCE/"scripts"/"generate_datasets.py"
        subprocess.run([sys.executable,"-u",str(script),*generator_args(env,ds,n,work)],
                       cwd=Path.cwd(),check=True)
        raw = work/dest.name
        data = load(raw)
        fingerprint(env,data,n)
        meta = raw.with_name(ENVS[env]+"_meta.json")
        move_new(raw,dest)
        move_new(meta,dest.with_name(meta.name))
    info = fingerprint(env,load(dest),n)
    seen = []
    for development in (42,202709):
        if dataset(env,development).exists():
            previous = load(dataset(env,development))
            for k in info["sizes"]:
                seen.extend(tensor_id(t) for t in previous[k]["u"][:,0])
    if len(set(seen).intersection(t for values in info["starts"].values() for t in values)):
        raise ValueError("An independent start was seen during development")
    info["checked_development_starts"] = len(seen)
    info.update(ds=ds, path=str(dest), generator=recipe, actual_sha256=sha(dest),
                generator_lf_sha256=hashlib.sha256((SOURCE/"scripts"/"generate_datasets.py")
                                                 .read_bytes().replace(b"\r\n",b"\n")).hexdigest())
    if evidence.exists():
        if json.loads(evidence.read_text())!=info:
            raise ValueError("Independent bank or source changed")
    else:
        atomic(evidence,info)
    return info
