"""Independent development refits. Only training data and input digests enter this module."""
from pathlib import Path
import os
import subprocess
import sys
import time
import json

from pde_wm.wave10_risk_io import ROOT, read

OUT = ROOT/"data128"
ENVIRONMENTS = ("turb","jets")


def config(group):
    assert group in ("preparetrial","fittrial")
    prepare = group=="preparetrial"
    return [dict(stage="refit",phase="prepare" if prepare else "fit",env=env,
                 training=str(OUT),ds=61117201+100019*j,seed=271123+17*j,
                 bank_size=64,shards=8,teacher_n=256,teacher_horizon=192,updates=800,
                 role="development",backend="cpu" if prepare else "cuda")
            for j,env in enumerate(ENVIRONMENTS)]


def paths(c):
    from pde_wm.wave10 import common as cm
    dest = Path(c["training"])
    assert dest.parent==ROOT and dest==cm.ROOT and dest/"data"==cm.DATA
    return cm.base(c["env"],c["ds"]),cm.dataset(c["env"],c["ds"])


def prepare(c):
    from pde_wm.wave10 import training,holdout
    from pde_wm.wave10.common import atomic,sha,ident,load
    folder, dest = paths(c)
    folder.mkdir(parents=True,exist_ok=True)
    receipt = folder/"reserved.json"
    env,ds,n = c["env"],c["ds"],c["bank_size"]
    if not receipt.exists():
        assert not dest.exists()
        work = dest.parent/("staging-"+str(time.time_ns()))
        work.mkdir(parents=True,exist_ok=False)
        args = holdout.generator_args(env,ds,n,work)
        subprocess.run([sys.executable,"-u",str(holdout.SOURCE/"scripts/generate_datasets.py"),*args],check=True)
        raw = work/dest.name
        note = holdout.fingerprint(env,load(raw),n)
        atomic(receipt,dict(config=c,args=args,staging=work.name,sha=sha(raw),fingerprint=note))
    note = read(receipt)
    assert note["config"]==c and Path(note["staging"]).name==note["staging"]
    work = dest.parent/note["staging"]
    raw = work/dest.name
    assert note["args"]==holdout.generator_args(env,ds,n,work) and sha(raw)==note["sha"]
    assert ident(holdout.fingerprint(env,load(raw),n))==ident(note["fingerprint"])
    holdout.publish(raw,dest)
    side = work/(holdout.ENVS[env]+"_meta.json")
    holdout.publish(side,dest.parent/side.name)
    anchor = training.prepare(env,ds)
    assert anchor["dataset_sha256"]==note["sha"]
    print("prepared",env,ds,anchor["anchor_id"],flush=True)
    note = dict(anchor=anchor,fingerprint=note["fingerprint"],config=c,
                dataset_sha256=note["sha"],anchor_sha256=sha(folder/"anchor.pt"))
    atomic(folder/"ready.json",note)
    return note


def fit(c):
    from pde_wm.wave10 import teaching,observer,fir
    from pde_wm.wave10.common import ident,sha,load,hashes,atomic
    folder,dest = paths(c)
    prepared = read(folder/"ready.json")
    assert prepared["config"]==dict(c,phase="prepare",backend="cpu")
    assert sha(dest)==prepared["dataset_sha256"] and sha(folder/"anchor.pt")==prepared["anchor_sha256"]
    env,ds,seed = c["env"],c["ds"],c["seed"]
    anchor = prepared["anchor"]["anchor_id"]
    teacher,models,times = [],{},{}
    for j in range(c["shards"]):
        start = time.monotonic()
        path = teaching.file_for(env,ds,j)
        if not path.exists():
            teaching.run(folder,env=env,ds=ds,shard=j,n=c["teacher_n"],horizon=c["teacher_horizon"])
        data = load(path)
        m = data["meta"]
        assert (m["env"],m["ds"],m["training_seed"],m["n"],m["horizon"],m["anchor_id"],m["split"])==(
            env,ds,5000000+100*ds+j,c["teacher_n"],c["teacher_horizon"],anchor,"train_100")
        assert m["stream_id"]==ident(hashes(data["fields"]))
        teacher.append(dict(m,sha256=sha(path)))
        times["teacher"+str(j)] = time.monotonic()-start
        print("teacher",j,times["teacher"+str(j)],flush=True)
    assert len(teacher)==8
    stream = ident([v["stream_id"] for v in teacher])
    for name in ("contrast","state","direct","fir"):
        start=time.monotonic()
        if name=="fir":
            m=fir.train(folder,env=env,ds=ds)
        else:
            m=observer.train(folder,env=env,ds=ds,seed=seed,objective=name,
                             coverage="extended",updates=c["updates"])
        assert (m["stream_id"],m["anchor_id"],m["objective"],m["seed"])==(
            stream,anchor,name,42 if name=="fir" else seed)
        path=Path(m["path"])
        assert m["state_id"]==ident(hashes(load(path)["model"]))
        models[name]=dict(sha256=sha(path),**{k:m[k] for k in
                          ("state_id","stream_id","anchor_id","objective","seed","n","horizon","rows")})
        times[name]=time.monotonic()-start
        print("observer",name,times[name],flush=True)
    out = dict(config=c,anchor=anchor,teaching=teacher,stream=stream,
               times=times,models=models,ready=sha(folder/"ready.json"))
    atomic(folder/"trained.json",out)
    return out


def assigned_bank(env,initial,noise,n,horizon,name,role):
    from pde_wm import wave10_veto as veto
    from pde_wm.wave10.common import tensor_id
    bank,proof = veto.inputs(env,initial,noise,n,horizon)
    return dict(id=name,env=env,role=role,initial=initial,noise=noise,proof=proof,
                noise_rows=[tensor_id(x) for x in bank["noise"]],
                drive_rows=[tensor_id(x) for x in bank["drive"]])


def training_row(root,env,ds,role):
    folder=Path(root)/"matched"/f"{env}_d{ds}"
    trained = read(folder/"trained.json")
    ready = read(folder/"ready.json")
    return dict(id=f"{role}_{env}_{ds}",env=env,role=role,ds=ds,seed=trained["config"]["seed"],
                fingerprint=ready["fingerprint"],teaching=trained["teaching"])


def execute(c,device="cuda"):
    assert device==c["backend"] and c["phase"] in ("prepare","fit")
    outcome = prepare(c) if c["phase"]=="prepare" else fit(c)
    return dict(config=c),outcome
