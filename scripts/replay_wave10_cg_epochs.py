"""Recompute only the ControlGym dynamics fits and panels exposed to reused epoch seeds."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

if __package__:
    from . import check_wave10_streams as rules,wave10_stream_jobs as job
else:
    import check_wave10_streams as rules,wave10_stream_jobs as job

ORIGIN="38026b554d2a25ddaf2b73759d5a387a5077b7d5"
SOURCE="f15aed2bcb6ceebd66a57000950f2a18fd895c14945c217b4cd08c683925d009"
DESIGN="f3a72a39356170d9c3d068af6e9c3100163b3f72f45016f7f45020970bdeab79"
ROOT=Path("outputs/wave10_cg_blocks")
ARMS=("ph","ph.fixed","free","lowrank","gru")


def plan(ex):
    tasks=[]
    fits={}
    for phase in ("train","eval"):
        for c in ex.recipes(phase):
            if c["seed"] not in rules.LABELS or c["method"] not in rules.MODELS:
                continue
            t=c["seed"]
            env,d,m=c["env"],c["ds"],c["method"]
            key=env,d,m,t
            job.require(c["device"]=="cpu" and c["plan_id"]==DESIGN and
                        dict(ex.BLOCKS)[d]==t,"Different source assignment")
            name="epoch_"+c["experiment_id"]
            if phase=="train":
                job.require(key not in fits and c["epochs"]==60,"Wrong fit")
                fits[key]=name
            else:
                job.require(c["arm"] in ARMS and c["n"]==256 and c["horizon"]==100 and
                            (c["length"],c["steps"])==(6,20),"Different comparison")
            tasks.append(dict(id=name,configuration=c,fit=fits[key],
                              epoch_seeds=[rules.epoch(t,k,True) for k in range(1,61)]))
    job.require(len(tasks)==len({x["id"] for x in tasks})==216 and len(fits)==96,"Incomplete external assignment")
    return tasks


class Schedule:
    """The original training module invokes manual_seed once before fitting and once per epoch."""

    def __init__(self,module,label,log):
        self.module=module
        self.label=label
        self.log=log

    def __getattr__(self,key):
        return getattr(self.module,key)

    def manual_seed(self,seed):
        if seed==self.label:
            return self.module.manual_seed(seed)
        k,rem=divmod(seed-50_000-self.label,1000)
        job.require(rem==0 and 1<=k<=60,"Unregistered seed call")
        new=rules.epoch(self.label,k,True)
        with self.log.open("a",encoding="ascii",newline="\n") as f:
            f.write(json.dumps([k,seed,new])+"\n")
        return self.module.manual_seed(new)


def log_check(log,t):
    required=[[i,rules.epoch(t,i),rules.epoch(t,i,True)] for i in range(1,61)]
    seen=[json.loads(x) for x in log.read_text(encoding="ascii").splitlines()]
    job.require(all(v in required for v in seen) and set(tuple(x) for x in seen)==set(tuple(x) for x in required),
                "Unmatched training draws")
    job.require([v for i,v in enumerate(seen) if v not in seen[:i]]==required,"Wrong epoch order")
    return seen


def verify(record,assignment,pin):
    data=job.checked(record,assignment,pin)
    c=assignment["configuration"]
    t=c["seed"]
    payload=data["payload"]
    job.require(data["approval"] and payload["task"]==c and data["fit"]==assignment["fit"] and
                data["plan"]==job.digest(assignment["epoch_seeds"]) and data["device"]=="cpu" and
                data["parent"]==c["experiment_id"] and data["parent_metrics"],"Changed parent")
    if c["stage"]=="train":
        f=payload["training"]
        job.require(c["epochs"]==f["epochs"]==60 and f["seed"]==t and f["dataset_seed"]==c["ds"] and
                    f["train_stream_seed"]==50000+t and f["best_epoch"] in range(0,61,5) and
                    data["epochs"]==assignment["epoch_seeds"] and data["calls"]>=60 and
                    data["initialization"]==t and data["state"]==f["state_id"],"Invalid corrected dynamics fit")
    else:
        job.require(payload["state_id"]==data["state"] and len(payload["initial_ids"])==256 and
                    set(payload["by_horizon"])=={"20","100"},"Incomplete controller replay")


def execute(spec,work,attempt):
    import torch
    from pde_wm import wave10_cg_blocks as ex
    from pde_wm.wave10 import common,training
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    job.require(not torch.cuda.is_available() and common.ROOT==ROOT and
                common.DATA==Path("data/wave10_cg_blocks"),"Different runner or inputs")
    c=spec["configuration"]
    t=c["seed"]
    parent=job.read(ROOT/"jobs"/c["experiment_id"]/"status.json")
    job.require(parent["status"]=="complete" and parent["configuration"]==c and parent["git_commit"]==ORIGIN
                and parent["source_sha256"]==SOURCE,"No matching original execution")
    original=job.read(Path(parent["artifact_path"])/"batch.json")
    job.require(job.digest(original)==parent["metrics"]["canonical_sha256"],"Changed parent payload")
    pack=ex.checked_pack(c["env"],c["ds"])
    approval=job.digest(pack["info"])
    training_dir=work.parent/spec["fit"]
    model=training_dir/"checkpoint.pt"
    log=training_dir/"epochs.jsonl"
    job.require(not model.resolve().is_relative_to(ROOT.resolve()),"Unsafe fit folder")
    def isolated(env,ds,method,seed,legacy=False):
        job.require((env,ds,method,seed,legacy)==(c["env"],c["ds"],c["method"],t,False),"Unmatched requested fit")
        return model
    train=c["stage"]=="train"
    if not train:
        meta=job.read(training_dir/"result.json")
        job.require(meta["data"]["approval"]==approval and meta["data"]["plan"]==job.digest(spec["epoch_seeds"])
                    and meta["receipt"]["job"]==spec["fit"],"Unverified dependency")
    # These module-local substitutions live only inside one child process.
    # Both trainer and evaluator can reach only the designated private fit.
    with patch.object(common,"checkpath",isolated),patch.object(training,"checkpath",isolated), \
            patch.object(training,"torch",Schedule(torch,t,log)):
        ex.run(attempt,c,approval=approval)
    raw=job.read(attempt/"batch.json")
    history=job.read(training_dir/"history.json")["history"]
    calls=log_check(log,t)
    checkpoint=common.load(model)
    state=common.ident(common.hashes(checkpoint["model"]))
    job.require(state==checkpoint["summary"]["state_id"] and
                [r["epoch"] for r in history]==list(range(0,61,5)) and
                checkpoint["summary"]["best_epoch"]==min(history,key=lambda v:v["val_loss"])["epoch"],
                "Wrong validation rule or checkpoint")
    report=dict(parent=c["experiment_id"],parent_metrics=job.digest(original),approval=approval,
                payload=raw,fit=spec["fit"],state=state,plan=job.digest(spec["epoch_seeds"]),device="cpu")
    if train:
        keep=("seed","device","env","method","epochs","batch_size","dataset_seed","anchor_id","split_id",
              "precision","train_stream_seed","route_b_version","dt")
        job.require(raw["training"]==checkpoint["summary"] and
                    all(raw["training"][k]==original["training"][k] for k in keep),"Different training inputs")
        report.update(epochs=spec["epoch_seeds"],calls=len(calls),initialization=t,validation=history)
    else:
        keep=("anchor_id","measurement_id","latent_dim","pair_id","pairing","sensor_id","sensor","sensors",
              "evaluation_seed","reset_seeds","initial_ids","dataset_sha256","native_limit","audit",
              "noise_std","planner")
        job.require(state==meta["data"]["state"] and all(raw[k]==original[k] for k in keep) and
                    all(raw["by_horizon"][h][k]==original["by_horizon"][h][k] for h in ("20","100")
                        for k in ("zero_cost","zero_native","zero_failure","zero_truncated")),
                    "Different evaluation setting")
    return report


def main():
    p=job.cli(argparse.ArgumentParser(description=__doc__))
    args=p.parse_args()
    job.require(1<=args.workers<=64 and not args.out.resolve().is_relative_to(ROOT.resolve()),
                "Choose a separate experiment directory")
    os.environ.update(WAVE10_DATA="data/wave10_cg_blocks",WAVE10_OUTPUT=str(ROOT),WAVE10_COMMIT=ORIGIN,
                      CUDA_VISIBLE_DEVICES="",ROCR_VISIBLE_DEVICES="-1",HIP_VISIBLE_DEVICES="-1")
    sys.path.insert(0,str(args.frozen.resolve()))
    from scripts import run_wave10_cg_blocks as runner
    from pde_wm import wave10_cg_blocks as ex
    job.require(runner.ROOT.resolve()==args.frozen.resolve() and
                runner.source()==dict(git_commit=ORIGIN,source_sha256=SOURCE),"Changed frozen source")
    tasks=plan(ex)
    pin=job.configuration(__file__,rules.__file__,args.revision,ORIGIN,tasks)
    if args.index is not None:
        job.child(args,tasks,pin,execute,verify)
        return
    with job.lease(args.out,"active"):
        job.bind(args.out/"plan.json",dict(pin=pin,tasks=tasks))
        for stage in ("train","eval"):
            ids=[i for i,s in enumerate(tasks) if s["configuration"]["stage"]==stage and
                 (not args.pilot or (s["configuration"]["env"],s["configuration"]["seed"])==("cg_burgers",1211))]
            job.stage(__file__,args,ids,tasks,pin,verify)


if __name__=="__main__":
    main()
