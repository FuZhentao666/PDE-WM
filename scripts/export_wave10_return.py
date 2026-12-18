"""Release the locked return-path study after rechecking all assignments and traces.

Without --final only development episodes and their training products are read.
Use the immutable checkout for simulations and the current code for this audit.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_return as run
from scripts.export_wave10_phase import check_trace,read,open_gzip,raw,require,same_tensor
from scripts.export_wave10_poles import audit_arm,record,validate
from pde_wm import wave10_return_study as study,wave10_enstrophy as law
from pde_wm.wave10.bank import energy,effort
from pde_wm.wave10.common import hashes,tensor_id,load,ident
from pde_wm.wave10.telemetry import list_finite
from pde_wm.wave10.public_arrays import pack,unpack

PILOT=("e981508fba487cd560b239bbaac5745496b517b5",
       "adeedef06cb87096db01cb7f921d90e7be90776cc49900f75dfa9fb5dc111c48")
ANCHOR="51c1ee8fd8d639811a785cd07732820a6ef0d2a87699f22d97af76c78496b0e0"
DEST=ROOT/"results/wave10_archive/return"
EVAL=study.TYPES[2:]


def publication():
    pin=read(run.PIN_FILE)
    observed=run.pins()
    require(observed==dict(pin,git_commit=observed["git_commit"]) and pin["jobs"]==384,
            "Locked simulation code or treatment assignments differ")
    return pin


def registered(final):
    for split in (("pilot","independent") if final else ("pilot",)):
        for phase in study.TYPES:
            yield from run.plan(split,phase)


def source(c,pin):
    return PILOT if c["split"]=="pilot" else (pin["git_commit"],pin["source_sha256"])


def certify(cert,pin):
    parent={k:v for k,v in cert.items() if k!="sha256"}
    require(cert["sha256"]==ANCHOR==ident(parent) and cert["publication"]==pin,
            "Changed preregistration or input chronology")
    run.validate_new(cert["earlier"],cert["banks"])
    require({k:len(v) for k,v in cert["earlier"].items()}==dict(turb=55088,jets=48224),
            "Incomplete sample population")
    return cert["banks"]


def masked_max(a,b,mask):
    bad=~torch.isfinite(a).all(-1)|~torch.isfinite(b).all(-1)
    require(not (mask&bad).any(),"Invalid comparison on a finite history")
    return float((a[mask]-b[mask]).abs().max()) if mask.any() else None


@torch.no_grad()
def conventional(k,t,nets,P):
    name,mode,gain=study.BASELINES[k]
    y,a,q=[t[z] for z in ("y","action","readout")]
    prior=torch.cat((torch.zeros_like(a[:,:1]),a[:,:-1]),1)
    lagged=torch.cat((torch.zeros_like(y[:,:1]),y[:,:-1]),1)
    mask=torch.ones_like(y)
    prev_mask=mask.clone()
    prev_mask[:,0]=0.
    # Replay a single sequence on CPU with the observed previous actions.
    # The held-out run used one online GPU call per period.
    net=nets[k].observer
    _,target,_=net(y,lagged,mask,prev_mask,prior)
    if name in ("G","L"):
        target=gain*target
    good=torch.isfinite(q).all(-1)
    discrepancy=masked_max(q/(1.+q.abs()),target/(1.+q.abs()),good)
    require(discrepancy is not None and discrepancy<1.e-3,"Replayed conventional readout differs")
    q64=q.double()
    command=-q64.clamp(-1.2,1.2)
    if mode=="forcing_span":
        command=command@P
        command=command/(command.abs().amax(2,keepdim=True)/1.2).clamp_min(1.)
    if name in ("C","F"):
        command=gain*command
    valid=torch.isfinite(a).all(-1)
    require(torch.equal(valid,torch.isfinite(command).all(-1)),"Unexplained actuator failure")
    action_error=masked_max(a.double(),command,valid)
    require(action_error is not None and action_error<3.e-6,"Incorrect conventional policy transformation")
    return dict(readouts=int(good.sum()),actions=int(valid.sum()),readout_error=discrepancy,action_error=action_error)


def audit_other(k,t,nets,P,row,initial,bound):
    if k=="zero":
        require(not t["action"].count_nonzero(),"Nonzero untreated command")
        info=dict(actions=t["action"].shape[0]*t["action"].shape[1],action_error=0.)
    else:
        info=conventional(k,t,nets,P)
    require(row["norm_by_start"]==list_finite(t["action_norm"].mean(1)),"Altered path effort")
    result=law.check(t["field"].numpy(),initial,bound)
    info.update(first_excess=result["first"].tolist(),finite_steps=result["checked"].tolist())
    return info


def cross_check(t,x):
    """Check event labels directly instead of inferring them from episode means."""
    q,a,u=t["readout"],t["action"],t["internal"]
    n,h=a.shape[:2]
    charge=effort(a.reshape(-1,8)).view(n,h)
    require(torch.allclose(charge,t["effort"],atol=1.e-8,rtol=2.e-6,equal_nan=True),"Incorrect action expense")
    require(torch.allclose(t["action_norm"],a.norm(dim=2),atol=2.e-6,rtol=2.e-6,equal_nan=True),"Action norm differs")
    require(torch.equal(t["latent_flag"],~torch.isfinite(u)|(u>100)) and
            torch.equal(t["readout_flag"],(~torch.isfinite(q)|(q.abs()>100)).any(2)),
            "Readout or memory alarm mismatch")
    # Initial energy was evaluated on the device. Check for classification
    # differences with a double-precision reference, and surface every one.
    threshold=100.*energy(x.double()).clamp_min(1.)[:,None]
    expected=(t["field"]>threshold)|~torch.isfinite(t["field"])|~torch.isfinite(t["cumulative"])
    require(torch.equal(t["physical_flag"],expected),"Physical alarm inconsistent with initial field")
    running=torch.zeros(n)
    for j in range(h):
        running+=t["cost"][:,j]
        require(same_tensor(running,t["cumulative"][:,j]),"Partial sum differs")


def traced(c,m,p):
    n=c["n"]
    env,d,s=c["env"],c["train_ds"],c["stage"]
    proof=check_trace(c,m,p)
    trace=load(p)["trace"]
    pde,ops,metadata=study.ph.operators(env,0,c["refine"])
    r,P=ops["arrays"][0]["response"],ops["forcing_span"]
    require(metadata==m["geometry"] and m["common"]["dt"]==pde.dt and
            m["common"]["substeps"]==pde.substeps,"Incorrect spatial inputs or integration setup")
    weights,meta=study.linear(env,d)
    require(meta==m["fit"] and m["coefficients"]=={k:weights[k].tolist() for k in study.ABBREV},
            "Inconsistent load coefficients")
    maps,control=study.interventions(s,weights,r,P)
    require(control==m["settings"] and list(m["rows"])==c["arms"]==study.keys(s),"Feedback matrix differs")
    nets,ids=study.baselines(env,d,c["seed"],"cpu",meta,weights) if s=="utility" else ({},{})
    require(m["learned"]==ids,"Incorrect learned weights")
    x,f,y,seed=study.inputs(env,c["ds"],n,500,c["split"])
    require(seed==c["evaluation"]==m["evaluation_seed"] and m["starts"]==[tensor_id(u) for u in x] and
            hashes(dict(initial=x,noise=y,forcing=f))==m["inputs"] and (f[:,:,2].abs()<=law.MAX_LOAD).all(),
            "Episode inputs differ")
    bound=law.bound(pde)["step"]
    require(abs(m["growth_bound"]-bound)<1.e-7,"Incorrect growth bound")
    initial=energy(x).numpy()
    proof["arms"]={}
    for i,k in enumerate(c["arms"]):
        t={name:v[n*i:n*(i+1)] for name,v in trace.items()}
        row=m["rows"][k]
        cross_check(t,x)
        if k in maps and k!="zero":
            info=audit_arm(t,row,maps[k],P.double(),initial,bound,m["settings"][k[0]]["leading"])
        else:
            info=audit_other(k,t,nets,P.double(),row,initial,bound)
        require(row["first_excess"]==info["first_excess"],"Changed growth flags")
        # Diagnostics include the first witness and alarm times. Retain
        # the maximum residuals from the finite prefix cross-check.
        if "prefix_balance" in info:
            proof_info=info.pop("prefix_balance")
            info.update(balance_error=max((x for x in proof_info["algebra_error"] if x is not None),default=None),
                        rounded_error=max((x for x in proof_info["rounded_error"] if x is not None),default=None))
            for name in ("peak_before","peak_after","peak_step"):
                info.pop(name)
        proof["arms"][k]=info
    return proof


def one(task):
    c,pin=task
    torch.set_num_threads(1)
    r,path=record(study.STUDY/"jobs"/c["experiment_id"],c,source(c,pin))
    m=r["metrics"]
    phase=c["stage"]
    env,d=c["env"],c["train_ds"]
    if phase=="train":
        with study.separate_output():
            _,info=study.observer.restore_observer(env,d,c["seed"],c["objective"],c["coverage"],study.SENSOR)
        require(m==info,"Published training curve differs from checkpoint")
        checkpoint=m["path"]
    elif phase=="fit":
        weights,meta=study.linear(env,d)
        net,training=study.load_filter.restore_observer(env,d,42,"load_filter","forcing",study.SENSOR)
        compressed=(net.weight.double()@net.directions.double()).float()
        require(m==meta and torch.equal(compressed,weights["E"]) and m["source"]==training["state_id"] and
                m["stream"]==training["stream_id"] and m["target"]==training["training_labels_id"] and
                m["anchor_id"]==training["anchor_id"] and m["windows"]==training["rows"] and
                m["response"]==tensor_id(net.response) and m["sensor"]==training["sensor_id"],
                "Incorrect transfer of supervised baseline")
        r["training_proof"]={k:training[k] for k in ("state_id","stream_id","training_labels_id",
                                                     "anchor_id","sensor_id","rows","path")}
        checkpoint=str(study.weights_file(env,d))
    else:
        r["trace_validation"]=traced(c,m,path/"trace.pt")
        checkpoint={"linear":m["fit"]["id"],**m["learned"]}
    r.update(dataset_seed=c.get("ds",d),training_seed=c["seed"],training_data=d,
             evaluation_seed=m.get("evaluation_seed"),hypothesis=c["hypothesis"],
             environment=env,checkpoint=checkpoint)
    return raw(pack(r) if phase in EVAL else r)


def shard(c):
    if c["split"]=="pilot":
        return "pilot"
    if c["stage"] not in EVAL:
        return "calibration"
    idx=study.replication.REPLICA_DATA.index(c["train_ds"])//8
    return c["env"]+"_"+str(idx)


def group_jobs(final):
    groups=defaultdict(list)
    for c in registered(final):
        groups[shard(c)].append(c)
    return groups


def export(out,final,workers):
    pin=publication()
    if final:
        # Check every status before opening a single independent result.
        for c in registered(True):
            path=study.STUDY/"jobs"/c["experiment_id"]
            require(not (path/"active").exists(),"Active task, keep study sealed")
            with (path/"status.json").open(encoding="utf-8") as f:
                status=next(v for v in f if v.startswith('  "status":'))
                require(status.split('"')[3]=="complete","Unfinished tasks, keep study sealed")
    out.mkdir(exist_ok=True,parents=True)
    if final:
        cert=read(study.STUDY/"preflight.json")
        certify(cert,pin)
        with open_gzip(out/"preflight.json.gz") as f:
            f.write(raw(cert))
    groups=group_jobs(final)
    files={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label,jobs in groups.items():
            h=hashlib.sha256()
            filename=label+".jsonl.gz"
            with open_gzip(out/filename) as f:
                for i,line in enumerate(pool.map(one,[(c,pin) for c in jobs])):
                    f.write(line)
                    h.update(line)
                    if i%8==7 or i+1==len(jobs):
                        print(label,i+1,"of",len(jobs),flush=True)
            files[filename]=dict(rows=len(jobs),uncompressed_sha256=h.hexdigest())
    run.runner.dump(out/"manifest.json",dict(status="complete" if final else "pilot",
                     jobs=sum(len(s) for s in groups.values()),publication=pin,files=files,
                     certificate=ANCHOR if final else None,pilot=PILOT))


def verify(root,final=True):
    """Fail on any missing, duplicated, re-paired or differently calibrated block."""
    meta=read(root/"manifest.json")
    pin=publication()
    groups=group_jobs(final)
    require(meta["publication"]==pin and meta["status"]==("complete" if final else "pilot") and
            set(meta["files"])=={s+".jsonl.gz" for s in groups} and meta["jobs"]==(392 if final else 8)
            and tuple(meta["pilot"])==PILOT,"Unknown publication or incomplete assignments")
    if final:
        with gzip.open(root/"preflight.json.gz","rb") as f:
            banks=certify(json.load(f),pin)
        require(meta["certificate"]==ANCHOR,"Unpinned eligibility")
    nets,coef,inputs,choices,available={},{},{},{},set()
    for label,jobs in groups.items():
        h=hashlib.sha256()
        filename=label+".jsonl.gz"
        with gzip.open(root/filename,"rb") as f:
            for c,line in zip(jobs,f,strict=True):
                h.update(line)
                r=unpack(json.loads(line))
                validate(c,r,source(c,pin))
                for old in r["earlier_attempts"]:
                    validate(c,old,source(c,pin))
                    require(old["status"]=="failed" and old["failure_reason"],"Unreported attempt")
                require(r["exit_code"]==0 and r["status"]=="complete" and not r["failure_reason"]
                        and c["experiment_id"] not in available,"Incomplete or repeated record")
                available.add(c["experiment_id"])
                key=(c["env"],c["train_ds"])
                m,st=r["metrics"],c["stage"]
                if st=="train":
                    require((m["env"],m["ds"],m["seed"],m["objective"],m["coverage"],m["sensors"],m["updates"])==
                            (*key,c["seed"],c["objective"],c["coverage"],study.SENSOR,800),"Different learned head")
                    tag=next(k for k,v in study.MODELS.items() if v==(c["objective"],c["coverage"]))
                    nets[key,tag]=m
                elif st=="fit":
                    proof=r["training_proof"]
                    require(m["id"]==ident({k:v for k,v in m.items() if k!="id"}) and
                            (m["env"],m["train_ds"])==key and
                            all(m[k]==proof[v] for k,v in (("source","state_id"),("anchor_id","anchor_id"),
                                ("stream","stream_id"),("sensor","sensor_id"),("target","training_labels_id"),
                                ("windows","rows"))),"Unpaired training streams or fit hashes")
                    if c["split"]=="independent":
                        for model in study.MODELS:
                            info=nets[key,model]
                            require((info["anchor_id"],info["stream_id"])==(m["anchor_id"],m["stream"]),
                                    "Unequal training population")
                    coef[key]=m
                else:
                    common=m["common"]
                    proof=r["trace_validation"]
                    require(m["fit"]==coef[key] and list(m["rows"])==c["arms"]==list(proof["arms"]) and
                            proof["rows"]==c["n"]*len(c["arms"]) and proof["horizon"]==500,
                            "Changed coefficient or missing arm audit")
                    block=dict(inputs=m["inputs"],starts=m["starts"],seed=m["evaluation_seed"],input_id=ident(m["inputs"]))
                    require(inputs.setdefault(key,block)==block and block["input_id"]==common["input_id"] and
                            c["evaluation"]==block["seed"] and len(block["starts"])==c["n"] and
                            all(c[k]==common[k] for k in ("env","ds","n","horizon","device")),
                            "Exogenous inputs or panel counts disagree")
                    if c["split"]=="independent":
                        require(block==banks[f"{c['env']}_{c['ds']}"],"Incorrect registered test bank")
                    if st=="utility":
                        for tag in ("F","L"):
                            require(m["learned"][tag]==coef[key]["baselines"][tag]["id"],"Changed FIR")
                        if c["split"]=="independent":
                            for model in study.MODELS:
                                require(m["learned"][model]==nets[key,model]["state_id"],"Changed neural observer")
                    else:
                        require(not m["learned"],"Unknown training input")
                    for tag in ("W","E"):
                        require(tensor_id(torch.tensor(m["coefficients"][tag],dtype=torch.float32))==coef[key]["weights"][tag],
                                "Damaged feedback coefficients")
                        direction=m["settings"][tag]
                        for term in ("threshold","leading","orthogonal"):
                            require(choices.setdefault((key,tag,term),direction[term])==direction[term],
                                    "Different gain or feedback direction")
                    for k,row in m["rows"].items():
                        require(row["pair_id"]==ident(common) and row["input_id"]==block["input_id"] and
                                row["evaluation_seed"]==block["seed"] and
                                proof["arms"][k]["first_excess"]==row["first_excess"] and
                                row["pde_dt"]==common["dt"] and row["pde_substeps"]==common["substeps"],
                                "Incorrect denominator or horizon")
                yield r
        require(meta["files"][filename]==dict(rows=len(jobs),uncompressed_sha256=h.hexdigest()),
                "Altered path ledger")
    require(len(available)==meta["jobs"],"Missing tasks")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--final",action="store_true")
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    if not args.verify:
        export(args.out,args.final,args.workers)
    print("Verified jobs",sum(1 for _ in verify(args.out,args.final)))
