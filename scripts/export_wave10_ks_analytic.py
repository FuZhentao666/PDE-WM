"""Replay every recorded action against the actual measurements on an isolated path batch."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_ks_analytic as run
from scripts.export_wave10_phase import read, raw, require, open_gzip
from scripts.export_wave10_kernel import status
from pde_wm import wave10_ks_analytic as a
from pde_wm.wave10 import bank, common as cm, telemetry
from pde_wm.wave10.experiment import observation
from pde_wm.wave10.public_arrays import pack,unpack

REV = "266821b437860b39783685cce9e8ca1136939a90"
SHA = "83c33920643c56bdf54fc405cce8d4f015ecf2cdb5d7f8f526a0bb1a5a96443d"
DEST = ROOT/"results/wave10_archive/ks_analytic"


def same(x,y):
    torch.testing.assert_close(x,y,atol=0.,rtol=0.,equal_nan=True)


def validate(r,c):
    require(r["configuration"]==c and c["experiment_id"]==r["experiment_id"] and r["device"]=="cpu"
            and r["card"] is None and r["status"]=="complete" and r["exit_code"]==0
            and r["failure_reason"] is None and r["runtime"]>0. and
            r["git_commit"]==REV and r["source_sha256"]==SHA,"Wrong policy assignment")
    for old in r["earlier_attempts"]:
        require(old["configuration"]==c and old["status"]=="failed" and old["failure_reason"]
                and old["source_sha256"]==SHA and old["git_commit"]==REV,"Changed attempt")
    require(r["validated"]==c["n"]*c["horizon"]*len(a.ARMS),"Missing action replay")
    m = r["metrics"]
    require(set(m["rows"])==set(a.ARMS) and m["design"]["sensors"]==[0,18,36,54,72,90,108,127]
            and m["design"]["mode_rank"]==7 and 0<m["design"]["radius"]<1,"Wrong design")
    for row in m["rows"].values():
        require(row["pair_id"]==m["pair_id"] and row["input_id"]==m["input_id"]
                and row["n"]==c["n"] and row["horizon"]==500 and row["first_latent"] is None
                and row["evaluation_seed"]==740000+c["ds"],"Unmatched input")


@torch.no_grad()
def replay(c):
    torch.set_num_threads(1)
    home = a.STUDY/"jobs"/c["experiment_id"]
    r,path = status(home,c,original=True)
    r["earlier_attempts"] = [read(v/"run.json") for v in sorted(home.glob("attempt_*")) if v!=path]
    m,n = r["metrics"],c["n"]
    x = bank.case("ks",c["ds"],"stationary",cohort=c["cohort"],n=n,horizon=500)
    env = cm.environment(x["meta"])
    idx = env.sensor_indices(x["initial"],8)
    maps,cancel,offset,proof = a.operators(env,idx.numpy())
    tr = cm.load(path/"trace.pt")
    require(cm.ident(cm.hashes(tr))==m["trace_id"] and proof==m["design"] and m["diversity"]==a.diversity(x)
            and all(m[k]==x[k] for k in ("zero_id","pair_id","input_id")), "Changed measurements or operators")
    same(tr["field"][:n],x["zero"])
    requested = []
    for j,name in enumerate(a.ARMS):
        hist = {k:v[j*n:(j+1)*n] for k,v in tr.items()}
        z = m["rows"][name]
        require(cm.tensor_id(hist["action"])==z["action_sha256"] and
                all(z[k]==v for k,v in telemetry.summarize(hist,x).items()),"Alarm or cost mismatch")
        u = x["initial"]
        total = u.new_zeros(n)
        bound = bank.energy(u).clamp_min(1.)*100.
        prev = u.new_zeros(n,8)
        for k in range(500):
            y,mask = observation(env,u,x,k)
            if name=="zero":
                raw_action = torch.zeros_like(prev)
            elif name=="static":
                raw_action = cancel.expand_as(prev)
            elif name=="shuffled":
                raw_action = requested[k].roll(1,0)
                same(raw_action.clamp(-.6,.6),tr["action"][3*n:4*n,k].roll(1,0))
            else:
                raw_action = y@maps[name]
                if name=="tracking":
                    raw_action += offset
            if name=="fourier":
                requested.append(raw_action)
            act = raw_action.clamp(-.6,.6).contiguous()
            same(act,hist["action"][:,k])
            same((act-prev).norm(dim=1),hist["action_change"][:,k])
            same(act.norm(dim=1),hist["action_norm"][:,k])
            same((raw_action.abs()>=.6).float().mean(1),hist["saturation"][:,k])
            u = env.step(u,act)
            field,effort = bank.energy(u),bank.effort(act)
            same(field,hist["field"][:,k])
            same(effort,hist["effort"][:,k])
            same(field+effort,hist["cost"][:,k])
            total += field+effort
            same(total,hist["cumulative"][:,k])
            same(~bank.finite(u)|~torch.isfinite(total)|(field>bound),hist["physical_flag"][:,k])
            code = telemetry.event_codes(None,None,None,act,u,total)
            code[~bank.finite(raw_action)] = telemetry.MODULES.index("action")
            if name in a.OBJECTIVES:
                code[~bank.finite(y)] = telemetry.MODULES.index("observation")
            same(code,hist["module"][:,k])
            prev = act
    r.update(hypothesis=c["hypothesis"],environment="ks",dataset_seed=c["ds"],training_seed=None,checkpoint=None,
             evaluation_seed=x["eval_seed"],validated=n*500*len(a.ARMS),trace_sha256=cm.sha(path/"trace.pt"))
    validate(r,c)
    return raw(pack(r))


def tasks(dev):
    return [c for stage in (["development"] if dev else run.PHASES) for c in run.tasks(stage)]


def records(path,dev):
    doc = read(path/"manifest.json")
    h = hashlib.sha256()
    with gzip.open(path/"records.jsonl.gz","rb") as f:
        for c,line in zip(tasks(dev),f,strict=True):
            h.update(line)
            row = unpack(json.loads(line))
            validate(row,c)
            yield row
    require(doc==dict(jobs=len(tasks(dev)),sha256=h.hexdigest()),"Changed analytic release")


def export(out,dev,workers):
    jobs = tasks(dev)
    for c in jobs:
        home = a.STUDY/"jobs"/c["experiment_id"]
        require(not (home/"active").exists() and (home/"status.json").exists()
                and read(home/"status.json")["status"]=="complete","Unfinished analytic group")
    if not dev:
        from scripts import run_wave10_ks_blocks as other
        for phase in other.PHASES:
            for c in other.tasks(phase):
                home = a.STUDY.parent/"wave10_ks_blocks/jobs"/c["experiment_id"]
                require(not (home/"active").exists() and (home/"status.json").exists() and
                        read(home/"status.json")["status"]=="complete","Wait for the full KS study")
    out.mkdir(exist_ok=False,parents=True)
    digest = hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool,open_gzip(out/"records.jsonl.gz") as f:
        for j,line in enumerate(pool.map(replay,jobs),1):
            digest.update(line)
            f.write(line)
            print("Validated",j,flush=True)
    (out/"manifest.json").write_bytes(raw(dict(jobs=len(jobs),sha256=digest.hexdigest())))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--development-only",action="store_true")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--workers",type=int,default=6)
    args = p.parse_args()
    if not args.verify:
        export(args.out,args.development_only,args.workers)
    print("Complete",sum(1 for _ in records(args.out,args.development_only)))
