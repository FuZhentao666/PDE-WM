"""Validate each execution and release the fresh signed replay once all jobs close."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_wave10_signed_replay as reg, check_wave10_phase_signs as check
from scripts.export_wave10_phase import open_gzip, read, raw, same_tensor
from pde_wm.wave10.public_arrays import pack, unpack

DEST=ROOT/"results/wave10_archive/signed_replay"
require=reg.require


def geometry_check(steps):
    """Rebuild the state-cost difference on both branches for every decision."""
    import torch
    z,a,b,c,d=steps["field"].chunk(5)
    one=.5*torch.cat([a,c])
    two=.5*torch.cat([b,d])
    zero=z.repeat(2,1)
    actual=one.double()+two.double()-zero.double()
    computed=sum(steps[k].double() for k in ("mid","odd","cross"))
    valid=torch.isfinite(actual)
    require(torch.equal(valid,torch.isfinite(computed)),"Different midpoint mask")
    require(not (steps["mid"]<0).any() and not (steps["odd"]<0).any(),"Negative midpoint energy")
    scale=one.double()+two.double()+zero.double()
    diff=(actual-computed).abs()/scale.clamp_min(1.e-12)
    largest=float(diff[valid].max()) if valid.any() else None
    require(largest is None or largest<=5.e-6,"Midpoint identity mismatch")
    return largest


def validate_trace(series,n,h):
    """Check all steps before reducing them, independently of outcome signs."""
    import torch
    require(set(series)=={2,4},"Missing integration scheme")
    a=series[2]["action"][n:2*n]
    borrowed=a.roll(1,0)
    expected=torch.cat([torch.zeros_like(a),a,-a,borrowed,-borrowed])
    require(list(a.shape)==[n,h,8] and not (a[torch.isfinite(a)].abs()>1.20001).any(),
            "Missing or infeasible commands")
    errors={}
    for ref,s in series.items():
        require(set(s)=={"field","action","cost","effort","cumulative","physical_flag","module",
                         "mid","odd","cross"}|({"readout_flag"} if ref==2 else set()),"Missing trace component")
        for k,v in s.items():
            mult=2 if k in ("mid","odd","cross") else 1 if k=="readout_flag" else 5
            require(list(v.shape)==[n*mult,h]+([8] if k=="action" else []),"Wrong time or sample count")
        require(same_tensor(s["action"],expected),"Changed or reordered command")
        fee=s["effort"].chunk(5)
        require(not torch.count_nonzero(fee[0]) and same_tensor(fee[1],fee[2]) and
                same_tensor(fee[3],fee[4]) and same_tensor(fee[1].roll(1,0),fee[3]) and
                same_tensor(s["effort"],series[2]["effort"]),"Different action charge")
        torch.testing.assert_close(s["effort"],.01*expected.square().mean(-1),
                                   atol=1.e-10,rtol=2.e-6,equal_nan=True)
        require(same_tensor(s["field"]+s["effort"],s["cost"]),"Stage charge mismatch")
        total=torch.zeros(5*n,dtype=s["cost"].dtype)
        for t in range(h):
            total+=s["cost"][:,t]
            require(same_tensor(total,s["cumulative"][:,t]),"Cumulative cost mismatch")
        errors[str(ref)]=geometry_check(s)
    return dict(steps=10*n*h,sign_pairs=4*n*h,permuted_pairs=4*n*h,clock_pairs=5*n*h,
                midpoint_max_relative_error=errors)


def extract(item):
    import torch
    from pde_wm import wave10_signed_replay as s
    from pde_wm.wave10.common import sha,load
    torch.set_num_threads(1)
    c,bank,lock=item
    folder=s.STUDY/"jobs"/c["experiment_id"]
    r=read(folder/"status.json")
    attempt=folder/Path(r["artifact_path"]).name
    require(not (folder/"active").exists() and read(folder/"config.json")==c and
            read(attempt/"run.json")==r and read(attempt/"metrics.json")==r["metrics"],"Inconsistent attempt")
    r["earlier_attempts"]=[read(p/"run.json") for p in sorted(folder.glob("attempt_*")) if p!=attempt]
    check.check_attempts(r,c,lock)
    file=attempt/"trace.pt"
    v=load(file)
    m=r["metrics"]
    env,d=c["env"],c["ds"]
    x,fp,noise=s.inputs(env,d)
    require(v["labels"]==s.TAGS and v["inputs"]==bank==m["bank"]==s.evidence(x,fp,noise,d),
            "Changed measured inputs")
    check.check_calibration(m["source"],env,0)
    check.check_design(m["design"],env,0)
    series=v["series"]
    validation=validate_trace(series,c["n"],c["horizon"])
    cap=100.*s.energy(x).clamp_min(1.).repeat(5,1).reshape(-1,1)
    for section in series.values():
        f=section["field"]
        physical=(~f.isfinite())|(~section["cumulative"].isfinite())|(f>cap)
        require(torch.equal(physical,section["physical_flag"]),"Changed physical alarm")
    require(all(m[k]==value for k,value in s.summary(series,env,d,bank).items()),"Changed public metrics")
    r.update(trace_validation=dict(**validation,trace_sha256=sha(file)),environment=env,
             hypothesis=c["hypothesis"],dataset_seed=d,training_seed=42,evaluation_seed=c["evaluation"],
             checkpoint=c["checkpoint"])
    return raw(pack(r))


def records(folder=DEST):
    from pde_wm.wave10.common import ident
    lock=read(reg.PIN)
    manifest=read(folder/"manifest.json")
    require(manifest["jobs"]==lock["jobs"]==64 and manifest["lock"]==lock,"Wrong replay count or receipt")
    with gzip.open(folder/"preflight.json.gz","rb") as f:
        pre=check.parse(f.read())
    proof=pre.pop("sha256")
    require(proof==manifest["input_certificate"]==ident(pre) and pre["publication"]==lock,
            "Altered input eligibility")
    reg.validate(pre["earlier"],pre["banks"])
    digest=hashlib.sha256()
    with gzip.open(folder/"records.jsonl.gz","rb") as f:
        for cfg,line in zip(reg.tasks(),f,strict=True):
            digest.update(line)
            r=unpack(check.parse(line))
            check.check_attempts(r,cfg,lock)
            require(r["metrics"]["bank"]==pre["banks"][f'{cfg["env"]}_{cfg["ds"]}'],"Different bank")
            yield r
    require(digest.hexdigest()==manifest["sha256"],"Changed record digest")


def export(out,workers):
    from pde_wm import wave10_signed_replay as s
    from pde_wm.wave10.common import ident
    lock=read(reg.PIN)
    plan=list(reg.tasks())
    require(len(plan)==lock["jobs"]==64,"Invalid trial allocation")
    for c in plan:
        folder=s.STUDY/"jobs"/c["experiment_id"]
        require((folder/"status.json").is_file() and not (folder/"active").exists(),"Unfinished assignment")
        with (folder/"status.json").open(encoding="utf-8") as f:
            status=next((line.split('"')[3] for line in f if line.startswith('  "status":')),None)
        require(status=="complete","Open assignment")
    pre=read(s.STUDY/"preflight.json")
    banks=reg.banks()
    require(ident({k:v for k,v in pre.items() if k!="sha256"})==pre["sha256"] and banks==pre["banks"],
            "Changed certificate")
    out.mkdir(exist_ok=True,parents=True)
    with open_gzip(out/"preflight.json.gz") as f:
        f.write(raw(pre))
    jobs=[(c,banks[f'{c["env"]}_{c["ds"]}'],lock) for c in plan]
    h=hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool, open_gzip(out/"records.jsonl.gz") as f:
        for n,line in enumerate(pool.map(extract,jobs),1):
            f.write(line)
            h.update(line)
            if n%8==0:
                print("Verified",n,flush=True)
    payload=dict(jobs=len(plan),lock=lock,input_certificate=pre["sha256"],sha256=h.hexdigest())
    (out/"manifest.json").write_bytes(raw(payload))
    print(payload)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.verify:
        print("Checked",sum(1 for _ in records(a.out)))
    else:
        export(a.out,a.workers)
