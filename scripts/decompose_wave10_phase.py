"""Paired pure-input replay and action-space accounting for the phase experiment.

These are descriptive diagnostics. They do not alter the 32 registered events.
Use --extract only on the simulation host after the corresponding phase ledger
has closed and passed export. All table code operates on public records.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_phase as ph, wave10_parity as parity
from pde_wm.wave10.common import hashes, load, sha, tensor_id
from pde_wm.wave10.forcing import coefficients, feedback
from pde_wm.wave10.load_filter import TAPS, restore_observer
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import complete_mean, estimate
from scripts.export_wave10_phase import read, raw, open_gzip, require, verify
from scripts.summarize_wave10_phase import evaluate
from scripts.verify_wave10_frozen_phase import kernel
from scripts import wave10_stokes_replay as stokes

FOLDER = ROOT/"results/wave10_archive"
FIELDS = ("load","pure_cost","pure","actual_cost","proxy","linear","quadratic","residual_energy",
          "pure_clip","actual_clip")
GROUP = ("split","environment","jet","arm","displacement","rule")
STOKES = tuple(a+"_"+b for a in ("ideal","recorded") for b in ("initial","forced","energy","effort"))
STATS = (*FIELDS,*STOKES,"gain","saving","failure","proxy_change","closure","ideal_error","bound",
         "ideal_stokes","recorded_stokes","command_change","plant_change")


def tags(c):
    indices,_ = parity.layout(c["jet"],c["split"]=="development")
    return [f"g{g}" for g in indices]+[f"lag{d}" for d in parity.LAGS]


def coupling(u, v, r, hess):
    """u is the pure negative command, v the observed one. Return path means."""
    def dot(a,b):
        return ((a@hess)*b).sum(-1).mean(1)
    def rate(a):
        return (a.abs()>=1.2-1.e-5).double().mean((1,2))
    e = v-u
    return torch.stack((dot(r,r),dot(u,u),dot(u,2.*r-u),dot(v,v),dot(v,2.*r-v),
                        2.*dot(e,r-u),dot(e,e),dot(r-u,r-u),rate(u),rate(v)),1)


def apply_taps(windows, diff):
    """Compute proposals from available corrected increments, with full startup."""
    n, length, sensors = diff.shape
    require(length >= TAPS,"Insufficient time periods")
    result = diff.new_zeros(n,length+1,8)
    for k in range(1,TAPS):
        result[:,k] = diff[:,:k].reshape(n,k*sensors)@windows[k].flatten(0,1)
    # Fold temporal weights into sensor-major order and avoid a giant
    # contiguous copy of all six-frame windows for an entire batch.
    w = windows[TAPS].transpose(0,1).reshape(-1,8)
    for a in range(0,n,16):
        segment = diff[a:a+16].unfold(1,TAPS,1)
        result[a:a+16,TAPS:] = segment.flatten(2)@w
    return result


def pure(tag, jet, phase, noise, z, windows, ops):
    if tag.startswith("lag"):
        g = jet+int(tag[3:])
        q = torch.zeros((*phase.shape[:2],8),dtype=torch.double)
        q[:,1:] = phase[:,:-1]@ph.measured_components(g).T@ops["native"]
    else:
        g = int(tag[1:])
        diff = phase[:,:-1]@ph.measured_components(g).T@z.T+noise[:,:-1].diff(dim=1)
        q = apply_taps(windows,diff)
    return feedback(q,"forcing_span",ops)


def exact_record(c, validation, row):
    return dict(experiment_id=c["experiment_id"],trace=validation["trace_sha256"],
                inputs=row["inputs"],state_id=row["source"]["state_id"],
                actions={tag:row["rows"][tag]["action_sha256"] for tag in tags(c)})


def vector(x):
    return [[v if math.isfinite(v) else None for v in row] for row in x.tolist()]


@torch.no_grad()
def extract_one(item):
    torch.set_num_threads(1)
    root, record = item
    c, m = record["configuration"],record["metrics"]
    e,j,n,h = c["env"],c["jet"],c["n"],c["horizon"]
    meta = exact_record(c,record["trace_validation"],m)
    file = root/"geometry"/c["experiment_id"]/Path(record["artifact_path"]).name/"trace.pt"
    require(sha(file)==meta["trace"],"Source trace differs from verified export")
    trace = load(file)
    x,fp,noise,seed = ph.inputs(e,c["ds"],n,h,c["split"])
    require(seed==m["evaluation_seed"] and hashes(dict(initial=x,forcing=fp,noise=noise))==m["inputs"],
            "Path inputs differ from original")
    net, info = restore_observer(e,42,42,"load_filter","forcing","cosine_grid","cpu")
    require(info["state_id"]==meta["state_id"]==ph.FROZEN_IDS[e],"Calibration is not the locked weight")
    pde,maps,design,arms = parity.operators(e,j,2,"cpu",c["split"]=="development")
    require(design==m["design"] and arms==trace["labels"],"Incorrect geometry or ordering")
    ops = {name:maps[name].double() for name in ("H","native","forcing_span","full")}
    z = ph.harmonic_decoder(pde,ph.metadata(e))[0]
    phase = coefficients(fp.double())
    load_values = phase@ops["full"]
    op = stokes.operator(pde,pde.ctrl_curls.numpy(),h)
    terms = stokes.drivers(op,x.numpy(),phase.numpy())
    noise = noise.double()
    model = net.double()
    windows = {k:kernel(model,k) for k in range(1,TAPS+1)}
    values = {}
    error = {"proxy":0.,"lag":0.}
    for tag in tags(c):
        pos = arms.index(tag)
        selected = slice(pos*n,(pos+1)*n)
        y = trace["trace"]["action"][selected]
        require(tensor_id(y)==meta["actions"][tag],"Action identity mismatch")
        u = pure(tag,j,phase,noise,z,windows,ops)
        v = -y.double()
        if tag.startswith("lag"):
            err = float((u-v).abs().max())
            require(err<3.e-6,"Privileged lag action changed")
            error["lag"] = max(error["lag"],err)
        require(u.isfinite().all(),"Nonfinite pure input replay")
        proxy = trace["trace"]["proxy"][selected].double()
        calc = ((v@ops["H"])*(2.*load_values-v)).sum(-1)
        guard = torch.isfinite(proxy)
        require(torch.equal(guard,torch.isfinite(calc)),"Proxy validity differs")
        if guard.any():
            err = float((calc[guard]-proxy[guard]).abs().max())
            require(err<3.e-6,"Changed proxy at one or more time steps")
            error["proxy"] = max(error["proxy"],err)
        work = coupling(u,v,load_values,ops["H"]).numpy()
        extra = [stokes.parts(op,terms,p.numpy()) for p in (u,v)]
        values[tag] = vector(np.column_stack((work,*extra)))
    return dict(**meta,error=error,fields=FIELDS+STOKES,paths=values)


def collect(phase, final):
    manifest = read(phase/"manifest.json")
    require(manifest["jobs"]==(236 if final else 44) and
            manifest["status"]==("complete" if final else "development"),"Expected the closed phase ledger")
    # Consume the integrity-checking iterator in full before opening any trace.
    records = {r["experiment_id"]:r for r in verify(phase,final) if r["configuration"]["kind"]=="parity"}
    require(len(records)==(136 if final else 8),"Incomplete parity coverage")
    return records


def extract(root, phase, out, workers, final):
    records = collect(phase,final)
    out.mkdir(parents=True,exist_ok=False)
    dest = out/"replay.jsonl.gz"
    digest = hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool, open_gzip(dest) as stream:
        for i,row in enumerate(pool.map(extract_one,((root,records[k]) for k in sorted(records))),1):
            line = raw(row)
            digest.update(line)
            stream.write(line)
            if i%8==0:
                print("Verified",i,flush=True)
    manifest = dict(jobs=len(records),final=final,sha256=digest.hexdigest(),source="phase")
    (out/"manifest.json").write_bytes(raw(manifest))
    print(manifest)

def predictions(law):
    lookup = {}
    for rule in ("lag","frozen"):
        with (law/(rule+".csv")).open(encoding="utf-8",newline="") as f:
            for r in csv.DictReader(f):
                if r["horizon"]=="500":
                    key = rule,r["environment"],int(r["jet"]),int(r["displacement"])
                    require(key not in lookup,"Duplicate theoretical prediction")
                    lookup[key] = float(r["saving"])
    require(len(lookup)==152,"Incomplete theoretical predictions")
    return lookup


def check_numbers(values, observed):
    """Independently check the path identities and the Cauchy inequality."""
    require(values.ndim==2 and values.shape==(len(observed),len(FIELDS)),"Path assignment mismatch")
    cols = dict(zip(FIELDS,values.T))
    known = ("load","pure_cost","pure","residual_energy","pure_clip")
    require(all(np.isfinite(cols[k]).all() for k in known),"Missing exogenous component")
    for k in ("load","pure_cost","actual_cost","quadratic","residual_energy","pure_clip","actual_clip"):
        x = cols[k]
        require(np.all(np.isnan(x)|(np.isfinite(x)&(x>=0))),"Negative energy or nonfinite value")
    for k in ("pure_clip","actual_clip"):
        require(np.all(cols[k]<=1.),"Invalid saturation rate")
    for k in ("actual_cost","proxy","linear","quadratic"):
        require(np.array_equal(np.isfinite(cols[k]),np.isfinite(observed)),"Changed outcome coverage")
    np.testing.assert_allclose(cols["proxy"],observed,atol=3.e-6,rtol=0.,equal_nan=True)
    np.testing.assert_allclose(cols["pure"],cols["load"]-cols["residual_energy"],atol=2.e-12,rtol=1.e-11)
    np.testing.assert_allclose(cols["proxy"]-cols["pure"],cols["linear"]-cols["quadratic"],
                               atol=2.e-12,rtol=1.e-11,equal_nan=True)
    rhs = 2.*np.sqrt(cols["quadratic"]*cols["residual_energy"])
    require(np.all((np.abs(cols["linear"])<=rhs+2.e-12)|np.isnan(observed)),"Cauchy inequality violated")
    return cols


def check_stokes(values, effort, parts):
    require(values.shape==(len(effort),len(STOKES)),"Invalid Stokes contributions")
    data = dict(zip(STOKES,values.T))
    require(np.isfinite(values[:,:4]).all(),"Missing Stokes replay on pure inputs")
    for tag in ("ideal","recorded"):
        for key in ("energy","effort"):
            v = data[tag+"_"+key]
            require(np.all(np.isnan(v)|(np.isfinite(v)&(v>=-1.e-11))),"Invalid quadratic term")
        data[tag+"_stokes"] = (data[tag+"_initial"]+data[tag+"_forced"]
                               -data[tag+"_energy"]-data[tag+"_effort"])
    require(np.all(np.isfinite(data["recorded_stokes"])==np.isfinite(parts["proxy"])),
            "Inconsistent action replay coverage")
    np.testing.assert_allclose(data["recorded_effort"],effort,atol=1.e-8,rtol=1.e-5,equal_nan=True)
    return data


def reduce_row(lookup, record, evidence):
    c,m = record["configuration"], record["metrics"]
    for k,v in exact_record(c,record["trace_validation"],m).items():
        require(evidence[k]==v,"Substituted replay or provenance")
    require(evidence["fields"]==list(FIELDS+STOKES) and list(evidence["paths"])==tags(c),"Missing arms or fields")
    require(set(evidence["error"])=={"lag","proxy"} and all(0<=x<3.e-6 for x in evidence["error"].values()),
            "Invalid numerical check")
    outcomes = evaluate(record,500)
    rows = []
    for tag in tags(c):
        j = c["jet"]
        rule = "lag" if tag.startswith("lag") else "frozen"
        d = int(tag[3:]) if rule=="lag" else int(tag[1:])-j
        pred = lookup[rule,c["env"],j,d]
        y = np.asarray(m["rows"][tag]["nominal_saving"],float)
        array = np.asarray(evidence["paths"][tag],float)
        parts = check_numbers(array[:,:len(FIELDS)],y)
        effort = np.array(m["rows"][tag]["by_horizon"]["500"]["action_cost"],float)/500.
        contributions = check_stokes(array[:,len(FIELDS):],effort,parts)
        panel = outcomes[tag]
        if rule=="lag":
            require(np.max(parts["quadratic"])<1.e-10,"Lag command does not match pure input")
        realized = (panel["zero"]-panel["cost"])/500.
        alarms = panel["failure"]|outcomes["zero"]["failure"]
        metrics = dict(**parts,**contributions,gain=panel["gain"],saving=realized,failure=alarms,
                       proxy_change=parts["proxy"]-parts["pure"],closure=realized-parts["proxy"],
                       command_change=contributions["recorded_stokes"]-contributions["ideal_stokes"],
                       plant_change=realized-contributions["recorded_stokes"],ideal_error=parts["pure"]-pred)
        avg = {k:complete_mean(v) for k,v in metrics.items()}
        err = avg["quadratic"]
        avg["bound"] = 2.*math.sqrt(err*avg["residual_energy"])+err if err is not None else None
        rows.append(dict(split=c["split"],environment=c["env"],jet=j,arm=tag,displacement=d,rule=rule,
                         dataset=c["ds"],n=c["n"],prediction=pred,**avg))
    return rows


def summarize(phase,law,out,final):
    records = collect(phase,final)
    manifest = read(out/"manifest.json")
    require(manifest["jobs"]==len(records) and manifest["final"] is final,"Mismatched sample")
    lookup = predictions(law)
    digest = hashlib.sha256()
    rows, seen, errors = [], set(), []
    with gzip.open(out/"replay.jsonl.gz","rb") as f:
        for line in f:
            digest.update(line)
            evidence = json.loads(line)
            key = evidence["experiment_id"]
            require(key not in seen and key in records,"Foreign or repeated evidence")
            seen.add(key)
            errors.append(evidence["error"])
            rows.extend(reduce_row(lookup,records[key],evidence))
    require(seen==set(records) and digest.hexdigest()==manifest["sha256"],"Incomplete or corrupt replay data")
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in GROUP)
        require(row["dataset"] not in groups[key],"Duplicate paired block")
        groups[key][row["dataset"]] = row
    result = []
    for key, blocks in sorted(groups.items()):
        planned = ph.BLOCKS if key[0]=="independent" else (42,202709)
        require(set(blocks)==set(planned),"Unexpected block membership")
        header = dict(zip(GROUP,key),prediction=blocks[planned[0]]["prediction"])
        for metric in STATS:
            vals = [blocks[i][metric] for i in planned]
            report = estimate(vals) if key[0]=="independent" else dict(
                blocks=2,missing_blocks=vals.count(None),mean=complete_mean(vals),ci_low=None,ci_high=None)
            result.append(dict(**header,metric=metric,**{k:report[k] for k in
                               ("blocks","missing_blocks","mean","ci_low","ci_high")}))
    write_csv(out/"by_block.csv",rows)
    write_csv(out/"summary.csv",result)
    validation = dict(jobs=len(records),block_arms=len(rows),arm_paths=sum(r["n"] for r in rows),
                      steps=500*sum(r["n"] for r in rows),max_error={k:max(r[k] for r in errors) for k in errors[0]})
    (out/"validation.json").write_bytes(raw(validation))
    print(validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",type=Path,default=FOLDER/"phase")
    parser.add_argument("--law",type=Path,default=FOLDER/"phase_law")
    parser.add_argument("--raw",type=Path,default=Path("outputs/wave10_phase"))
    parser.add_argument("--out",type=Path,default=FOLDER/"phase_replay")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--extract",action="store_true")
    parser.add_argument("--development-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.extract:
        extract(args.raw,args.phase,args.out,args.workers,not args.development_only)
    else:
        summarize(args.phase,args.law,args.out,not args.development_only)
