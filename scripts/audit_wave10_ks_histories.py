"""Cross two causal KS estimators with both recorded closed-loop histories.

This is an exploratory reanalysis. It consumes existing paths and does not
evaluate any new control policy. Cache only signed summaries of paired paths.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import export_wave10_kernel as ex
from scripts import run_wave10_kernel as plan
from scripts.export_wave10_phase import open_gzip, raw, read, require

DEST = ROOT/"results/wave10_archive/ks_histories"
WINDOWS = ((0,1),(1,20),(20,100),(100,500),(0,500))


def decompose(numerator, scale):
    """n[estimator, behavior, path, time] in spatial RMS. d[behavior, path, time]."""
    n,d = np.asarray(numerator, float), np.asarray(scale, float)
    require(n.shape[:2] == (2,2) and n.ndim == 4 and n.shape[1:] == d.shape and
            np.isfinite(n).all() and np.isfinite(d).all() and (n >= 0).all() and (d > 0).all(),
            "No complete paired error grid")
    b = 1./d
    ratio = n*b
    direct = ratio[1]-ratio[0]
    out = {}
    for k,suffix in enumerate(("whole","carry")):
        out["scale_"+suffix] = d[k]
        out["rel_"+suffix] = ratio[k,k]
        out["abs_"+suffix] = n[k,k]
        out["rel_swap_on_"+suffix] = direct[k]
        out["abs_swap_on_"+suffix] = n[1,k]-n[0,k]
    out["delta_relative"] = ratio[1,1]-ratio[0,0]
    out["delta_absolute"] = n[1,1]-n[0,0]
    out["estimator"] = direct.mean(0)
    out["history_numerator"] = .5*(n[:,1]-n[:,0]).mean(0)*(b[0]+b[1])
    out["history_denominator"] = .5*(n[:,1]+n[:,0]).mean(0)*(b[1]-b[0])
    out["abs_estimator"] = (n[1]-n[0]).mean(0)
    out["abs_history"] = (n[:,1]-n[:,0]).mean(0)
    verify(out)
    return out


def verify(v):
    def same(a,b):
        require(np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a,b,atol=1.e-12,rtol=1.e-11),
                "Invalid signed decomposition")
    same(v["delta_relative"],v["estimator"]+v["history_numerator"]+v["history_denominator"])
    same(v["delta_absolute"],v["abs_estimator"]+v["abs_history"])
    same(v["delta_relative"],v["rel_carry"]-v["rel_whole"])
    same(v["delta_absolute"],v["abs_carry"]-v["abs_whole"])
    same(v["estimator"],.5*(v["rel_swap_on_whole"]+v["rel_swap_on_carry"]))
    same(v["abs_estimator"],.5*(v["abs_swap_on_whole"]+v["abs_swap_on_carry"]))


def reduce_paths(values):
    rows = {}
    for start,stop in WINDOWS:
        cell = {k:v[:,start:stop].mean(1) for k,v in values.items()}
        verify(cell)
        rows[f"{start}-{stop}"] = {k:v.tolist() for k,v in cell.items()}
    return rows


def on_history(model, net, x, trace, behavior, probe=None):
    """Hold the actual executed action fixed for all causal estimators on this tape."""
    import torch
    from pde_wm.wave10 import bank, common, experiment
    from pde_wm.wave10.filters import FrozenFilter
    from pde_wm.wave10.observer import Causal
    from pde_wm.wave10_kernel import same,readout_inverse
    pde = common.environment(x["meta"])
    causal,base = Causal(net),FrozenFilter(model)
    w = net.direction
    inverse = readout_inverse(w).float()
    field = x["initial"]
    dim = field[0].numel()
    previous = field.new_zeros(len(field), pde.action_dim)
    numerator,scale = [],[]
    for k in range(x["horizon"]):
        y,mask = experiment.observation(pde,field,x,k)
        same(y,trace["y"][:,k])
        z,readout = causal.update(k,y,mask,previous)
        b,_ = base.update(k,y,mask,previous)
        carry = b + (readout-b @ w) @ inverse
        base.z = carry
        same((z,carry)[behavior],trace["posterior"][:,k])
        if probe is not None:
            probe(k, pde, model, field, z, carry, previous, trace, behavior)
        errors = [model.decode(v)-field for v in (z,carry)]
        same(experiment._l2(model.decode((z,carry)[behavior]),field),trace["rel_l2"][:,k])
        num = torch.stack([a.double().flatten(1).norm(dim=1) for a in errors])
        den = field.double().flatten(1).norm(dim=1).clamp_min(1.e-6)
        numerator.append(num / np.sqrt(dim))
        scale.append(den / np.sqrt(dim))
        previous = trace["action"][:,k].contiguous()
        field = bank.step(pde,field,previous,None,x["param"])
        same(bank.energy(field),trace["field"][:,k])
    return torch.stack(numerator,-1).numpy(),torch.stack(scale,-1).numpy()


def extract_pair(c):
    import torch
    from pde_wm import wave10_kernel as k
    from pde_wm.wave10.common import sha
    torch.set_num_threads(1)
    x = k.case("ks",c["ds"],"stationary",n=64,horizon=500)
    model,net,info = k.restore_pair(c,x)
    paths,links = [],[]
    with torch.no_grad():
        for i,ref in enumerate(c["parents"]):
            rec,folder = ex.status(k.ROOT/"jobs"/ref["experiment_id"],ref,original=True)
            path = folder/"trace.pt"
            obj = k.load(path)
            require(obj["input_id"] == x["input_id"] and obj["pair_id"]==x["pair_id"],"Inputs differ")
            trace = obj["trace"]
            require(k.tensor_id(trace["action"])==rec["metrics"]["action_sha256"],"Changed actions")
            paths.append(on_history(model,net,x,trace,i))
            links.append(dict(experiment_id=ref["experiment_id"],trace_sha256=sha(path)))
    n = np.stack([a for a,b in paths],axis=1)
    d = np.stack([b for a,b in paths])
    require(np.array_equal(n[:,0,:,0],n[:,1,:,0]) and np.array_equal(d[0,:,0],d[1,:,0]),
            "The two histories must have the same first state and estimate")
    values = decompose(n,d)
    return raw(dict(links=links,pair_id=x["pair_id"],checkpoint=info["checkpoint_state"],
                    observer=info["observer"]["state_id"],paths=reduce_paths(values)))


def extract(dest,workers):
    dest.mkdir(exist_ok=False,parents=True)
    h = hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool,open_gzip(dest/"histories.jsonl.gz") as out:
        for j,line in enumerate(pool.map(extract_pair,plan.tasks("zero")),1):
            out.write(line)
            h.update(line)
            if j % 4 == 0:
                print("Replayed",j,flush=True)
    require(j==48,"Unexpected parent grid")
    (dest/"manifest.json").write_bytes(raw(dict(pairs=j,paths_per_pair=64,horizon=500,sha256=h.hexdigest())))


def collect(folder,kernel):
    endpoints = {}
    for r in ex.records(kernel):
        for v in r.get("endpoints",[]):
            endpoints[v["experiment_id"]] = v
    require(len(endpoints)==96,"Missing KS endpoints")
    h = hashlib.sha256()
    groups = {}
    with gzip.open(folder/"histories.jsonl.gz","rb") as f:
        for c,line in zip(plan.tasks("zero"),f,strict=True):
            h.update(line)
            row = json.loads(line)
            require(set(row["paths"])=={f"{i}-{j}" for i,j in WINDOWS},"Wrong windows")
            full = row["paths"]["0-500"]
            for name,ref,key in zip(("whole","carry"),row["links"],c["parents"],strict=True):
                v = endpoints.pop(key["experiment_id"])
                m = v["metrics"]
                require(v["experiment_id"] == ref["experiment_id"] and v["treatment"] == name and
                        v["validation"]["trace_sha256"] == ref["trace_sha256"] and
                        row["pair_id"]==m["pair_id"] and row["checkpoint"]==m["checkpoint_state"] and
                        row["observer"]==m["observer"]["state_id"],"Changed source path or model")
                require(np.allclose(full["rel_"+name],v["paths"]["field_error"],atol=3.e-7,rtol=3.e-7),
                        "On-policy relative error mismatch")
            for window,values in row["paths"].items():
                a = {k:np.asarray(v,dtype=float) for k,v in values.items()}
                require(all(v.shape==(64,) and np.isfinite(v).all() for v in a.values()),"Incomplete paths")
                verify(a)
                if window=="0-1":
                    require(all(np.all(a[k]==0.) for k in ("abs_history","history_numerator","history_denominator")),
                            "Nonzero initial history difference")
                groups[c["method"],c["objective"],window,c["ds"],c["observer_seed"]] = a
    require(not endpoints and read(folder/"manifest.json")==
            dict(pairs=48,paths_per_pair=64,horizon=500,sha256=h.hexdigest()),"Changed replay")
    return groups


def run(folder,kernel,out,B):
    from scripts.summarize_wave10_kernel import write,MODELS,LOSSES,DATA,SEEDS,Intervals
    from itertools import product
    groups = collect(folder,kernel)
    ci = Intervals(B)
    by_seed,results = [],[]
    for m,l,(lo,hi) in product(MODELS,LOSSES,WINDOWS):
        label = dict(model=m,loss=l,start=lo,stop=hi)
        batch = []
        for d,t in product(DATA,SEEDS):
            v = groups[m,l,f"{lo}-{hi}",d,t]
            by_seed.append(dict(**label,dataset=d,seed=t,**{k:float(x.mean()) for k,x in v.items()}))
            batch.append(v)
        stats = {k:np.stack([r[k] for r in batch]).reshape(2,3,64) for k in v}
        row = dict(label)
        ci.add(row,stats)
        results.append(row)
    ci.finish()
    out.mkdir(parents=True,exist_ok=True)
    write(out/"groups.csv",results)
    write(out/"by_seed.csv",by_seed)
    checks = dict(pairs=48,policies=96,periods=96*64*500,estimator_updates=2*96*64*500,
                  groups=len(results),seed_rows=len(by_seed),B=B,windows=WINDOWS)
    (out/"validation.json").write_bytes(raw(checks))
    print(checks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder",type=Path,default=DEST)
    ap.add_argument("--kernel",type=Path,default=ex.DEST)
    ap.add_argument("--out",type=Path,default=DEST)
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--bootstrap",type=int,default=20000)
    ap.add_argument("--extract",action="store_true")
    a = ap.parse_args()
    if a.extract:
        extract(a.out,a.workers)
    else:
        run(a.folder,a.kernel,a.out,a.bootstrap)
