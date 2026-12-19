"""Compare alternative MPC decisions at identical KS states, histories and warm starts.

Only short diagnostic action branches from existing policies are created.
No training result or closed-loop assignment is added to a registered study.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
from itertools import product

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import audit_wave10_ks_histories as histories
from scripts import export_wave10_kernel as ex, run_wave10_kernel as plan
from scripts.export_wave10_phase import raw, require, open_gzip, read

DEST = ROOT/"results/wave10_archive/ks_actions"
TIMES = (0,1,10,19,20,49,50,99,100,199,249,399,499)
SEGMENTS = {"initial":(0,), "early":(1,10,19), "middle":(20,49,50,99), "late":(100,199,249,399,499),
            "after_initial":TIMES[1:]}
BEHAVIOR = ("whole","carry")


def check_expansion(estimate,truth,base,error,power,cross,square,roundoff=None):
    """Verify the floating expansion, checking ill-conditioned sites term by term."""
    from fractions import Fraction
    expanded = power+cross+square
    require(np.isfinite(expanded).all() and np.isfinite(error).all(),"Nonfinite contrast")
    bad = ~np.isclose(error,expanded,rtol=1.e-9,atol=1.e-10)
    if roundoff is not None:
        roundoff.setdefault("rechecked",0)
        roundoff.setdefault("max_abs",0.)
        roundoff.setdefault("max_scaled",0.)
    for i in np.flatnonzero(bad):
        # Use the exact binary inputs to the contrast computation, never rounded text.
        y,t,b = (Fraction.from_float(float(a.flat[i])) for a in (estimate,truth,base))
        m,d = b-t,y-b
        terms = ((y-t)**2,m**2,2*m*d,d**2)
        require(terms[0]==sum(terms[1:]),"Exact contrast decomposition failed")
        for raw,exact in zip((error,power,cross,square),terms):
            target = float(exact)
            require(np.isfinite(target) and
                    abs(float(raw.flat[i])-target)<=8*abs(np.spacing(target)),
                    "Corrupt contrast term")
        diff = abs(float(error.flat[i])-float(expanded.flat[i]))
        scaled = diff/max(1.,float((abs(m)+abs(d))**2))
        require(scaled<=32*np.finfo(float).eps,"Contrast decomposition failed")
        if roundoff is not None:
            roundoff["rechecked"] += 1
            roundoff["max_abs"] = max(roundoff["max_abs"],diff)
            roundoff["max_scaled"] = max(roundoff["max_scaled"],scaled)


def paired(v,roundoff=None):
    """All raw plan costs are means over the indicated horizon, in physical units."""
    true = v["true_w"]-v["true_c"]
    w = v["whole_w"]-v["whole_c"]
    c = v["carry_w"]-v["carry_c"]
    base = v["projection_w"]-v["projection_c"]
    change = v["rmse_c"]-v["rmse_w"]
    immediate = v["first_w"]-v["first_c"]
    fw,fc = w-base,c-base
    model = base-true
    power = model**2
    e1,e2 = (w-true)**2,(c-true)**2
    for value,e,correction in ((w,e1,fw),(c,e2,fc)):
        check_expansion(value,true,base,e,power,2*model*correction,correction**2,roundoff)
    return dict(save_one=immediate, save_six=true, delta_rmse=change,
                change_in_action=v["diff_action"], change_in_gradient_sq=v["gradient_c"]-v["gradient_w"],
                prefer_c=(true>0).astype(float), tied=(true==0).astype(float),
                disagree=((w<0)&(c>0)).astype(float), worse_estimate=(change>0).astype(float),
                worse_better=((true>0)&(change>0)).astype(float), agreement_delta=((c*true>0).astype(float)-
                                                                                  (w*true>0).astype(float)),
                mean_regret_whole=np.maximum(true,0.),mean_regret_carry=np.maximum(-true,0.),
                true_delta=true, estimated_whole=w, estimated_carry=c, estimated_projection=base,
                model_power=power, whole_error=e1, carry_error=e2, delta_error=e2-e1,
                delta_assimilation=fc**2-fw**2,delta_cross=2*model*(fc-fw))


class Probe:
    def __init__(self):
        self.rows = {}

    def __call__(self, k, pde, model, field, whole, carry, previous, trace, behavior):
        if k not in TIMES:
            return
        import torch
        from pde_wm.wave10.planning import optimize,shifted,true_rollout,latent_cost
        from pde_wm.wave10_kernel import same
        warm = torch.zeros_like(trace["plan"][:,0]).contiguous() if not k else shifted(
            trace["plan"][:,k-1].contiguous())
        # Both optimizers see the same warm plan and the same previous physical control.
        plans = [optimize(model,z,previous,warm=warm.clone(),steps=6,length=6)[0] for z in (whole,carry)]
        same(plans[behavior],trace["plan"][:,k])
        physical = [true_rollout(pde,field,a,None,None)[0] for a in plans]
        same(physical[behavior][:,0],trace["cost"][:,k])
        zstar = model.encode_privileged(field)
        def grad(fn):
            with torch.enable_grad():
                x = warm.detach().clone().requires_grad_(True)
                return torch.autograd.grad(fn(x).sum(),x)[0].flatten(1).double()
        genuine = grad(lambda x:true_rollout(pde,field,x,None,None)[0].mean(1))
        stats = dict(diff_action=(plans[0][:,0]-plans[1][:,0]).double().norm(dim=-1))
        for suffix,z in zip(("w","c"),(whole,carry)):
            # Match the stored float32 residual before accumulating its norm in double precision.
            residual = (model.decode(z)-field).double().flatten(1)
            stats["rmse_"+suffix] = residual.norm(dim=1)/np.sqrt(residual.shape[1])
            stats["gradient_"+suffix] = (grad(lambda x:latent_cost(model,z,x)[0])-genuine).square().sum(1)
        for suffix,a,cost in zip(("w","c"),plans,physical):
            stats["first_"+suffix] = cost[:,0]
            stats["true_"+suffix] = cost.double().mean(1)
            for name,z in zip(("whole","carry","projection"),(whole,carry,zstar)):
                stats[name+"_"+suffix] = latent_cost(model,z,a)[0]
        self.rows[k] = {k0:v.double().numpy() for k0,v in stats.items()}

    def array(self):
        require(tuple(self.rows)==TIMES,"Missing probe time")
        return {k:np.stack([row[k] for row in self.rows.values()]) for k in self.rows[0]}


def replay(model, net, x, entries):
    import torch
    from pde_wm.wave10 import common as cm
    require(x["forcing"] is None and x["param"] is None and x["horizon"]==500, "Stationary ID only")
    n = x["n"]
    times, tapes, links = [],[],[]
    with torch.no_grad():
        for i,(path,rec) in enumerate(entries):
            obj = cm.load(path)
            trace,m = obj["trace"],rec["metrics"]
            require(obj["input_id"]==x["input_id"]==m["input_id"] and
                    obj["pair_id"]==x["pair_id"]==m["pair_id"], "Changed history")
            require(m.get("action_sha256",m.get("action_id"))==cm.tensor_id(trace["action"]),
                    "Changed action")
            probe = Probe()
            tapes.append(histories.on_history(model,net,x,trace,i,probe=probe))
            raw_table = probe.array()
            times.append(raw_table)
            for j,suffix in enumerate(("w","c")):
                require(np.allclose(tapes[i][0][j][:,TIMES].T,raw_table["rmse_"+suffix],atol=1.e-11,rtol=1.e-11,equal_nan=True),
                        "Changed field error")
            links.append(dict(experiment_id=rec["experiment_id"],trace_sha256=cm.sha(path)))
    require(len(times)==2, "Two policies required")
    exact = {k:np.stack([a[k] for a in times]) for k in times[0]}
    require(all(v.shape==(2,len(TIMES),n) and np.array_equal(v[0,0],v[1,0],equal_nan=True)
                for v in exact.values()),"Different first frames")
    numerator = np.stack([a for a,b in tapes],1)
    scales = np.stack([b for a,b in tapes])
    return links,exact,numerator,scales


def extract_pair(c):
    import torch
    from pde_wm import wave10_kernel as k
    torch.set_num_threads(1)
    x = k.case("ks",c["ds"],"stationary",n=64,horizon=500)
    model,net,info = k.restore_pair(c,x)
    sources = []
    for ref in c["parents"]:
        rec,folder = ex.status(k.ROOT/"jobs"/ref["experiment_id"],ref,original=True)
        sources.append((folder/"trace.pt",rec))
    links,values,num,scale = replay(model,net,x,sources)
    require(all(np.isfinite(v).all() for v in values.values()),"Incomplete branch, disclose before analysis")
    return raw(dict(links=links, pair_id=x["pair_id"], observer=info["observer"]["state_id"],
                    checkpoint=info["checkpoint_state"], histories=histories.reduce_paths(histories.decompose(num,scale)),
                    times=TIMES, probes={key:v.tolist() for key,v in values.items()}))


def extract(out,workers):
    out.mkdir(parents=True,exist_ok=False)
    digest = hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool,open_gzip(out/"branches.jsonl.gz") as f:
        for j,line in enumerate(pool.map(extract_pair,plan.tasks("zero")),1):
            digest.update(line)
            f.write(line)
            if j%4==0:
                print("Decision pairs",j,flush=True)
    require(j==48,"Incomplete sample")
    (out/"manifest.json").write_bytes(raw(dict(jobs=0,pairs=j,sha256=digest.hexdigest(),
                                              times=TIMES,states=j*2*64*len(TIMES))))


def collect(folder, refs):
    from scripts.summarize_wave10_kernel import SHAPE
    expected = read(folder/"manifest.json")
    require(expected["jobs"]==0 and expected["pairs"]==48 and expected["states"]==79872
            and tuple(expected["times"])==TIMES,"Changed count")
    digest = hashlib.sha256()
    data = {}
    with gzip.open(folder/"branches.jsonl.gz","rb") as f, gzip.open(refs/"histories.jsonl.gz","rb") as h:
        for c,line,parent in zip(plan.tasks("zero"),f,h,strict=True):
            digest.update(line)
            v,source = json.loads(line),json.loads(parent)
            require(v["links"] == source["links"] and v["histories"] == source["paths"] and
                    all(v[k]==source[k] for k in ("pair_id","checkpoint","observer")) and
                    tuple(v["times"])==TIMES, "Different behavioral record")
            a = {k:np.asarray(x,dtype=float) for k,x in v["probes"].items()}
            for x in a.values():
                require(x.shape==(2,len(TIMES),SHAPE[-1]) and np.isfinite(x).all() and
                        np.array_equal(x[0,0],x[1,0]),"Incomplete probes")
            key = (c["method"],c["objective"],c["ds"],c["observer_seed"])
            require(key not in data,"Duplicate path")
            data[key] = paired(a)
    require(digest.hexdigest()==expected["sha256"],"Changed probe digest")
    return data


def reduce(values,segment,hist):
    times = [TIMES.index(t) for t in segment]
    sl = slice(None) if hist=="both" else slice(BEHAVIOR.index(hist), BEHAVIOR.index(hist)+1)
    return {k:v[sl][:,times].mean((0,1)) for k,v in values.items()}


def run(folder,refs,kernel,out,B):
    from scripts.summarize_wave10_kernel import write,Intervals,MODELS,LOSSES,DATA,SEEDS,SHAPE
    histories.collect(refs,kernel)
    data = collect(folder,refs)
    ci = Intervals(B)
    arms,by_seed = [],[]
    fields = ("save_one","save_six","delta_rmse","prefer_c","worse_better","change_in_gradient_sq",
              "delta_error","delta_assimilation","delta_cross","agreement_delta")
    for model,loss,hist,(segment,times) in product(MODELS,LOSSES,(*BEHAVIOR,"both"),SEGMENTS.items()):
        label = dict(model=model,loss=loss,history=hist,segment=segment)
        pieces = []
        for d,t in product(DATA,SEEDS):
            stats = reduce(data[model,loss,d,t],times,hist)
            pieces.append(stats)
            by_seed.append(dict(**label,dataset=d,seed=t,**{k:float(v.mean()) for k,v in stats.items()}))
        row = dict(label)
        arrays = {k:np.stack([cell[k] for cell in pieces]).reshape(SHAPE) for k in pieces[0]}
        for name,array in arrays.items():
            row[name] = float(array.mean())
        ci.add(row,{k:arrays[k] for k in fields})
        arms.append(row)
    ci.finish()
    out.mkdir(parents=True,exist_ok=True)
    write(out/"groups.csv",arms)
    write(out/"by_seed.csv",by_seed)
    info = dict(groups=len(arms),by_seed=len(by_seed),histories=96,probes=79872,plans=159744,
                periods=958464,initial_pairs=3072,B=B)
    (out/"validation.json").write_bytes(raw(info))
    print(info)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract",action="store_true")
    p.add_argument("--folder",type=Path,default=DEST)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--refs",type=Path,default=histories.DEST)
    p.add_argument("--kernel",type=Path,default=ex.DEST)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--bootstrap",type=int,default=20000)
    args = p.parse_args()
    if args.extract:
        extract(args.out,args.workers)
        require((args.out/"manifest.json").is_file(),"Missing branch manifest")
    else:
        run(args.folder,args.refs,args.kernel,args.out,args.bootstrap)
