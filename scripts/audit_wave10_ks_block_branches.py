"""Independent KS descriptive probes attached to the complete intervention ledger.

Preserve 512 matched policy pairs. Each shared-history comparison averages
all paths inside its assigned block. Probe times are never units of inference.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import audit_wave10_ks_actions as act, audit_wave10_ks_histories as history
from scripts import export_wave10_ks_blocks as release
from scripts.export_wave10_ks_blocks import ex, plan, read, require, open_gzip, raw, ident
from pde_wm.wave10_batch_stats import aggregate,complete_mean,BOOTSTRAP,DEFAULT_SEED
from pde_wm.wave10.study import write_csv

DEST = release.DEST.parent/"ks_block_branches"
DESIGN = tuple(product(ex.MODELS,ex.OBJECTIVES,(-4,-3)))
FACTORS = ("model","loss","power")
DATA = tuple(d for d,t in plan.BLOCKS)


def assignments(folder):
    for d,batch in release.records(folder):
        group = {tuple(v["configuration"]["arm"]):v for v in batch if v["configuration"]["phase"]=="eval"}
        for m,a,q in DESIGN:
            meta = dict(dataset=d,label=dict(plan.BLOCKS)[d],model=m,loss=a,power=q)
            comparing,links = [],[]
            for v in act.BEHAVIOR:
                r = group[m,a,v,q,q]
                z = r["metrics"]
                p = z["proof"]
                source = dict(experiment_id=r["experiment_id"],trace_sha256=r["validation"]["trace_sha256"])
                links.append(source)
                target = dict(pair_id=z["pair_id"],input_id=z["input_id"],observer=p["observer"],checkpoint=p["prior"])
                if comparing:
                    require(target==identity,"Different policy inputs")
                identity = target
                flags = [np.asarray(z[k])>0 for k in ("first_nonfinite","first_physical","first_latent")]
                record = dict(experiment_id=r["experiment_id"],artifact_path=r["artifact_path"],
                              alarms=int(np.logical_or.reduce(flags).sum()),
                              first=complete_mean(z["first_rel_l2"]),history=complete_mean(z["path_rel_l2"]),
                              metrics={k:z[k] for k in ("pair_id","input_id","action_id")})
                comparing.append(record)
            yield meta,dict(**identity,links=links,alarms=[u["alarms"] for u in comparing]),comparing


def collapse(values):
    """Retain means for each fixed history and time. Withhold the summary for any incomplete vector."""
    out = {}
    for i,name in enumerate(act.BEHAVIOR):
        out[name] = [{k:complete_mean(v[i,j]) for k,v in values.items()} for j in range(len(act.TIMES))]
    return out


def process(job):
    import torch
    torch.set_num_threads(1)
    meta,identity,group = job
    d,t,m,a,q = (meta[k] for k in ("dataset","label",*FACTORS))
    x = ex.bank(d)
    model,fit,_ = ex.model_at(d,t,m,q)
    net,obs = ex.restore_observer("ks",d,t,a,"extended")
    require(fit["state_id"]==identity["checkpoint"] and obs["state_id"]==identity["observer"],"Policy changed")
    entries = []
    for r in group:
        folder = ex.STUDY/"jobs"/r["experiment_id"]/Path(r["artifact_path"]).name
        entries.append((folder/"trace.pt",r))
    links,probes,num,scale = act.replay(model,net,x,entries)
    require(links==identity["links"],"Incorrect source trace")
    valid = np.logical_and.reduce([np.isfinite(v) for v in probes.values()])
    # Use a common completeness mask across metrics. Never impute a missing probe or report a survivor mean.
    work = {k:np.where(valid,v,0.) for k,v in probes.items()}
    roundoff = {}
    stats = {k:np.where(valid,v,np.nan) for k,v in act.paired(work,roundoff).items()}
    bad = int((~valid).sum())
    errors = {}
    missing = int((~np.isfinite(num)).sum()+(~np.isfinite(scale)).sum())
    if not missing:
        cells = history.reduce_paths(history.decompose(num,scale))
        errors = {name:{k:complete_mean(v) for k,v in part.items()} for name,part in cells.items()}
    return raw(dict(meta=meta,identity=identity,errors=errors,missing_history_values=missing,
                    missing_probes=bad,probes=collapse(stats),roundoff=roundoff))


def extract(folder,out,workers):
    # Validate the entire upstream release before dispatch.
    assigned = list(assignments(folder))
    require(len(assigned)==512,"Missing pairs")
    out.mkdir(parents=True,exist_ok=False)
    digest = hashlib.sha256()
    with ProcessPoolExecutor(workers) as pool,open_gzip(out/"branches.jsonl.gz") as f:
        for j,line in enumerate(pool.map(process,assigned),1):
            digest.update(line)
            f.write(line)
            if j%8==0:
                print("Replayed pairs",j,flush=True)
    info = dict(sha256=digest.hexdigest(),inputs=ident(read(folder/"manifest.json")),
                jobs=0,pairs=len(assigned),times=act.TIMES,n=ex.N)
    (out/"manifest.json").write_bytes(raw(info))


def tables(doc,r):
    meta,identity,group = doc
    require(meta==r["meta"] and identity==r["identity"],"History or policy changed")
    require(set(r["probes"])==set(act.BEHAVIOR) and all(len(v)==len(act.TIMES) for v in r["probes"].values())
            and r["probes"]["whole"][0]==r["probes"]["carry"][0],"Probe identity")
    estimates = []
    for start,stop in history.WINDOWS:
        label = f"{start}-{stop}"
        if not r["missing_history_values"]:
            x = r["errors"][label]
            history.verify({k:np.asarray(v) for k,v in x.items()})
            if start==0:
                for j,tag in enumerate(act.BEHAVIOR):
                    key = "first" if stop==1 else "history"
                    require(np.isclose(x["rel_"+tag],group[j][key],atol=3.e-7,rtol=1.e-5),"Upstream field error")
        else:
            require(not r["errors"],"Incomplete history used")
            template = history.decompose(np.zeros((2,2,1,1)),np.ones((2,1,1)))
            x = dict.fromkeys(template)
        estimates.append(dict(**meta,start=start,stop=stop,**x))
    decisions = []
    for behavior,(segment,times) in product((*act.BEHAVIOR,"both"),act.SEGMENTS.items()):
        names = act.BEHAVIOR if behavior=="both" else (behavior,)
        cells = [r["probes"][name][act.TIMES.index(t)] for name in names for t in times]
        stats = {k:complete_mean([v[k] for v in cells]) for k in cells[0]}
        if not r["missing_probes"]:
            require(all(x is not None for x in stats.values()) and
                    np.isclose(stats["save_six"],stats["mean_regret_whole"]-stats["mean_regret_carry"]) and
                    np.isclose(stats["delta_error"],stats["delta_assimilation"]+stats["delta_cross"])
                    and 0.<=stats["worse_better"]<=min(stats["worse_estimate"],stats["prefer_c"])<=1.,
                    "Bad summary of physical comparisons")
        decisions.append(dict(**meta,history=behavior,segment=segment,**stats))
    return estimates,decisions


def summarize(folder,out):
    desc = read(out/"manifest.json")
    require(desc["pairs"]==512 and desc["jobs"]==0 and desc["n"]==ex.N and desc["times"]==list(act.TIMES)
            and desc["inputs"]==ident(read(folder/"manifest.json")),"Unknown comparison")
    digest = hashlib.sha256()
    history_rows,branches = [],[]
    bad,rejected,alarms = 0,0,0
    audit = dict(rechecked=0,max_abs=0.,max_scaled=0.)
    with gzip.open(out/"branches.jsonl.gz","rb") as f:
        for doc,line in zip(assignments(folder),f,strict=True):
            digest.update(line)
            r = json.loads(line)
            estimate,decisions = tables(doc,r)
            history_rows.extend(estimate)
            branches.extend(decisions)
            a = r["roundoff"]
            require(0<=a["rechecked"]<=4*ex.N*len(act.TIMES) and 0<=a["max_scaled"]<=32*np.finfo(float).eps
                    and np.isfinite(a["max_abs"]) and a["max_abs"]>=0,"Invalid rounding record")
            audit["rechecked"] += a["rechecked"]
            for k in ("max_abs","max_scaled"):
                audit[k] = max(audit[k],a[k])
            bad += r["missing_probes"]
            rejected += int(r["missing_history_values"]>0)
            alarms += sum(r["identity"]["alarms"])
    require(digest.hexdigest()==desc["sha256"] and len(history_rows)==2560 and len(branches)==7680,
            "Incomplete independent KS comparison")
    for name,cells,extra in (("histories",history_rows,("start","stop")),("actions",branches,("history","segment"))):
        labels = (*FACTORS,*extra)
        metrics = list(cells[0])[2+len(labels):]
        summary = aggregate(cells,labels,DATA,metrics)
        write_csv(out/(name+"_blocks.csv"),cells)
        write_csv(out/(name+".csv"),summary)
    info = dict(pairs=512,blocks=32,steps=512*2*ex.N*ex.H,probes=512*2*ex.N*len(act.TIMES),
                roundoff=audit,alarms=alarms,missing_probes=bad,incomplete_history_pairs=rejected,B=BOOTSTRAP,seed=DEFAULT_SEED)
    (out/"validation.json").write_bytes(raw(info))
    print(info)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,default=release.DEST)
    p.add_argument("--out",type=Path,default=DEST)
    p.add_argument("--extract",action="store_true")
    p.add_argument("--workers",type=int,default=16)
    args = p.parse_args()
    if args.extract:
        extract(args.upstream,args.out,args.workers)
    else:
        summarize(args.upstream,args.out)
