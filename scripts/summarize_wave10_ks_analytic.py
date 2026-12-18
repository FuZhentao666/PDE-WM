"""Analytic KS controls and matched learned feedback. Resample only whole datasets."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import export_wave10_ks_analytic as release
from scripts.export_wave10_phase import require,raw
from pde_wm.wave10.records import read_records,timed_flag
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import BOOTSTRAP,DEFAULT_SEED,path_metrics,paired_metrics,complete_mean,aggregate

LEARNED = ("fir","direct","state","contrast")
FIXED = (*release.a.ARMS,"fir")
ALL = (*release.a.ARMS,*LEARNED)
NAMES = {k+"_extended_0.5_history":k for k in LEARNED}
HORIZONS = (20,50,100,200,500)


def comparisons():
    for x in ALL[1:]:
        yield x,"zero"
    for x in ALL[2:]:
        yield x,"static"
    for a,b in product(release.a.ARMS[2:],LEARNED):
        yield a,b
    for x in ("interpolate","shuffled","lqr","tracking"):
        yield "fourier",x
    yield "tracking","lqr"


def development(results):
    controls = defaultdict(dict)
    for r in read_records(results,{"dev_ks"}):
        c,m = r["configuration"],r["metrics"]
        if (c["kind"],c.get("device"),c.get("horizon"),c.get("n"),c.get("match_cpu"))!=("panel","cpu",500,64,True):
            continue
        d = c["ds"]
        for name,x in m["rows"].items():
            if name in NAMES:
                group = controls[d]
                tag = NAMES[name],c["seed"]
                require(tag not in group,"Duplicate development arm")
                group[tag] = x
    require(set(controls)=={42,202709},"Missing development group")
    for d,rows in controls.items():
        wanted = {("fir",42),*product(LEARNED[1:],(101,102,103))}
        require(set(rows)==wanted,"Wrong baseline panel")
        yield d,rows,None


def independent(folder):
    from scripts.export_wave10_ks_blocks import records
    for d,batch in records(folder):
        r, = [s for s in batch if s["configuration"]["phase"]=="feedback"]
        b, = [s["metrics"] for s in batch if s["configuration"]["phase"]=="draw"]
        t = r["configuration"]["label"]
        rows = r["metrics"]["rows"]
        yield d,{(k,42 if k=="fir" else t):rows[name] for name,k in NAMES.items()},b


def score(m,h,zero):
    row = m["by_horizon"][str(h)]
    ref = zero["by_horizon"][str(h)]
    require(all(m[k]==zero[k] for k in ("n","pair_id","input_id","pde_dt","period","pde_substeps","horizon","evaluation_seed"))
            and ref["raw_cost"]==row["zero_cost"]==ref["zero_cost"],"Unpaired comparator")
    flags = {k:timed_flag(m["first_"+k],h) if m["first_"+k] is not None else None
             for k in ("physical","latent","nonfinite")}
    require(row["physical_failures"]==int(flags["physical"].sum()) and
            row["latent_failures"]==(int(flags["latent"].sum()) if flags["latent"] is not None else None),
            "Changed alarm or risk set")
    entry = path_metrics(row["raw_cost"],row["zero_cost"],state=row["state_cost"],effort=row["action_cost"],
                         physical=flags["physical"],latent=flags["latent"],numerical=flags["nonfinite"])
    entry["metrics"].update(negative=float((entry["gain"]<0).mean()) if entry["metrics"]["gain"] is not None else None,
                            mean_action_norm=m.get("action_norm") if h==500 else None)
    return entry


def compose(values):
    return {k:complete_mean([x[k] for x in values]) for k in values[0]}


def density(d,m,n):
    result = dict(dataset=d,effective_rank=m["effective_rank"])
    for name in ("energy","low_frequency_fraction","train","test","validation","any_training_snapshot"):
        x = np.asarray(m[name])
        require(x.shape==(n,) and np.isfinite(x).all() and (x>=0).all(),"Incomplete distance")
        result[name] = float(x.mean())
        result[name+"_min"] = float(x.min())
        result[name+"_median"] = float(np.median(x))
        result[name+"_max"] = float(x.max())
    return result


def windows(policies):
    """Equal-weight per-step costs within disjoint intervals of the original trajectory."""
    groups = defaultdict(dict)
    for row in policies:
        k = row["split"],row["dataset"],row["arm"]
        require(row["horizon"] not in groups[k],"Overlapping prefix")
        groups[k][row["horizon"]] = row
    for (split,d,a),table in groups.items():
        require(sorted(table)==list(HORIZONS),"Missing prefix")
        last = dict(cost=0.,state=0.,effort=0.)
        start = 0
        for h in HORIZONS:
            def rate(key):
                u,v = table[h][key],last[key]
                return None if u is None or v is None else (u-v)/(h-start)
            yield dict(split=split,dataset=d,arm=a,start=start,stop=h,
                       cost=rate("cost"),state=rate("state"),effort=rate("effort"))
            last,start = table[h],h


def run(results,folder,out,dev):
    trials = {r["dataset_seed"]:r for r in release.records(folder,dev)}
    out.mkdir(exist_ok=True,parents=True)
    regimes = [("development",development(results))]
    if not dev:
        regimes.append(("independent",independent(results/"wave10_archive/ks_blocks")))
    summary = {}
    aggregates = defaultdict(list)
    policies,changes,starts,by_fit,segments = [],[],[],[],[]
    for split,iterator in regimes:
        assigned = [c["ds"] for c in release.run.tasks(split)]
        for d,learned,prior in iterator:
            trial = trials.pop(d)
            data = trial["metrics"]
            inputs = data["diversity"]
            n = trial["configuration"]["n"]
            require(n==(64 if split=="development" else 256),"Wrong population")
            if prior:
                require(inputs["sha256"]==prior["actual_sha256"] and inputs["initial"]==prior["initial_id"]["test_id"]
                        and inputs["train_hash"]==prior["hashes"]["train_100"],"Incorrect split fingerprint")
            starts.append(dict(split=split,**density(d,inputs,n)))
            for h in HORIZONS:
                tag = dict(split=split,dataset=d,horizon=h)
                z = data["rows"]["zero"]
                cells = {a:[(None,score(m,h,z))] for a,m in data["rows"].items()}
                for (a,t),m in learned.items():
                    cells.setdefault(a,[]).append((t,score(m,h,z)))
                require(set(cells)==set(ALL),"Missing comparator")
                for a in ALL:
                    metrics = []
                    for t,v in sorted(cells[a]):
                        metrics.append(v["metrics"])
                        by_fit.append(dict(**tag,arm=a,training_seed=t,**v["metrics"]))
                    policies.append(dict(**tag,arm=a,**compose(metrics)))
                for x,y in comparisons():
                    require(x in FIXED or y in FIXED,"Crossed fit pairing required")
                    effect = [paired_metrics(u,v) for (_,u),(_,v) in product(cells[x],cells[y])]
                    changes.append(dict(**tag,first=x,second=y,**compose(effect)))
        segments.extend(windows([r for r in policies if r["split"]==split]))
        summary[split] = dict(datasets=len(assigned),starts=sum(
            c["n"] for c in release.run.tasks(split)),arms=len(ALL),comparisons=len(list(comparisons())))
        for key,rows,factors in (("policy",policies,("horizon","arm")),("paired",changes,("horizon","first","second")),
                                 ("density",starts,()),("windows",segments,("arm","start","stop"))):
            selected = [v for v in rows if v["split"]==split]
            names = list(selected[0])[2+len(factors):]
            aggregates[key].extend(aggregate(selected,["split",*factors],assigned,names))
    require(not trials,"Unexpected analytical block")
    for name,rows in aggregates.items():
        write_csv(out/(name+".csv"),rows)
    for name,values in (("policy_blocks",policies),("paired_blocks",changes),("density_blocks",starts),("by_fit",by_fit),("windows_blocks",segments)):
        write_csv(out/(name+".csv"),values)
    (out/"validation.json").write_bytes(raw(dict(**summary,B=BOOTSTRAP,seed=DEFAULT_SEED)))
    print(summary)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--folder",type=Path,default=release.DEST)
    p.add_argument("--out",type=Path,default=release.DEST)
    p.add_argument("--development-only",action="store_true")
    args = p.parse_args()
    run(args.results,args.folder,args.out,args.development_only)
