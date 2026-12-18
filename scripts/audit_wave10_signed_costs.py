"""Exploratory pathwise convexity audit on the closed phase panel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts import check_wave10_phase_signs as registry
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import aggregate
from pde_wm.wave10_signed_costs import contrasts, window

require = registry.require


def arrays(rows, jet):
    source = [rows[k]["by_horizon"] for k in ("zero", f"g{jet}", "reverse")]
    values = {}
    for h in registry.HORIZONS:
        v = [r[str(h)] for r in source]
        cost, field, fee = (np.stack([registry.vector(x[key], key) for x in v])
                            for key in ("raw_cost","state_cost","action_cost"))
        require(np.isfinite([cost,field,fee]).all() and np.min(fee)>=0. and
                np.allclose(cost,field+fee,atol=0.,rtol=2*(h+2)*2.**-24),
                "Missing or inconsistent component costs")
        require((fee[0]==0).all() and np.array_equal(fee[1],fee[2]), "Unequal action charges")
        values[h] = cost,field
    return values


def intervals(values):
    previous = 0
    for h in registry.HORIZONS:
        for start in sorted({0, previous}):
            cost, field = [window(values[h][i], h, values[start][i] if start else None, start)
                           for i in (0,1)]
            yield start, h, contrasts(cost, field)
        previous = h


def run(archive, out):
    phase = archive/"phase"
    lock = registry.parse((archive/"planning/phase_lock.json").read_bytes())
    jobs, banks = registry.eligibility(phase, lock)
    required = {key:c for key,c in jobs.items() if c["kind"]=="parity"}
    rows, count, steps = [], 0, 0
    controls, detectors = {}, {}
    for record in registry.records(phase):
        key = record["experiment_id"]
        require(key in jobs,"Unexpected phase assignment")
        if jobs[key]["kind"]!="parity":
            continue
        require(key in required,"Duplicate phase path")
        config = required.pop(key)
        registry.check_attempts(record,config,lock)
        e, d, j = config["env"], config["ds"], config["jet"]
        m = record["metrics"]
        registry.check_calibration(m["source"],e,j)
        registry.check_design(m["design"], e,j)
        panel = registry.panel(m,config,banks[f"{e}_{d}"])
        check = record["trace_validation"]
        require(check["verified_reverse_steps"]==registry.N*registry.H and
                registry.sha(check["trace_sha256"]),"Missing exact replay receipt")
        steps += check["verified_reverse_steps"]
        selected = ("zero",f"g{j}","reverse")
        require(not np.logical_or.reduce([panel.failures[k] for k in selected]).any(),
                "Panel contains failures. Withhold finite-only mechanism analysis.")
        values = arrays(m["rows"],j)
        z = values[registry.H][0][0]
        require(np.array_equal(controls.setdefault((e,d),z),z),"Different untreated trajectories")
        for start, h, metrics in intervals(values):
            if start==0 and h==500:
                for tag, col in ((f"g{j}","plus"),("reverse","minus")):
                    np.testing.assert_allclose(panel.gains[tag],metrics[col],rtol=1.e-13,atol=1.e-12)
            result = dict(environment=e,jet=j,start=start,stop=h,dataset=d,n=len(z))
            result.update({name:float(v.mean()) for name,v in metrics.items()})
            rows.append(result)
            detectors[e,d,j,start,h] = metrics["two_wins_one"]
        count += 1
    require(not required and count==128 and len(rows)==1152,"Incomplete parity coverage")
    metrics = tuple(k for k in rows[0] if k not in ("environment","jet","start","stop","dataset","n"))
    summary = aggregate(rows,("environment","jet","start","stop"),sorted(registry.SEEDS),metrics)
    joint = []
    for e in registry.ENVS:
        for d in sorted(registry.SEEDS):
            def event(a,b):
                return detectors[e,d,0,a,b] & detectors[e,d,4,a,b]
            joint.append(dict(environment=e,dataset=d,
                              both_positions=float(event(0,500).mean()),
                              both_last_interval=float(event(200,500).mean()),
                              both_early_and_late=float((event(0,200)&event(200,500)).mean())))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"blocks.csv",rows)
    write_csv(out/"summary.csv",summary)
    write_csv(out/"joint_blocks.csv",joint)
    write_csv(out/"joint.csv",aggregate(joint,("environment",),sorted(registry.SEEDS),list(joint[0])[2:]))
    status = dict(descriptive=True,phase_commit=lock["git_commit"],jobs=count,
                  verified_reverse_steps=steps,starts_per_flow=registry.N*len(registry.SEEDS),
                  n_blocks=len(registry.SEEDS),intervals_per_panel=len(rows)//count,
                  flagged_paths=0,replications_added=0)
    (out/"validation.json").write_bytes((json.dumps(status,indent=2)+"\n").encode())
    print(status)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    root = args.results/"wave10_archive"
    run(root,args.out or root/"signed_costs")
