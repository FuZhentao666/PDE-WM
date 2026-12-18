"""Four paired action-by-dynamics costs from the two public replay artifacts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_phase as ph
from pde_wm.wave10.common import ident
from pde_wm.wave10.study import write_csv
from pde_wm.wave10.records import Group
from pde_wm.wave10_batch_stats import estimate,complete_mean,path_metrics,paired_metrics
from scripts import decompose_wave10_phase as paired, export_wave10_crossflow as export
from scripts.export_wave10_phase import require,raw,read
from scripts.summarize_wave10_phase import HORIZONS,evaluate

GROUP = ("split","environment","jet","array","displacement")
ARM = ("cost","zero","state","effort","gain","adverse","failure","physical","numerical",
       "invalid","worst10","cvar10")
SHORT = ("gain_pp","win","failure","savings","cost_change","cvar10_delta","adverse_change")
FOUR = ("linear_pure","linear_recorded","full_pure","full_recorded","command_in_linear","command_in_full",
        "plant_at_pure","plant_at_recorded","interaction")


def effects(lu,lv,nu,nv):
    """Order is no-advection, full PDE. First command is always the exogenous replay."""
    interaction = (nv-nu)-(lv-lu)
    return dict(zip(FOUR,(lu,lv,nu,nv,lv-lu,nv-nu,nu-lu,nv-lv,interaction)))


def load_replays(folder, parents, final):
    meta = read(folder/"manifest.json")
    require(meta["final"] is final and meta["jobs"]==len(parents),"Wrong no-advection ledger")
    digest = hashlib.sha256()
    paths = {}
    with gzip.open(folder/"replay.jsonl.gz","rb") as stream:
        for line in stream:
            digest.update(line)
            e = json.loads(line)
            eid = e["experiment_id"]
            require(eid in parents and eid not in paths,"Repeated or missing Stokes cell")
            p = parents[eid]
            ref = paired.exact_record(p["configuration"],p["trace_validation"],p["metrics"])
            require(all(e[k]==v for k,v in ref.items()) and e["fields"]==list(paired.FIELDS+paired.STOKES),
                    "Input or execution identity changed")
            paths[eid] = {tag:np.asarray(v,float) for tag,v in e["paths"].items() if tag.startswith("g")}
    require(paths.keys()==parents.keys() and digest.hexdigest()==meta["sha256"],"Incomplete Stokes evidence")
    return paths


def pure_outcome(r,tag,h):
    c,m = r["configuration"],r["metrics"]
    row = m["rows"][tag]
    require(row["input_id"]==ident(m["inputs"]) and row["pair_id"]==ident(m["common"]) and
            row["evaluation_seed"]==m["evaluation_seed"],"Invalid sensor pair")
    group = Group()
    group.add(c["ds"],42,row,r["experiment_id"])
    panel = group.horizon(h,c["n"])
    field,fee = panel.field[0,0],panel.action[0,0]
    return path_metrics(panel.J[0,0],panel.J0[0,0],state=field,effort=fee,
                        physical=panel.physical[0,0],numerical=panel.numerical[0,0],
                        other=~np.isfinite(field)|~np.isfinite(fee))


def matched(r,p):
    c,m = r["configuration"],r["metrics"]
    s = p["metrics"]
    require(c["parent"]==p["experiment_id"] and c["origin"]==p["git_commit"] and
            r["checkpoint"]==p["checkpoint"]==ph.FROZEN_IDS[c["env"]] and
            m["parent_trace"]==p["trace_validation"]["trace_sha256"],"Missing matched trace")
    require(all(c[k]==p["configuration"][k] for k in ("env","jet","n","refine","ds","horizon","split")),
            "Paired conditions changed")
    require(m["inputs"]==s["inputs"] and m["evaluation_seed"]==s["evaluation_seed"] and
            all(m["common"][k]==v for k,v in s["common"].items() if k!="zero"),"Incompatible disturbance")
    nbad = sum(sum(v.values()) for v in m["mismatches"].values())
    for tag,orig in m["comparators"].items():
        x,y = m["rows"][tag],s["rows"][orig]
        require(x["action_sha256"]==y["action_sha256"] and m["mismatches"][tag]["action"]==0,
                "Comparator command changed")
        if not nbad:
            require(x["first_physical"]==y["first_physical"] and m["common"]==s["common"],
                    "Changed reference")
            for h,a in x["by_horizon"].items():
                require(a==y["by_horizon"][h],"Changed paired cost")
    return nbad


def process(r,p,paths):
    c,m = r["configuration"],r["metrics"]
    mismatch = matched(r,p)
    rows,policy = [],[]
    for h in HORIZONS:
        parent = evaluate(p,h)
        zero = pure_outcome(r,"zero",h)
        for tag,data in paths.items():
            g = int(tag[1:])
            head = dict(split=c["split"],environment=c["env"],jet=c["jet"],array=g,displacement=g-c["jet"],
                        dataset=c["ds"],n=c["n"],horizon=h,unmatched=int(mismatch>0))
            actual = parent[tag]
            t = "pure"+str(g)
            other = pure_outcome(r,t,h)
            require(np.array_equal(other["zero"],zero["cost"],equal_nan=True),"Different local reference")
            for label,outcome in (("pure",other),("recorded",actual)):
                policy.append(dict(**head,rule=label,**{k:outcome["metrics"][k] for k in ARM}))
            stats = dict.fromkeys(SHORT)
            terms = {}
            if not mismatch:
                pair = paired_metrics(actual,other)
                stats = {k:pair[k] for k in SHORT if k!="failure"}
                stats["failure"] = float((actual["failure"]|other["failure"]|zero["failure"]|
                                           parent["zero"]["failure"]).mean())
            if h==500:
                terms = dict.fromkeys(FOUR)
                if not mismatch:
                    a = p["metrics"]["rows"][tag]
                    parts = paired.check_numbers(data[:,:len(paired.FIELDS)],np.asarray(a["nominal_saving"],float))
                    fees = np.asarray(a["by_horizon"]["500"]["action_cost"],float)/h
                    values = paired.check_stokes(data[:,len(paired.FIELDS):],fees,parts)
                    replay_fee = np.asarray(m["rows"][t]["by_horizon"]["500"]["action_cost"],float)/h
                    np.testing.assert_allclose(values["ideal_effort"],replay_fee,atol=1.e-8,rtol=1.e-5)
                    paths_by_treatment = effects(values["ideal_stokes"],values["recorded_stokes"],
                                                (other["zero"]-other["cost"])/h,(actual["zero"]-actual["cost"])/h)
                    terms = {k:complete_mean(v) for k,v in paths_by_treatment.items()}
                    if terms["command_in_full"] is not None:
                        require(abs(terms["command_in_full"]-stats["savings"]/h)<1.e-9,"Action sign error")
            rows.append(dict(**head,**{k:stats[k] for k in SHORT},**{k:terms.get(k) for k in FOUR}))
    return rows,policy,mismatch


def average(rows, labels, metrics):
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in labels)
        require(row["dataset"] not in groups[key],"Repeated draw")
        groups[key][row["dataset"]] = row
    summary = []
    for key,values in sorted(groups.items()):
        header = dict(zip(labels,key))
        independent = header["split"]=="independent"
        ds = ph.BLOCKS if independent else (42,202709)
        require(set(values)==set(ds),"Incomplete paired blocks")
        for metric in metrics:
            if metric in FOUR and header["horizon"]!=500:
                continue
            x = [values[z][metric] for z in ds]
            result = estimate(x) if independent else dict(mean=complete_mean(x),missing_blocks=x.count(None),
                                                         blocks=2,ci_low=None,ci_high=None)
            summary.append(dict(**header,metric=metric,**{k:result[k] for k in
                                ("blocks","missing_blocks","mean","ci_low","ci_high")}))
    return summary


def run(out,phase,replay,final):
    # Phase and Stokes close before independent full-PDE command replay starts.
    # During this interval validate both complete upstream ledgers first, then
    # join only the eight development jobs covered by the available replay.
    upstream = read(phase/"manifest.json")["status"]=="complete"
    require(upstream or not final,"A complete replay requires complete phase evidence")
    parents = paired.collect(phase,upstream)
    paths = load_replays(replay,parents,upstream)
    if upstream and not final:
        parents = {k:r for k,r in parents.items() if r["configuration"]["split"]=="development"}
        require(len(parents)==8,"Missing development parents")
        paths = {k:paths[k] for k in parents}
    rows,policy = [],[]
    mismatches = {}
    steps = refs = previous = 0
    for r in export.records(out,final):
        key = r["configuration"]["parent"]
        cells,active,n = process(r,parents[key],paths.pop(key))
        steps += r["trace_validation"]["steps"]
        refs += r["trace_validation"]["checked_references"]
        previous += len(r["earlier_attempts"])
        if n:
            mismatches[key] = n
        rows.extend(cells)
        policy.extend(active)
    require(not paths and len(rows)==(4680 if final else 840),"Failed to cover every array")
    summary = average(rows,(*GROUP,"horizon"),(*SHORT,*FOUR))
    arm_summary = average(policy,(*GROUP,"horizon","rule"),ARM)
    validation = dict(final=final,jobs=len(parents),steps=steps,checked_references=refs,
                      mismatched_panels=mismatches,previous_attempts=previous)
    for name,values in (("paired_blocks",rows),("paired",summary),("policy_blocks",policy),("policy",arm_summary)):
        write_csv(out/(name+".csv"),values)
    (out/"validation.json").write_bytes(raw(validation))
    print(validation)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=export.DEST)
    parser.add_argument("--phase",type=Path,default=paired.FOLDER/"phase")
    parser.add_argument("--replay",type=Path,default=paired.FOLDER/"phase_replay")
    parser.add_argument("--development-only",action="store_true")
    args = parser.parse_args()
    run(args.out,args.phase,args.replay,not args.development_only)
