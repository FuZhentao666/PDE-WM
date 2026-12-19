"""Compare the original and CPU feedback block decisions, with the original failure rules."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm.wave10.records import read_records
from scripts import replay_wave10_host as host
from scripts.replay_wave10_actuation import ARMS, BLOCKS, TASKS, csv_rows, digest, export_job, require

PIN = "e1c32d2ab2e7f7c327fe85bc4d75c6dd74faff68"
QUESTIONS = [("contrast", r) for r in ("zero", "state", "direct", "fir")] + [("reversal", "majority")]
FLAGS = ("first_nonfinite", "first_latent", "first_physical")
N = host.N
CUTOFF = 26


def original(results):
    """Recreate all original assignments and endpoint arrays from the verified panel shards."""
    evidence = results / "wave10_archive/evidence"
    known = {(r["env"], int(r["dataset"]), int(r["seed"]), r["arm"]):r["state_id"]
             for r in csv_rows(evidence/"primary_fits.csv")}
    inputs = {(r["env"], int(r["dataset"])):r["input_id"]
              for r in csv_rows(evidence/"input_digests.csv")}
    jobs = {r["experiment_id"]:r for r in host.schedule()}
    keep = {}
    for v in read_records(results, [f"replica_{e}_{i}" for e in TASKS for i in range(8)]):
        task = v["experiment_id"]
        if task in jobs:
            spec = export_job(v, known, inputs)
            require(spec["phase"] == "replica_main" and v["configuration"] == jobs[task], "Recipe drift")
            keep[task] = (jobs[task], spec, host.selected(v["metrics"], spec))
    require(set(jobs) == set(keep), "Incomplete accelerator series")
    return keep


def collect(root, tasks, folder):
    """Publish only the compact host endpoints, hashes and timing, excluding PID."""
    path = folder/"feedback.json.gz"
    if root is not None:
        items = {}
        for task in sorted(tasks):
            row = json.loads((root/task/"result.json").read_bytes())
            del row["receipt"]["pid"]
            items[task] = row
    else:
        with gzip.open(path, "rt", encoding="ascii") as f:
            items = json.load(f)
    require(set(items) == set(tasks), "Wrong host assignment")
    for task,row in items.items():
        job, spec, _ = tasks[task]
        host.validate(row, job, spec, PIN)
    if root is not None:
        folder.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as out:
            out.write(json.dumps(items, sort_keys=True, allow_nan=False, separators=(",",":")).encode())
    return items


def by_block(tasks, items):
    """Bind duplicate untreated arms within each backend before crossing schedules."""
    out = {}
    for task, (job, spec, original_row) in tasks.items():
        rec = items[task]
        e, ds = job["env"], job["ds"]
        for target, panel in (("gpu",original_row), ("cpu",rec["summary"])):
            block = out.setdefault((e,ds,target),dict(zero_id=panel["zero_id"], rows={},
                                                        pair=panel["pair_id"], inputs=panel["input_id"]))
            require((block["zero_id"],block["pair"],block["inputs"]) ==
                    (panel["zero_id"],panel["pair_id"],panel["input_id"]), "Nonidentical comparator")
            for arm,row in panel["rows"].items():
                if arm in block["rows"]:
                    require(arm == "zero" and block["rows"]["zero"] == row, "Duplicate arm or zero mismatch")
                require(re.fullmatch(r"[a-f0-9]{64}",row["action"]), "Bad action digest")
                block["rows"][arm]=row
    require(set(out)=={(e,d,b) for e in TASKS for d,_ in BLOCKS for b in ("cpu","gpu")},
            "Incomplete paired blocks")
    return out


def endpoints(block):
    require(set(block["rows"]) == {"zero",*ARMS}, "Missing arm")
    def vec(value):
        v = np.asarray(value, dtype=np.float64)
        require(v.shape == (N,) and not np.isinf(v).any(), "Bad path vector")
        return v
    z = vec(block["rows"]["zero"]["cost"])
    out = {}
    for arm,row in block["rows"].items():
        flags = {}
        cost = vec(row["cost"])
        for flag in FLAGS:
            t = row[flag]
            if arm == "zero" and flag == "first_latent":
                require(t is None, "Untreated latent flags")
                t = [-1]*N
            times = vec(t)
            require(np.all((times==-1) | ((times>=1)&(times<=500)&(times==np.floor(times)))),
                    "Invalid alarm time")
            flags[flag]=times
        valid = (z>0)&np.isfinite(z)&np.isfinite(cost)
        with np.errstate(invalid="ignore",divide="ignore"):
            gain = np.where(valid,(z-cost)/z*100.,np.nan)
        bad = ~np.isfinite(gain) | np.any([t>0 for t in flags.values()],axis=0)
        out[arm] = dict(gain=gain, bad=bad, flags=flags, action=row["action"],
                        saving=vec(row["saving"]) if arm=="contrast" else None)
    return out


def contrast(arms, left, right):
    """Return a signed margin, original-scale estimate and first-order invalidity mask."""
    c = arms["contrast"]
    bad = c["bad"] | arms["zero"]["bad"]
    if (left,right)==("reversal","majority"):
        finite = np.isfinite(c["saving"]) & np.isfinite(c["gain"])
        score = np.where(finite, ((c["saving"]>0)&(c["gain"]<0)).astype(float), np.nan)
        threshold = .5
    else:
        require((left,right) in QUESTIONS, "Unplanned contrast")
        score = c["gain"] - arms[right]["gain"]
        finite = np.isfinite(score)
        bad = bad | arms[right]["bad"]
        threshold = 0.
    bad = bad | ~finite
    estimate = float(score.mean()) if finite.all() else None
    margin = None if estimate is None else estimate-threshold
    return dict(estimate=estimate, margin=margin, failure=int(bad.sum()), invalid=int((~finite).sum()),
                win=int(not bad.any() and margin is not None and margin>0)), score, bad


def check_original(record, published):
    first = record["estimate"]
    require(int(published["win"]) == record["win"] and
            int(published["failed_starts"]) == record["failure"], "Published decision changed")
    value = published["first"]
    require((first is None and value=="") or (first is not None and value!="" and
            math.isclose(float(value), first, rel_tol=1.e-11, abs_tol=1.e-10)), "Published margin changed")


def disagree(x, y):
    observed = np.isfinite(x) & np.isfinite(y)
    return dict(compared=int(observed.sum()), different=int(((x!=y)&observed).sum()),
                sign_changed=int(((np.sign(x)!=np.sign(y))&observed).sum()),
                positive_lost=int((observed&(x>0)&(y<=0)).sum()),
                positive_gained=int((observed&(x<=0)&(y>0)).sum()),
                undefined_gpu=int((~np.isfinite(x)).sum()), undefined_cpu=int((~np.isfinite(y)).sum()))


def arm_comparison(a, b):
    result = disagree(a["gain"], b["gain"])
    result.update(identical_actions=int(a["action"]==b["action"]))
    for flag in FLAGS:
        x = a["flags"][flag]
        y = b["flags"][flag]
        result[flag+"_changed"]=int((x!=y).sum())
        result[flag+"_new"]=int(((x<0)&(y>0)).sum())
        result[flag+"_lost"]=int(((x>0)&(y<0)).sum())
    result.update(gpu_bad=int(a["bad"].sum()), cpu_bad=int(b["bad"].sum()),
                  new_bad=int((~a["bad"]&b["bad"]).sum()), lost_bad=int((a["bad"]&~b["bad"]).sum()))
    return result


def classify(blocks, publications):
    changes, arms = [], []
    for e in TASKS:
        for d,label in BLOCKS:
            x,y = [endpoints(blocks[e,d,side]) for side in ("gpu","cpu")]
            key = dict(environment=e, dataset=d, training_label=label)
            for arm in ["zero",*ARMS]:
                arms.append(dict(**key, arm=arm, **arm_comparison(x[arm],y[arm])))
            for left,right in QUESTIONS:
                a,old,s = contrast(x,left,right)
                b,new,t = contrast(y,left,right)
                entry = publications[e,d,label,left,right]
                check_original(a,entry)
                changes.append(dict(**key, left=left, right=right,
                    **{"gpu_"+k:v for k,v in a.items()}, **{"cpu_"+k:v for k,v in b.items()},
                    **disagree(old,new), new_bad=int((~s&t).sum()), lost_bad=int((s&~t).sum())))
    require(len(changes)==len(arms)==480 and sum(r["compared"] for r in changes)<=480*N,
            "Unexpected assignment total")
    return changes,arms


def paired(x,y,samples):
    X,Y = np.array(x,float),np.array(y,float)
    ok = np.isfinite(X).all(),np.isfinite(Y).all()
    out=dict(gpu_mean=float(X.mean()) if ok[0] else None, cpu_mean=float(Y.mean()) if ok[1] else None,
             delta=None, delta_low=None, delta_high=None)
    if all(ok):
        diff = Y-X
        a,b = np.quantile(diff[samples].mean(1),[.025,.975])
        out.update(delta=float(diff.mean()), delta_low=float(a), delta_high=float(b))
    return out


def summaries(changes, arms):
    n = len(BLOCKS)
    draws = np.random.default_rng(20261217).integers(0,n,size=(20000,n))
    rows, patterns = [],[]
    for e in TASKS:
        for left,right in QUESTIONS:
            records = [r for r in changes if (r["environment"],r["left"],r["right"])==(e,left,right)]
            require([(r["dataset"],r["training_label"]) for r in records]==list(BLOCKS), "Block order changed")
            i,j = [sum(v[b+"_win"] for v in records) for b in ("gpu","cpu")]
            a = sum(v["gpu_win"] and not v["cpu_win"] for v in records)
            b = sum(v["cpu_win"] and not v["gpu_win"] for v in records)
            require(i-a==j-b, "Unpaired decisions")
            counts = {k:sum(r[k] for r in records) for k in
                ("gpu_failure","cpu_failure","compared","different","sign_changed","positive_lost","positive_gained",
                 "undefined_gpu","undefined_cpu","new_bad","lost_bad")}
            stats = paired([r["gpu_estimate"] for r in records],[r["cpu_estimate"] for r in records],draws)
            rows.append(dict(environment=e,left=left,right=right,unit="proportion" if left=="reversal" else "pp",
                             gpu_wins=i,cpu_wins=j,gpu_only=a,cpu_only=b,threshold_changed=int((i>=CUTOFF)!=(j>=CUTOFF)),
                             **stats, **counts))
        for arm in ["zero",*ARMS]:
            records = [r for r in arms if (r["environment"],r["arm"])==(e,arm)]
            require(len(records)==n,"Arm coverage changed")
            counts = {k:sum(r[k] for r in records) for k in records[0]
                      if k not in ("environment","dataset","training_label","arm")}
            patterns.append(dict(environment=e,arm=arm,starts=n*N,**counts))
    return rows,patterns


def write_csv(path, rows):
    with path.open("w",encoding="ascii",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(results, folder, private=None):
    tasks=original(results)
    items=collect(private, tasks, folder)
    blocks=by_block(tasks,items)
    published={(r["environment"],int(r["dataset"]),int(r["training_label"]),r["left"],r["right"]):r
               for r in csv_rows(results/"wave10_archive/replication/batch_events.csv")}
    require(len(published)==53*32,"Wrong publication")
    changes, arms = classify(blocks,published)
    summary, flags = summaries(changes,arms)
    for name,rows in (("blocks",changes),("arm_blocks",arms),("paired",summary),("alarms",flags)):
        write_csv(folder/(name+".csv"),rows)
    receipts=[x["receipt"] for x in items.values()]
    info = dict(version=host.STUDY, commit=PIN, jobs=len(tasks),
                series_sha256=digest(items), recipe_sha256=host.RECIPE_SHA, roster_sha256=host.ROSTER_SHA,
                software=sorted(set(r["torch"] for r in receipts)), architectures=sorted(set(r["machine"] for r in receipts)),
                sum_of_process_seconds=math.fsum(r["seconds"] for r in receipts),
                starts=3*32*N, paired_decisions=len(changes), primary_decisions=12*32,
                wins_lost=sum(r["gpu_only"] for r in summary), wins_gained=sum(r["cpu_only"] for r in summary),
                rule_changes=sum(r["threshold_changed"] for r in summary),
                original_threshold=CUTOFF, bootstrap_blocks=len(BLOCKS), bootstrap_repeats=20000, seed=20261217)
    (folder/"audit.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="ascii",newline="\n")
    print(json.dumps(info,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--private",type=Path,help="Study host receipts. Omit when using the exported endpoints.")
    opts=parser.parse_args()
    report(opts.results,opts.out or opts.results/"wave10_archive/host_feedback",opts.private)
