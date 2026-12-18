"""Cross-study sensitivity without changing the four registered declarations.

Independently recount all binary trials, use SciPy's exact binomial test and
beta quantiles, and compare the supplied registered bounds. The pooled column
is sensitivity to charging all reported directional block tests as one family.
No crossed-bootstrap contrast or descriptive replay is a binomial trial.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
import math
from pathlib import Path

from scipy.stats import beta,binomtest

ROOT = Path(__file__).resolve().parents[1]
ALPHA = .05
N = 32
FAMILIES = {"replication":53,"phase":32,"return":16,"cg_blocks":54}
ALL = sum(FAMILIES.values())
FIELDS = {
    "replication":("environment","left","right","dataset","n","exact_p","bonferroni_p","lower_simultaneous","passes"),
    "phase":("environment","name",None,"dataset","n","exact_p","bonferroni_p","lower_simultaneous","passes"),
    "return":("env","event",None,"train_ds","n","p","adjusted","simultaneous_lower","reject"),
    "cg_blocks":("env","first","second","dataset","blocks","raw_p","adjusted","simultaneous_lower","passes"),
}
TASKS = {"replication":{"ks":7,"jets":23,"turb":23},"phase":{"jets":16,"turb":16},
         "return":{"jets":8,"turb":8},"cg_blocks":{"cg_burgers":18,"cg_ac":18,"cg_ks":18}}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        table = csv.DictReader(f)
        header = table.fieldnames
        ensure(header and len(header)==len(set(header)),"Bad header")
        for row in table:
            ensure(None not in row and None not in row.values(),"Ragged records")
            yield row


def labels(study):
    base,stride = {"phase":(7100399,971),"cg_blocks":(416701,257)}.get(study,(511013,137))
    return [base+i*stride for i in range(N)]


def event_key(study,row):
    env,a,b,*_ = FIELDS[study]
    return row[env],row[a],row[b] if b else ""


def ballots(folder,study):
    stem = "batch_events" if study in ("replication","phase") else "events"
    target = defaultdict(dict)
    keys = labels(study)
    for row in read(folder/(stem+".csv")):
        ds = int(row[FIELDS[study][3]])
        ensure(ds in keys,"Unassigned trial block")
        if study=="return":
            entries = [((row["env"],k,""),v) for k,v in row.items() if k not in ("env","train_ds")]
        else:
            entries = [(event_key(study,row),row["win"])]
        if study in ("replication","cg_blocks"):
            key = "training_label" if study=="replication" else "label"
            start = 601 if study=="replication" else 1201
            ensure(int(row[key])==start+2*keys.index(ds),"Wrong training pair")
        for key,win in entries:
            ensure(win in ("0","1") and ds not in target[key],"Duplicate or nonbinary observation")
            target[key][ds] = int(win)
    ensure(len(target)==FAMILIES[study] and all(set(v)==set(keys) for v in target.values()),
           "Missing assigned votes")
    return target


@lru_cache(None)
def exact(wins,family):
    ensure(0<=wins<=N and family>0,"Invalid sample")
    p = binomtest(wins,N,.5,alternative="greater").pvalue
    lower = float(beta.ppf(ALPHA/family,wins,N+1-wins)) if wins else 0.
    adjusted = min(1.,p*family)
    ensure((adjusted<=ALPHA)==(lower>.5),"Tail and inversion disagree")
    return float(p),float(adjusted),lower,int(adjusted<=ALPHA)


def check(study,row,wins):
    size = FAMILIES[study]
    *_,n,raw,adj,low,decision = FIELDS[study]
    ensure(int(row[n])==N and int(row["wins"])==wins,"Published count disagrees")
    p,adjusted,lower,passed = exact(wins,size)
    for k,x in ((raw,p),(adj,adjusted),(low,lower)):
        ensure(math.isclose(float(row[k]),x,rel_tol=1.e-10,abs_tol=1.e-13),"Changed p-value or confidence limit")
    ensure(int(row[decision])==passed,"Registered decision differs")
    _,pooled,bound,robust = exact(wins,ALL)
    ensure(robust<=passed,"Unexpected promoted claim")
    earlier = {"phase":("sensitivity_85",85),"return":("pooled_adjusted",101),"cg_blocks":("pooled",155)}
    if study in earlier:
        k,count = earlier[study]
        ensure(math.isclose(float(row[k]),min(1.,p*count),abs_tol=1.e-13),"Earlier sensitivity changed")
    e,a,b = event_key(study,row)
    return dict(family=study,environment=e,event_or_left=a,right=b,wins=wins,blocks=N,
                raw_p=p,original_size=size,adjusted_p=adjusted,lower=lower,passes=passed,
                all_size=ALL,all_adjusted_p=pooled,all_lower=bound,all_passes=robust,
                changes=int(passed!=robust))


def audit(archive):
    result = []
    sizes = {}
    for study,n in FAMILIES.items():
        folder = archive/study
        votes = ballots(folder,study)
        keys = set()
        hist = defaultdict(int)
        rows = []
        for row in read(folder/("tests.csv" if study=="return" else "sign_tests.csv")):
            key = event_key(study,row)
            ensure(key not in keys and key in votes,"Unexpected test or duplicate row")
            hist[key[0]] += 1
            keys.add(key)
            rows.append(check(study,row,sum(votes[key].values())))
        ensure(keys==set(votes) and hist==TASKS[study] and len(rows)==n,"Unbalanced test panel")
        sizes[study] = dict(tests=n,passes=sum(r["passes"] for r in rows),
                            retained=sum(r["all_passes"] for r in rows),
                            threshold=min(w for w in range(33) if exact(w,n)[3]))
        result.extend(rows)
    report = dict(assigned=ALL,votes=ALL*N,blocks_per_test=N,families=sizes,
                  passed=sum(r["passes"] for r in result),retained=sum(r["all_passes"] for r in result),
                  threshold=min(w for w in range(33) if exact(w,ALL)[3]))
    return result,report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    archive = args.results/"wave10_archive"
    table,report = audit(archive)
    out = args.out or archive/"families"
    out.mkdir(parents=True,exist_ok=True)
    with (out/"sensitivity.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    (out/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()
