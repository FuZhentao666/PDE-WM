"""Audit supervision, omitted training labels, and fit identities on both primary panels."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10.records import read_records
from scripts.wave10_report_tables import DATASETS,BLOCKS,TRAIN

TASKS={"ks":(8,32),"jets":(36,48),"turb":(16,48)}
NET=("contrast","state","direct")
ARMS=(*NET,"fir")


def require(cond,msg):
    if not cond:
        raise ValueError(msg)


def fingerprint(items):
    return hashlib.sha256(json.dumps(items,allow_nan=False,separators=(",",":"),
                                     sort_keys=True).encode()).hexdigest()


def param_count(s,d,name):
    """Learned coefficients only. The fixed POD, affine readout and normalizers are excluded."""
    if name=="fir":
        return 8*(8*(2*s+8)+1)
    require(name in NET,"Unknown controller")
    output=d if name in NET[:2] else 8
    return 3*128*(3*s+8+128+2)+output*(128+1+2*s+8)


def summarise(shards):
    require(len(shards)==8 and len({q["input_id"] for q in shards})==8,"Changed teachers")
    for q in shards:
        require(q["split"]=="train_100" and (q["n"],q["horizon"])==(256,192),
                "Invalid teacher sample")
        require(0<=q["nonfinite"]<=q["physical"]<=256 and
                (256-q["physical"])*192<=q["usable"]<=256*192,"Impossible training count")
    n=sum(q["n"] for q in shards)
    bad=sum(q["physical"] for q in shards)
    usable=sum(q["usable"] for q in shards)
    valid=usable+n-bad
    return dict(paths=n,periods=n*192,alarm_paths=bad,
                nonfinite_paths=sum(q["nonfinite"] for q in shards),
                usable_before_action=usable,valid_labels=valid,masked_labels=n*193-valid,
                teacher_stream=fingerprint([q["stream_id"] for q in shards]))


def audit(results):
    shards=[f"confirm_{e}_{d}_{s}" for e in TASKS for d in DATASETS for s in ("inputs","gpu_main")]
    shards.extend(f"replica_{e}_{i}" for e in TASKS for i in range(8))
    teachers=defaultdict(dict)
    fits,panels={},{}
    def insert(store,key,value):
        require(key not in store,"Repeated record")
        store[key]=value
    for record in read_records(results,shards):
        cfg=record["configuration"]
        k=cfg["kind"]
        env,ds=cfg["env"],cfg["ds"]
        phase=cfg.get("preregistration",{}).get("phase")
        m=record["metrics"]
        if phase in ("internal_teach","replica_teach"):
            require(k=="teach" and m["ds"]==ds and m["env"]==env and
                    m["training_seed"]==5000000+100*ds+cfg["shard"],"Wrong continuation")
            insert(teachers[env,ds],cfg["shard"],m)
        if k in ("observer","fir") and cfg["coverage"]=="extended" and cfg["sensors"]=="default":
            if cfg["objective"] in ARMS:
                insert(fits,(env,ds,cfg["objective"],cfg["seed"]),m)
        if phase in ("internal_gpu_main","replica_main") and k=="panel":
            # A fixed-fit panel can also carry linear filters or projected controls.
            # Match just the four named primary treatments by their entire specification.
            for arm in (("fir",) if cfg["seed"]==42 else NET):
                spec=[arm,"extended",.5 if env=="ks" else .25,"history"]
                require(cfg["arms"].count(spec)==1,"Missing or repeated primary treatment")
                insert(panels,(env,ds,arm,cfg["seed"]),m["observer"]["_".join(map(str,spec))])
    overview,models=[],[]
    require(len(teachers)==111 and len(fits)==len(panels)==759,
            f"Wrong inventory {len(teachers)}, {len(fits)}, {len(panels)}")
    for env,(s,d) in TASKS.items():
        for ds in (*DATASETS,*dict(BLOCKS)):
            q=teachers[env,ds]
            require(set(q)==set(range(8)),"Teacher shards incomplete")
            ts=[q[k] for k in range(8)]
            same={r["anchor_id"] for r in ts}
            require(len(same)==1,"Inconsistent anchor")
            cohort="cross" if ds in DATASETS else "block"
            common=dict(env=env,split=cohort,dataset=ds)
            record=summarise(ts)
            overview.append(dict(**common,anchor_id=ts[0]["anchor_id"],**record))
            for arm in ARMS:
                seeds=(42,) if arm=="fir" else (TRAIN if ds in DATASETS else (dict(BLOCKS)[ds],))
                for seed in seeds:
                    key=(env,ds,arm,seed)
                    f,observed=fits[key],panels[key]
                    require(f["state_id"]==observed["state_id"] and len(f["state_id"])==64,
                            "Primary panel used a different fit")
                    for m in (f,observed):
                        require((m["env"],m["ds"],m["objective"],m["seed"])==key and
                                m["stream_id"]==record["teacher_stream"] and
                                m["anchor_id"]==ts[0]["anchor_id"] and m["rows"]==record["valid_labels"]
                                and (m["n"],m["horizon"])==(2048,192),"Supervision differs")
                    if arm=="fir":
                        require(f["taps"]==8 and f["ridge"]==.001 and not f["no_action"] and
                                f["features"]==8*(2*s+8) and f["invalid_rows"]==record["masked_labels"],
                                "FIR mismatch")
                    else:
                        require(f["updates"]==800,"Update count differs")
                    models.append(dict(**common,arm=arm,seed=seed,coefficients=param_count(s,d,arm),
                                       valid_labels=f["rows"],state_id=f["state_id"]))
    require(len({r["state_id"] for r in models})==len(models),"Unexpected sharing of primary coefficients")
    require(len(models)==len(fits) and len({r["teacher_stream"] for r in overview})==len(overview),
            "Reused supervision across data sets")
    return dict(teacher_counts=overview,primary_fits=models)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    products=audit(a.results)
    dest=a.out or a.results/"wave10_archive/evidence"
    dest.mkdir(exist_ok=True,parents=True)
    for name,rows in products.items():
        with (dest/(name+".csv")).open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(name,len(rows))


if __name__=="__main__":
    main()
