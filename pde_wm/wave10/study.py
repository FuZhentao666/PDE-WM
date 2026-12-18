"""A lossless mapping from registered jobs to balanced statistical panels.

Registration precedes the result query. Controls with no training variability
get exactly one row per dataset. A device-local reference must match byte
for byte before methods are compared.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .records import Group, Panel, finite, read_records, same
from .statistics import DEFAULT_SEED, _replicates, _tail


def write_gz(path, value):
    with Path(path).open("wb") as f, gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as dst:
        dst.write(json.dumps(value, allow_nan=False, sort_keys=True, separators=(",",":")).encode())


def read_gz(path):
    with gzip.open(path) as f:
        return json.load(f)


def write_csv(path, rows):
    if not rows:
        return
    with open(path,"w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",",":")).encode()).hexdigest()


def interval(data, B, family):
    """Simultaneous conservative percentile limits for a predeclared family."""
    if family < 1:
        raise ValueError("Missing family size")
    if not np.isfinite(data).all():
        return None
    dist = _replicates(np.asarray(data,dtype=float)[...,None], [], B, DEFAULT_SEED)[:,0]
    p = .025 / family
    return np.quantile(dist,[p,1.-p]).tolist()


def seed_rows(p: Panel, name):
    values = []
    for i,ds in enumerate(p.ids):
        for j,s in enumerate(p.seeds):
            stat = p.gain[i,j]
            bad = ~np.isfinite(stat)
            tail = (None,None) if bad.any() else tuple(float(v) for v in _tail(stat))
            values.append(dict(key=name, dataset=ds, training=s, n=len(stat),
                               mean_cost=finite(p.J[i,j].mean()), zero_cost=finite(p.J0[i,0].mean()),
                               mean_gain_pct=finite(stat.mean()), adverse=float(((stat<0)|bad).mean()),
                               negative=None if bad.any() else float((stat<0).mean()),
                               worst10_pct=tail[0], cvar10_pct=tail[1],
                               invalid=int(bad.sum()), invalid_control=int((~np.isfinite(p.J[i,j])).sum()),
                               invalid_zero=int((~np.isfinite(p.J0[i,0])|(p.J0[i,0]<=0)).sum()),
                               numerical=int(p.numerical[i,j].sum()), physical=int(p.physical[i,j].sum()),
                               latent=None if p.latent is None else int(p.latent[i,j].sum()),
                               field=finite(p.field[i,j].mean()), effort=finite(p.action[i,j].mean())))
    return values


def compute(task):
    name, a, b, B, multiplicity = task
    if b is None:
        row = a.summarize(B)
        row["scenarios"] = digest(a.pairs)
        row["numerical_rate"] = float(a.numerical.mean())
        row["physical_count"] = int(a.physical.sum())
        row["latent_count"] = None if a.latent is None else int(a.latent.sum())
        return "summaries",name,row
    row = a.compare(b,B)
    if multiplicity:
        with np.errstate(invalid="ignore"):
            row["family_size"] = multiplicity
            row["gain_bonferroni"] = interval(a.gain-b.gain,B,multiplicity)
    return "contrasts",name,row


class Book:
    """Each group contains a single device, evaluation condition, policy and training protocol."""

    def __init__(self, results, stems, requested):
        self.raw = {}
        registered = {}
        for task in requested:
            eid = task["experiment_id"]
            if registered.setdefault(eid,task) != task:
                raise ValueError("Non-unique registration")
        for r in read_records(results,stems):
            eid = r["experiment_id"]
            if eid in registered:
                if r["configuration"] != registered[eid] or r["status"]!="complete":
                    raise ValueError(f"Changed or incomplete {eid}")
                self.raw[eid] = r
        absent = sorted(set(registered)-set(self.raw))
        if absent:
            raise ValueError(f"{len(absent)} missing registered jobs, including {absent[:3]}")
        self.groups = defaultdict(Group)
        self.refs = defaultdict(set)
        self.hashes = {}
        self.provenance = defaultdict(dict)
        self.inputs = {}
        self.details = {}
        self.sizes = {}
        self.pairs = {}
        self.design_pairs = {}

    def checked(self, key, value):
        if not value or self.hashes.setdefault(key, value) != value:
            raise ValueError(f"Changed or missing training identity {key}")

    def add(self, key, spec, *, arm=None, seed=None, repeat=False, total_n=None, diag=None):
        eid = spec["experiment_id"]
        top = self.raw[eid]["metrics"]
        m = top if arm is None else top["rows"][arm]
        ds = spec["ds"]
        kind = spec["kind"]
        t = seed if seed is not None else spec.get("observer_seed",spec.get("seed",42))
        e = spec["env"]
        fitted = spec.get("train_ds",ds)
        if m["n"] != spec["n"] or (spec.get("horizon") and m["horizon"]!=spec["horizon"]):
            raise ValueError("Sample count or horizon changed")
        if self.sizes.setdefault(key,total_n or m["n"]) != (total_n or m["n"]):
            raise ValueError("Unbalanced sample target")
        if kind == "eval" and spec["method"] not in ("zero","dmdc","oracle"):
            self.checked(("anchor",e,fitted),m["anchor_id"])
            self.checked(("trained",e,fitted,spec["method"],spec["seed"]),m["checkpoint_state"])
        if kind == "panel" and arm!="zero":
            obs = top["observer"][arm]
            if (obs["env"],obs["ds"],obs["seed"]) != (e,fitted,t):
                raise ValueError("Observer provenance differs")
            if obs["sensors"]!=spec.get("sensors","default"):
                raise ValueError("Observer trained on different sensors")
            self.checked(("anchor",e,fitted),obs["anchor_id"])
            self.checked(("observer",e,fitted,obs["objective"],obs["coverage"],obs["sensors"],t),
                         obs["state_id"])
            if obs["coverage"] in ("offline","extended","noact"):
                self.checked(("stream",e,fitted,"offline" if obs["coverage"]=="offline" else "extended"),
                             obs["stream_id"])
        if arm is not None and top["input_id"]!=m["input_id"]:
            raise ValueError("Input ID differs among arms")
        self.groups[key].add(ds,t,m,eid,allow_repeat=repeat)
        self.refs[key].add((eid,arm))
        row = {k:m.get(k) for k in ("rel_l2","control_error","action_norm","saturation","action_change",
                                     "planning_ms","predicted_one","realized_one","gradient_first",
                                     "gradient_last","gain","dH_prop","dH_assim")}
        if diag:
            row.update(diag)
        self.provenance[key][(ds,t,m.get("offset",0))]=row

    def align(self, key, horizons, datasets, seeds=None):
        info = sorted(self.groups[key].rows)
        if info != list(datasets):
            raise ValueError(f"Incomplete data axis {key} {info}")
        for h in horizons:
            p = self.groups[key].horizon(h,self.sizes[key])
            if seeds is not None and tuple(seeds) != p.seeds:
                raise ValueError(f"Incomplete training axis {key} {p.seeds}")
            full = f"{key}/h{h}"
            self.inputs[full] = p
            self.details[full] = key

    def pair(self, a, b, family=0):
        # A missing comparison is an error even when one arm contains failures.
        for k in (a,b):
            if k not in self.inputs:
                raise KeyError(k)
        name = f"{a} vs {b}"
        if self.pairs.setdefault(name,(a,b,family)) != (a,b,family):
            raise ValueError(f"Multiple testing plan differs for {name}")

    def pair_design(self, a, b, family=0):
        """Pair changes of measurement geometry only, rebuilding a coordinate-free stratum.

        Raw pair IDs include coordinates. Do not remove these checks from ordinary
        effects. The controlled factor in THIS comparison is the sensor layout and
        its own model refit. Audit all other external inputs and the zero path.
        """
        x,y = self.inputs[a],self.inputs[b]
        if x.ids!=y.ids or x.seeds!=y.seeds or not same(x.J0,y.J0):
            raise ValueError("Unequal reference paths or training labels across designs")

        def collect(full):
            ids,sites={},{}
            for eid,arm in self.refs[self.details[full]]:
                r=self.raw[eid]
                c,m=r["configuration"],r["metrics"]
                v = m if arm is None else m["rows"][arm]
                if c["kind"]!="panel" or arm=="zero" or c.get("mask","all")!="all" or c.get("noise_std") is not None:
                    raise ValueError("Only complete causal panels with the native noise are eligible")
                obs=m["observer"][arm]
                if not m.get("coordinate_id") or not m.get("zero_id") or not obs.get("stream_id"):
                    raise ValueError("Missing paired design metadata")
                key=(c["ds"],obs["seed"],c.get("offset",0))
                protocol=(c["env"],arm,c["schedule"],c["n"],c["horizon"],c["device"],
                          c.get("cohort","dev"),c.get("refine",1),c.get("intensity",1.),
                          c.get("train_ds",c["ds"]),v["evaluation_seed"],v["input_id"],m["zero_id"],
                          v["pde_dt"],v["pde_substeps"],v["period"],obs["anchor_id"],obs["stream_id"],
                          obs["objective"],obs["coverage"],obs.get("updates"),c["protocol"])
                if ids.setdefault(key,protocol)!=protocol:
                    raise ValueError("Duplicate identification with different conditions")
                site=(c.get("sensors","default"),m["coordinate_id"])
                if sites.setdefault(key,site)!=site or obs["sensors"]!=site[0]:
                    raise ValueError("Mismatched sensor provenance")
            return ids,sites
        xi,xs=collect(a)
        yi,ys=collect(b)
        if a.rsplit("/",1)[1]!=b.rsplit("/",1)[1] or not xi or xi!=yi:
            raise ValueError("Measurement intervention mixes other protocol changes")
        if any(xs[k][0]==ys[k][0] or xs[k][1]==ys[k][1] for k in xs):
            raise ValueError("Sensor placement did not differ")
        name=f"{a} vs {b}"
        self.pair(a,b,family)
        self.design_pairs[name]=digest(sorted(xi.items()))

    def diagnostics(self, key):
        rows = list(self.provenance[key].values())
        return {metric: finite(np.asarray([row[metric] for row in rows],float).mean())
                for metric in rows[0]}

    def compute(self, workers=1, B=20000):
        tasks = [(k,a,None,B,0) for k,a in self.inputs.items()]
        for k,(a,b,family) in self.pairs.items():
            x,y = self.inputs[a],self.inputs[b]
            if k in self.design_pairs:
                ids=(self.design_pairs[k],)
                x,y=replace(x,pairs=ids),replace(y,pairs=ids)
            tasks.append((k,x,y,B,family))
        result = dict(B=B, seed=DEFAULT_SEED, jobs=len(self.raw), summaries={}, contrasts={},
                      sources={k:sorted(v) for k,v in self.refs.items()},design_comparisons=self.design_pairs,
                      diagnostics={k:self.diagnostics(k) for k in self.groups})
        print("Verified", len(self.raw), "jobs",len(self.inputs),"groups",len(self.pairs),"comparisons",flush=True)
        def collect(iterator):
            for i,(field,key,val) in enumerate(iterator):
                result[field][key] = val
                if (i+1)%100==0:
                    print(i+1,len(tasks),flush=True)
        if workers>1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                collect(pool.map(compute,tasks,chunksize=2))
        else:
            collect(map(compute,tasks))
        return result

    def save(self, out, result):
        out = Path(out)
        out.mkdir(exist_ok=True,parents=True)
        write_gz(out/"summary.json.gz",result)
        seeds = []
        for name, obj in sorted(self.inputs.items()):
            seeds += seed_rows(obj,name)
        write_csv(out/"by_seed.csv",seeds)
        for k, field in (("summaries", "groups"), ("contrasts","effects")):
            rows = []
            for key,row in sorted(result[k].items()):
                items = dict(key=key, n=row["n"])
                for metric in ("mean_gain_pct","mean_cost","mean_zero_cost","negative_rate",
                               "negative_or_nonfinite_rate","nonfinite_rate","physical_failure_rate",
                               "latent_failure_rate","numerical_failure_rate","observed_failure_rate",
                               "worst10_pct","cvar10_pct","delta_gain_pp",
                               "absolute_cost_saving","win_rate","tie_rate","delta_negative_or_nonfinite_rate",
                               "delta_nonfinite_rate","delta_physical_failure_rate","delta_latent_failure_rate"):
                    if metric in row:
                        v = row[metric]
                        items[metric] = v["estimate"]
                        items[metric+"_lo"], items[metric+"_hi"] = v["ci95"] or (None,None)
                if k=="summaries":
                    for metric in ("mean_field_cost","mean_effort","physical_count","latent_count",
                                   "first_numerical_events","nonfinite_control_cost","invalid_zero_denominators"):
                        items[metric] = row[metric]
                else:
                    items["family_size"] = row.get("family_size")
                    items["gain_adj_lo"],items["gain_adj_hi"] = row.get("gain_bonferroni") or (None,None)
                    items["invalid_pairs"] = row["n_nonfinite_pairs"]
                rows.append(items)
            write_csv(out/(field+".csv"),rows)
