"""Check the five-policy union and all paired descriptive estimates for fresh Jets refits."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

POLICIES = ("zero", "contrast", "state", "direct", "fir")
EVENTS = ("physical", "latent", "nonfinite", "unavailable", "failure")
HORIZONS = (20, 50, 100, 200, 500)
ASSIGNED = [[17150033+1103*i, 130019+37*i] for i in range(320)]
SPLITS = {"train_100": 256, "val_id": 32, "test_id": 256, "test_ood": 256, "test_drift": 256}
DESIGN = {"costs": ((320, 5, 5, 256, 4), "<f4"), "first": ((320, 5, 256, 4), "<i2"),
          "code": ((320, 5, 256), "|u1"), "aborted": ((320,), "|u1"),
          "receipts": ((320, 32), "|u1"), "earlier": ((76488, 32), "|u1"), "initial": ((320, 1056, 32), "|u1")}
HEADER = ("table", "horizon", "left", "right", "metric", "mean", "ci_low", "ci_high")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(data):
    need(set(data) == set(DESIGN), "Unexpected field")
    for k, (shape, dtype) in DESIGN.items():
        arr = data[k]
        need(arr.shape == shape and arr.dtype.str == dtype, "Wrong size or type for "+k)
    need(len(np.unique(data["receipts"],axis=0))==320, "Repeated receipt")
    merged = np.concatenate([data["earlier"], data["initial"].reshape(-1, 32)])
    need(len(np.unique(merged.view("V32"))) == 414408, "Reused inputs")
    return verify_charges(data)


def verify_charges(data):
    a = data["first"]
    m = data["code"]
    abort = data["aborted"] == 1
    need(np.all((a == -1) | ((a > 0) & (a <= 500))) and np.all(a[:, 0, :, 1] == -1) and
         np.array_equal(m != 0, a[..., 2] != -1) and np.isin(m, [0, 3, 6, 7, 8]).all(), "Impossible alarm")
    cost = data["costs"]
    need((data["aborted"] <= 1).all() and np.isnan(cost[abort]).all() and
         (a[abort, ..., 3] == 1).all() and (a[abort, ..., :3] == -1).all(), "Bad training failure")
    need(not np.isinf(cost).any() and not (cost[..., :3] < 0).any() and
         not (np.diff(cost[..., 0], axis=2) < 0).any() and
         (cost[~abort, 0, ..., 2] == 0).all(), "Invalid charges")
    paid, state, fee, recorded = np.moveaxis(cost, -1, 0)
    finite = np.isfinite(paid)
    need(np.allclose(paid[finite], state[finite]+fee[finite], rtol=5.e-5, atol=1.e-7), "Component error")
    zero = paid[:, :1]
    with np.errstate(all="ignore"):
        relative = (zero-paid)/np.maximum(zero, np.float32(1.e-6))*np.float32(100)
    relative[~np.isfinite(relative) | ~(zero > 0)] = np.nan
    need(np.array_equal(relative, recorded, equal_nan=True), "Gain mismatch")
    active = (a[:, :, None] > 0) & (a[:, :, None] <= np.array(HORIZONS)[None, None, :, None, None])
    need((np.isfinite(recorded) | active[..., 3]).all() and
         (finite | active[..., 0] | abort[:, None, None, None]).all(), "Undeclared missing values")
    return active


def bound(counts):
    """Compute nearest 20-place decimal and strict decision by integer root bisection."""
    need(len(counts) == 320 and all(type(x) is int and 0 <= x <= 256 for x in counts), "Incomplete counts")
    numerator = math.prod(256-x for x in counts)
    denominator = 20*256**320
    scale = 10**20
    lo, hi = 0, scale
    while hi-lo > 1:
        guess = (lo+hi)//2
        if (scale-guess)**320*denominator <= numerator*scale**320:
            hi = guess
        else:
            lo = guess
    delta = (2*scale-lo-hi)**320*denominator - numerator*(2*scale)**320
    nearest = hi if delta > 0 or (delta == 0 and lo % 2) else lo
    result = f"{nearest//scale}.{nearest%scale:020d}"
    return dict(observed=sum(counts)/81920, starts=81920, blocks=320, alpha=.05,
                failures=sum(counts), affected=sum(x > 0 for x in counts),
                below_one_percent=numerator*100**320 > denominator*99**320,
                rounded_20=result, upper95=float(result), ordered_survivor_product=str(numerator))


def design_check():
    """Hypothetical all-clean observations only, without opening any control file."""
    # Check the displayed percentages by cross-multiplication on rounding intervals.
    # U=(mass-factor*(product/20)**(1/n))/320. Rates below are in units of 1e-8.
    def check(mass,factor,product,n,rate):
        d=2*10**8
        a=mass*d-320*(2*rate+1)
        b=mass*d-320*(2*rate-1)
        need(a>=0 and 20*a**n < product*(factor*d)**n < 20*b**n,"Risk design bracket")
    rows=((0,931798,931798),(1,1029467,934705),(5,1408499,946518),(160,1854913,1854913))
    for m,free,shared in rows:
        clusters=320-m
        check(320,320,1,clusters,shared)
        if 2**m<20:
            check(320,clusters,2**m,clusters,free)
        else:
            check(2*m,2*m,1,m,free)
        print(f"Hypothetical zero failures, {m} disjoint dependent pairs among 320 blocks, "
              f"independent clusters. Upper 95% limit with heterogeneous risks {free/1.e6:.6f}%, "
              f"with equal risks {shared/1.e6:.6f}%")
    need((1000+318*7)>3200 and 10*993**318>1000**318,"Dependent-pair example")
    for n in (50,51,56,57):
        need(bound([n]+[0]*319)["below_one_percent"]==(n<51) and
             bound([1]*n+[0]*(320-n))["below_one_percent"]==(n<57),"Failure count boundary")
    return True


def risk(data):
    events = verify(data)
    all_events = np.concatenate((events, events.any(1, keepdims=True)), axis=1)
    all_events = np.concatenate((all_events, all_events.any(-1, keepdims=True)), axis=-1)
    counts = all_events.sum(3)
    labels = (*POLICIES, "union")
    totals, first = [], []
    for t, h in enumerate(HORIZONS):
        for j, label in enumerate(labels):
            entry = dict(arm=label, horizon=h, starts=81920, blocks=320)
            for l, name in enumerate(EVENTS):
                c = counts[:, j, t, l]
                entry[name] = int(c.sum())
                entry[name+"_blocks"] = int(np.count_nonzero(c))
            totals.append(entry)
    for j, label in enumerate(labels):
        for l, name in enumerate(EVENTS):
            x = data["first"]
            x = x if label == "union" else x[:, j:j+1]
            x = x if name == "failure" else x[..., l:l+1]
            initial = np.where(x < 0, 501, x).min(axis=(1, 3))
            ticks, freq = np.unique(np.where(initial == 501, -1, initial), return_counts=True)
            first.extend(dict(arm=label, alarm=name, first_tick=int(t), starts=int(n))
                         for t, n in zip(ticks, freq, strict=True))
    grouped = counts[:, -1, -1, -1].tolist()
    return dict(counts=totals, first=first, per_block=grouped, precision=bound(grouped)), all_events[:, :5]


def tails(g):
    # Each 256-start block contributes 25 whole starts and 0.6 of the next.
    ordered = np.sort(g, axis=-1)
    complete = np.isfinite(g).all(-1)
    v = (ordered[..., :25].sum(-1)+.6*ordered[..., 25])/25.6
    return np.where(complete, ordered[..., :26].mean(-1), np.nan), np.where(complete, v, np.nan)


def estimates(data, flags):
    table = {}
    values = {}
    zero = data["costs"][:, 0, ..., 0].astype(float)

    def emit(kind, a, b, fields):
        for name, v in fields.items():
            need(v.shape == (320, 5), "Wrong block axis")
            for h, block in zip(HORIZONS, v.T, strict=True):
                table[kind, str(h), a, b, name] = block

    for i, arm in enumerate(POLICIES):
        paid, state, effort, saved = np.moveaxis(data["costs"][:, i].astype(float), -1, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            gain = np.where(np.isfinite(saved), 100*((zero-paid)/zero), np.nan)
        invalid = ~np.isfinite(gain)
        masks = dict(zip(EVENTS, np.moveaxis(flags[:, i], -1, 0), strict=True))
        metrics = {k: y.mean(-1) for k, y in dict(cost=paid, state=state, effort=effort, gain=gain,
                  zero=zero, invalid=invalid, adverse=(gain < 0) | invalid, **masks).items()}
        metrics["worst10"], metrics["cvar10"] = tails(gain)
        emit("policy", arm, "", metrics)
        values[arm] = (paid, gain, masks["failure"], metrics)
    for a, b in combinations((*POLICIES[1:], "zero"), 2):
        pa, ga, fa, ma = values[a]
        pb, gb, fb, mb = values[b]
        delta = ga-gb
        valid = np.isfinite(delta)
        win = ((delta > 0) & valid).mean(-1)
        worst, cvar = tails(delta)
        changes = {k+"_change": ma[k]-mb[k] for k in ("adverse", "failure", "worst10", "cvar10")}
        emit("paired", a, b, dict(gain_pp=delta.mean(-1), savings=(pb-pa).mean(-1),
             cost_change=(pa-pb).mean(-1), win=np.where(valid.all(-1), win, np.nan),
             strict_win_all=win, invalid=(~valid).mean(-1), alarm_union=(fa | fb).mean(-1),
             worst10_delta=worst, cvar10_delta=cvar, **changes))
    need(len(table) == 1000, "Incomplete paired estimates")
    return table

def intervals(blocks):
    generator = np.random.Generator(np.random.PCG64(20261217))
    draw = generator.integers(0, 320, (20000, 320))
    weights = np.zeros((20000, 320), dtype=np.float64)
    np.add.at(weights, (np.arange(len(draw))[:, None], draw), 1)
    del draw
    keys = sorted(blocks)
    x = np.stack([blocks[k] for k in keys])
    valid = np.isfinite(x).all(-1)
    output = {k: (None, None, None) for k in keys}
    if not valid.any():
        return output
    unique, index = np.unique(x[valid], axis=0, return_inverse=True)
    limits = np.empty((len(unique), 2))
    for i in range(0, len(unique), 64):
        sample = np.einsum("ij,kj->ki", weights, unique[i:i+64], optimize=False)/320
        limits[i:i+64] = np.percentile(sample, (2.5, 97.5), axis=1).T
    for i, j in zip(np.flatnonzero(valid), index.reshape(-1), strict=True):
        output[keys[i]] = tuple(map(float, (x[i].mean(), *limits[j])))
    return output


def dump(path, values):
    with path.open("x", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for k in sorted(values):
            writer.writerow((*k, *values[k]))


def compare(path, values):
    todo = set(values)
    with path.open(newline="", encoding="ascii") as f:
        lines = csv.reader(f)
        need(tuple(next(lines)) == HEADER, "Missing labels")
        for line in lines:
            k = tuple(line[:-3])
            need(k in todo, "Repeated or unexpected result")
            todo.remove(k)
            for actual, ref in zip(values[k], line[-3:], strict=True):
                need((actual is None and not ref) or
                     (actual is not None and ref and math.isfinite(float(ref)) and
                      math.isclose(actual, float(ref), rel_tol=1.e-10, abs_tol=1.e-10)), "Mismatch at "+str(k))
    need(not todo, "Missing estimate")


# Optional grouping study. Its inputs are differences from the original panel.
WIDTH = {"costs": ((320, 13, 5, 256, 4), "<u4"), "first": ((320, 13, 256, 4), "<u2"),
         "code": ((320, 13, 256), "|u1"), "when": ((320, 16, 256, 5), "<i2"),
         "fingerprints": ((320, 18, 5, 32), "|u1")}
W_GROUPS = {"P": (0,1,2,3,4), "R": (0,1,2,3,4), "N": (0,1,2,3), "F": (0,4,1,2)}
W_START = {"P": 0, "R": 5, "N": 10, "F": 14}
W_ORDERS = ("RNF", "RFN", "NRF", "NFR", "FRN", "FNR")
W_PAIRS = [(x,y,i) for x,y in ("PR", "RN", "RF", "NF") for i in W_GROUPS[y] if i in W_GROUPS[x]]
W_SIGNALS = ("action", "field", "effort", "cumulative", "alarm")


def width_decode(parent, packed):
    need(set(packed)==set(WIDTH), "Missing grouping measurements")
    for k,(shape,dt) in WIDTH.items():
        need(packed[k].shape==shape and packed[k].dtype.str==dt, "Wrong grouping array "+k)
    ok = ~parent["aborted"].astype(bool)
    for k in WIDTH:
        if k!="when":
            need(not packed[k][~ok].any(), "Measurements on an aborted block")
    t = packed["when"]
    need(np.all(t[~ok]==-2) and np.all((t[ok]==-1)|((t[ok]>0)&(t[ok]<=500))),
         "Wrong grouping discrepancy time")
    schedule = np.array([*W_GROUPS["R"],*W_GROUPS["N"],*W_GROUPS["F"]])
    values = {}
    for key in ("first","costs","code"):
        original = parent[key]
        bits = original[:,schedule].view(packed[key].dtype)
        reconstructed = np.bitwise_xor(packed[key],bits).view(original.dtype)
        values[key] = np.concatenate([original,reconstructed],axis=1)
    for label in "RNF":
        base = W_START[label]
        other = {k:v[:,base:base+len(W_GROUPS[label])] for k,v in values.items()}
        verify_charges(dict(**other,aborted=parent["aborted"]))
    return values


def width_risks(first):
    per_block, pooled = [], []
    for horizon in HORIZONS:
        bad = ((first>0)&(first<=horizon)).any(-1)
        failures = {"P":bad[:,:5].any(1), "R":bad[:,5:10].any(1),
                    "NF":bad[:,10:14].any(1)|bad[:,14]|bad[:,15]}
        for l,r in (("P","R"),("P","NF"),("R","NF")):
            failures["added_"+l+"_"+r] = failures[r]&~failures[l]
            failures["lost_"+l+"_"+r] = failures[l]&~failures[r]
        failures["zero_disagree"] = bad[:,10]!=bad[:,14]
        total = dict(horizon=horizon,blocks=320,starts=81920)
        columns = {}
        for k,f in failures.items():
            columns[k] = np.count_nonzero(f,axis=1)
            total[k] = int(np.count_nonzero(f))
            total[k+"_blocks"] = int(np.count_nonzero(columns[k]))
        pooled.append(total)
        for i,(ds,seed) in enumerate(ASSIGNED):
            per_block.append(dict(block=i,dataset=ds,training=seed,order=W_ORDERS[i%6],horizon=horizon,
                                  **{k:int(col[i]) for k,col in columns.items()}))
    return per_block,pooled


def width_signals(values, packed):
    summary, timing = [], []
    tick, prints = packed["when"],packed["fingerprints"]
    # If two histories agree through t, their relationship with a third
    # history agrees through t as well, including matched NaNs.
    for p in (0,1,2):
        m = tick[:,[i for i,(x,y,k) in enumerate(W_PAIRS) if x!="P" and k==p]]
        a,b,c = np.split(np.where(m<0,501,m),3,axis=1)
        need(np.all((a>=np.minimum(b,c))&(b>=np.minimum(a,c))&(c>=np.minimum(a,b))),
             "Inconsistent comparison triangle")
    for index,(l,r,p) in enumerate(W_PAIRS):
        i,j = (W_START[x]+W_GROUPS[x].index(p) for x in (l,r))
        dates = tick[:,index]
        u,v = values["first"][:,i],values["first"][:,j]
        earlier = np.minimum(np.where(u==-1,501,u),np.where(v==-1,501,v))
        changed = (dates[...,4,None]>0)&(dates[...,4,None]<=earlier)
        need(np.all((u==v)|changed) and np.all((values["code"][:,i]==values["code"][:,j])|changed[...,2]),
             "Unreported change of alarm")
        for col,name in enumerate(W_SIGNALS):
            key = dict(left=l,right=r,arm=POLICIES[p],signal=name)
            times = dates[...,col]
            equal = np.all(prints[:,i,col]==prints[:,j,col],axis=-1)
            seen = (times>0).any(-1)
            absent = (times==-2).all(-1)
            need(not (equal&seen).any(), "Equal fingerprints with unequal values")
            if col in (1,2,3):
                pos = 0 if col==3 else col
                x,y = (values["costs"][:,slot,:,:,pos] for slot in (i,j))
                unequal = (x!=y)&~(np.isnan(x)&np.isnan(y))
                pending = (times[:,None]<1)|(times[:,None]>np.array(HORIZONS)[None,:,None])
                need(not (pending&unequal).any(), "Unreported change of cost")
            bins = np.bincount((times.ravel()+2).astype(int))
            timing.extend(dict(**key,period=d-2,starts=int(n)) for d,n in enumerate(bins) if n>0)
            summary.append(dict(**key,starts=81920,changed=int(bins[3:].sum()),
                                changed_blocks=int(seen.sum()),missing=int(bins[0]),
                                same_bytes=int((equal&~absent).sum()),different_bytes=int((~equal&~absent).sum()),
                                missing_blocks=int(absent.sum()),earliest=int(times[times>0].min()) if seen.any() else None))
    return summary,timing


def width_prefixes(costs):
    rows = []
    for l,r,p in W_PAIRS:
        for col,name in enumerate(("paid","field","effort","gain","reference")):
            for j,horizon in enumerate(HORIZONS):
                pair = []
                for group in (l,r):
                    position = 0 if name=="reference" else W_GROUPS[group].index(p)
                    pair.append(costs[:,W_START[group]+position,j,:,col%4].astype(np.float64))
                x,y = pair
                bad_x,bad_y = np.isnan(x),np.isnan(y)
                changed = (x!=y)&~(bad_x&bad_y)
                valid = not (bad_x|bad_y).any()
                rows.append(dict(left=l,right=r,arm=POLICIES[p],horizon=horizon,metric=name,starts=x.size,
                                 changed=int(np.count_nonzero(changed)),
                                 changed_blocks=int(np.count_nonzero(np.any(changed,axis=1))),
                                 invalid=int((bad_x|bad_y).sum()),one_invalid=int((bad_x!=bad_y).sum()),
                                 left_mean=None if bad_x.any() else float(x.mean()),
                                 right_mean=None if bad_y.any() else float(y.mean()),
                                 difference=float((y-x).mean()) if valid else None,
                                 max_abs=float(np.max(np.abs(x-y))) if valid else None))
    return rows


def verify_width(parent,packed,report):
    values = width_decode(parent,packed)
    risk_blocks,risk_total = width_risks(values["first"])
    traces,timing = width_signals(values,packed)
    result = dict(risk_blocks=risk_blocks,risk=risk_total,trace=traces,timing=timing,
                  prefix=width_prefixes(values["costs"]))
    need(result.keys()==report.keys(), "Missing width table")
    for k,rows in result.items():
        need(len(rows)==len(report[k]), "Wrong length of "+k)
        for line,expected in zip(rows,report[k],strict=True):
            need(line.keys()==expected.keys(), "Grouping columns changed")
            for field,value in line.items():
                raw=expected[field]
                if isinstance(value,float):
                    need(math.isclose(float(raw),value,rel_tol=1.e-12,abs_tol=1.e-12),"Grouping value changed")
                else:
                    need(raw==("" if value is None else str(value)), "Grouping count or label changed")
    return result


def width_packet(path,parent,out):
    with np.load(path/"width.npz",allow_pickle=False) as z:
        need(len(z.files)==len(WIDTH),"Repeated width field")
        packed = {key:z[key] for key in z.files}
    report = json.loads((path/"width.json").read_bytes())
    result = verify_width(parent,packed,report)
    if out:
        (out/"width.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print("Verified sixteen technical comparisons on 320 blocks at five horizons")
    print("H500 failures by grouping", {k:result["risk"][-1][k] for k in ("P","R","NF")})


def metadata(path):
    files = ["panels.npz","risk.json","reference.csv"]
    if (path/"width.npz").exists() or (path/"width.json").exists():
        files.extend(["width.npz","width.json"])
    hashes = {k: sha256((path/k).read_bytes()).hexdigest() for k in files}
    return dict(assignment=ASSIGNED, arms=list(POLICIES), horizons=list(HORIZONS), events=list(EVENTS[:-1]),
                charges=["paid", "state", "effort", "gain"], splits=list(SPLITS), sizes=SPLITS, sha256=hashes)


def main(path, out=None):
    design_check()
    need(json.loads((path/"inventory.json").read_bytes()) == metadata(path), "Unexpected packet")
    with np.load(path/"panels.npz", allow_pickle=False) as z:
        need(len(z.files) == len(DESIGN), "Duplicate arrays")
        data = {k: z[k] for k in z.files}
    reference = json.loads((path/"risk.json").read_bytes())
    actual, indicators = risk(data)
    limit = actual["precision"]
    need(abs(limit["upper95"]-reference["precision"]["upper95"]) < 1.e-15, "Wrong upper limit")
    reference["precision"]["upper95"] = limit["upper95"]
    need(reference == actual, "Event counts, first times or confidence bound changed")
    values = intervals(estimates(data, indicators))
    compare(path/"reference.csv", values)
    if out:
        out.mkdir(exist_ok=False, parents=True)
        dump(out/"recomputed.csv", values)
        (out/"risk.json").write_bytes((json.dumps(actual, indent=2)+"\n").encode())
    if (path/"width.npz").exists():
        width_packet(path,data,out)
    print("Verified", len(values), "paired and single-policy summaries with 20000 draws")
    print("Failed starts", limit["failures"], "of 81920. Blocks affected", limit["affected"], "of 320")
    print("Upper 95% limit", limit["rounded_20"], "strictly below 1%", limit["below_one_percent"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--design-only",action="store_true",help="Check hypothetical outcomes before loading data")
    args=cli.parse_args()
    if args.design_only:
        design_check()
        print("Verified the all-clean cluster scenarios and the 51 and 57 label boundaries")
    else:
        main(Path(__file__).resolve().parent, args.out)
