"""Recalculate the one-period factorial accounting with paired whole-block intervals."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pde_wm import wave10_crossing as cr, wave10_veto as s
from pde_wm.wave10.common import sha
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import counts, complete_mean, DEFAULT_SEED, BOOTSTRAP
from pde_wm.wave10_galerkin import require
from scripts import export_wave10_veto as parent, replay_wave10_crossing as replay

N = s.N
BLOCKS = len(s.BLOCKS)
TOTAL = N*BLOCKS
CLOCKS = ("native", "half")


def read(folder, parents):
    """Bind each public snapshot to its veto export and deterministic time rule."""
    doc = parent.read(folder/"manifest.json")
    require(doc["protocol"] == replay.PROTOCOL and doc["cases"] == list(map(list, cr.CASES))
            and doc["policies"] == list(cr.POLICIES) and doc["times"] == list(cr.TIMES)
            and doc["sha256"] == sha(folder/"trials.zip") and len(doc["records"]) == 192,
            "Unexpected public intervention archive")
    jobs = {r["configuration"]["experiment_id"]: r for r in parent.records(parents)}
    require(len(jobs) == 192, "Missing parent assignments")
    examples = {}
    with zipfile.ZipFile(folder/"trials.zip") as z:
        remaining = set(z.namelist())
        require(len(remaining) == len(z.infolist()), "Repeated public object")
        for j, (c, receipt) in enumerate(zip(replay.reg.tasks(), doc["records"], strict=True)):
            r = jobs.pop(c["experiment_id"])
            b = receipt["binding"]
            require(b == replay.binding(r, doc["source"], b["device"])
                    and 0 <= receipt["batch_retry"] <= 4*N
                    and receipt["elapsed"] > 0. and parent.check.sha(receipt["raw"]),
                    "Changed source, roster or parent")
            name = f"jobs/{j:03d}.npz"
            payload = z.read(name)
            remaining.remove(name)
            require(hashlib.sha256(payload).hexdigest() == receipt["result"], "Changed cost ledger")
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                a = dict(data)
            replay.validate_record(a, r)
            for i, (k, tag, start) in enumerate(a["index"]):
                key = "_".join((c["env"], c["scheme"], cr.POLICIES[k], cr.TIMES[tag]))
                if key in examples or not a["ok"][i]:
                    continue
                examples[key] = dict(job=j, row=i, start=int(start))
                file = f"fields/{key}.npy"
                q = np.load(io.BytesIO(z.read(file)), allow_pickle=False)
                remaining.remove(file)
                cutoff = c["physics"]["cutoff"]
                require(q.shape == (4, 2*cutoff+1, cutoff+1) and q.dtype == np.dtype("<c16")
                        and replay.payload_hash(q) == a["field_sha256"][i].decode(), "Wrong snapshot")
            yield c, receipt, a
        require(not jobs and not remaining and doc["examples"] == examples, "Wrong example selection")


def blocks(c, receipt, a):
    """Put every row back in its assigned slot. Extra axes are cases and cost components."""
    status = receipt["binding"]["status"]
    arms, tags, starts = a["index"].T
    for k, policy in enumerate(cr.POLICIES):
        meta = status[policy]
        first = np.asarray(meta["first"], dtype=int)
        intact = np.asarray(meta["intact"])
        strict = np.asarray(meta["strict"])
        require(np.all(~strict | ((first > 1) & intact)), "Strict losses must have witnesses")
        for tag, label in enumerate(cr.TIMES):
            keep = (arms == k) & (tags == tag)
            ix = starts[keep]
            eligible = first > 0 if tag == 0 else intact
            require(np.array_equal(ix, np.flatnonzero(eligible)), "Lost timing slot")
            record = dict(intact=intact, strict=strict, eligible=eligible)
            for name in ("period", "ok", "reference", "costs", "incoming", "prefix"):
                x = a[name][keep]
                field = np.full((N, *x.shape[1:]), False if name == "ok" else np.nan,
                                dtype=bool if name == "ok" else float)
                field[ix] = x
                record[name] = field
            yield (c["env"], c["scheme"], policy, label), record


def worlds(group):
    """Discrete comparisons are made before reductions. Keep invalid signs masked."""
    q = group["costs"]
    out = {}
    for law in cr.WORLDS:
        pair = q[:, [cr.CASES.index((law, t)) for t in CLOCKS]]
        u, x, p = np.moveaxis(pair, -1, 0)
        take = cr.gate(pair)
        paid = np.where(take, p, x)
        tol = 1.e-9*np.maximum(1., np.abs(pair).max(axis=-1))
        good = np.isfinite(pair).all(axis=-1) & group["ok"][:, None]
        out[law] = dict(free=x-u, paid=paid-u, take=take, tolerance=tol, good=good)
    return out


def signs(value, tol):
    # Column zero uses the parent step size. Column one halves that size.
    x, y = value.T
    lifted = np.all(value > tol, axis=1)
    below = np.all(value < -tol, axis=1)
    return dict(up=x > 0, half_up=y > 0, clear=lifted, negative=below,
                not_clear=np.all(value <= tol, axis=1),
                near=np.all(np.abs(value) <= tol, axis=1))


def category(base, alt, field, eligible):
    """Full-denominator binary events. A sign with an unusable trial never earns a count."""
    ref, changed = base[field], alt[field]
    a = signs(ref, base["tolerance"])
    b = signs(changed, alt["tolerance"])
    valid = eligible & base["good"][:, 0] & alt["good"][:, 0]
    both = valid & base["good"][:, 1] & alt["good"][:, 1]
    return dict(
        valid=valid, both=both, full_positive=valid & a["up"], positive=valid & b["up"],
        removed=valid & a["up"] & ~b["up"], introduced=valid & ~a["up"] & b["up"],
        persisted=valid & a["up"] & b["up"],
        half_positive=both & b["half_up"], clock_disagrees=both & (b["up"] != b["half_up"]),
        clear_full=both & a["clear"], clear=both & b["clear"],
        clear_removed=both & a["clear"] & b["not_clear"],
        clear_introduced=both & a["not_clear"] & b["clear"],
        clear_reversed=both & a["clear"] & b["negative"],
        clear_persisted=both & a["clear"] & b["clear"],
        negative=both & b["negative"], near=both & b["near"])


def endpoints(group, label):
    """All paths stay in the denominator, including a path outside the selected event."""
    selected = group["eligible"] if label != "strict" else group["strict"]
    require(np.all(~selected | group["eligible"]), "Invalid intersection")
    incoming = group["reference"][:, 0] >= group["reference"][:, 1]
    trials = worlds(group)
    base = trials["AVF"]
    out = []
    for law, alt in trials.items():
        for field in ("free", "paid"):
            flags = category(base, alt, field, selected)
            valid, both = flags["valid"], flags["both"]
            original, accepted = base["take"][:, 0], alt["take"][:, 0]
            flags.update(eligible=selected, ordered=selected & incoming,
                         ordered_excess=flags["positive"] & incoming,
                         missing_replay=selected & ~group["ok"], invalid=selected & ~valid,
                         invalid_pair=selected & ~both,
                         accepted=valid & accepted,
                         new_accept=valid & accepted & ~original,
                         new_veto=valid & ~accepted & original,
                         choice_disagrees=both & (accepted != alt["take"][:, 1]))
            require(np.array_equal(flags["full_positive"], flags["removed"] | flags["persisted"])
                    and np.array_equal(flags["positive"], flags["introduced"] | flags["persisted"])
                    and np.all(~flags["clear_reversed"] | flags["clear_removed"]),
                    "Inconsistent sign change")
            old, new = base[field][:, 0], alt[field][:, 0]
            def average(x):
                return complete_mean(x[selected]) if np.all(~selected | valid) else None
            out.append((dict(timing=label, law=law, endpoint=field,
                             full_mean=average(old), alternative_mean=average(new),
                             mean_change=average(new-old)), flags))
    return out


def interval_rows(parts):
    """Pointwise percentiles from the same 20,000 whole-block draws across contrasts."""
    if not parts:
        return []
    keys = tuple(parts[0][1])
    require(all(tuple(d) == keys for _, d in parts), "Different event lists")
    out = []
    for offset in range(0, len(parts), 4):
        batch = parts[offset:offset+4]
        x = np.asarray([[d[k] for k in keys] for _, d in batch], dtype=bool)
        require(x.shape == (len(batch), len(keys), TOTAL), "Missing events or blocks")
        by_block = x.reshape(-1, BLOCKS, N).sum(axis=-1, dtype=float)
        # Integer-valued matrix products, exactly represented at this scale.
        draws = by_block @ counts(BLOCKS, BOOTSTRAP, DEFAULT_SEED).T.astype(float)
        lo, hi = np.quantile(draws, [.025, .975], axis=1).reshape(2, len(batch), len(keys))/TOTAL
        for i, (meta, flags) in enumerate(batch):
            row = dict(**meta, assigned=TOTAL)
            for j, k in enumerate(keys):
                n = int(flags[k].sum())
                row.update({k: n, k+"_lo": float(lo[i, j]), k+"_hi": float(hi[i, j])})
            out.append(row)
    return out


def maximum(values):
    v = values[np.isfinite(values)]
    return float(v.max()) if v.size else None


def numerical(group):
    """Check inviscid free conservation, linear formulas, and prefix agreement."""
    ok = group["ok"]
    q = group["costs"][ok]
    stats = dict(assigned=len(ok), intact=int(group["intact"].sum()),
                 selected=int(group["eligible"].sum()), passed=int(ok.sum()),
                 strict=int(group["strict"].sum()),
                 prefix_max=maximum(group["prefix"][:, 0]),
                 prefix_scaled_max=maximum(group["prefix"][:, 1]),
                 prefix_not_bitwise=int((group["prefix"][:, 2] > 0).sum()),
                 incoming_max=maximum(np.abs(group["incoming"]-group["reference"][:, :2])),
                 original_max=maximum(np.abs(group["costs"][:, cr.BASE]-group["reference"][:, 2:])))
    for i, clock in enumerate(CLOCKS):
        def measured(law):
            return q[:, cr.CASES.index((law, clock))]
        # No viscous or external term. Only the unactuated columns conserve energy.
        defect = measured("A")[:, :2]-group["incoming"][ok]
        stats[clock+"_inviscid_max"] = maximum(np.abs(defect))
        stats[clock+"_inviscid_invalid"] = int((~np.isfinite(defect).all(-1)).sum())
        linear = np.stack([measured(law)-q[:, cr.CASES.index((law, "exact"))]
                           for law in cr.WORLDS[:4]], axis=1)
        stats[clock+"_linear_max"] = maximum(np.abs(linear))
        stats[clock+"_linear_invalid"] = int((~np.isfinite(linear).all(axis=-1)).sum())
    return stats


def summarize(folder, parents, out):
    pieces = defaultdict(dict)
    retry = 0
    for c, receipt, a in read(folder, parents):
        retry += int(receipt["batch_retry"] > 0)
        for key, block in blocks(c, receipt, a):
            require(c["ds"] not in pieces[key], "Repeated block")
            pieces[key][c["ds"]] = block
    order = [b[2] for b in s.BLOCKS]
    require(len(pieces) == 2*3*2*2, "Incomplete set of groups")
    tables, rows = [], []
    for key, items in sorted(pieces.items()):
        env, scheme, policy, label = key
        require(set(items) == set(order), "Missing start group")
        group = {k: np.concatenate([items[d][k] for d in order]) for k in items[order[0]]}
        tags = dict(env=env, scheme=scheme, policy=policy)
        tables.append(dict(**tags, timing=label, **numerical(group)))
        parts = endpoints(group, label)
        if label == "first":
            parts += endpoints(group, "strict")
        rows.extend(dict(**tags, **r) for r in interval_rows(parts))
    count = sum(t["passed"] for t in tables)
    report = dict(blocks=BLOCKS, starts_per_block=N, paths=TOTAL*2*3*2,
                  periods=sum(t["selected"] for t in tables), passed=count, batch_reruns=retry,
                  trials_per_period=len(cr.CASES), branches_per_trial=3,
                  interval_denominator=TOTAL, bootstrap=BOOTSTRAP, seed=DEFAULT_SEED,
                  events=len(rows), groups=len(tables))
    require(len(rows) == 576 and len(tables) == 24, "Dropped factorial results")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"checks.csv", tables)
    write_csv(out/"interventions.csv", rows)
    (out/"summary.json").write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    print(report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=replay.PUBLIC)
    cli.add_argument("--parents", type=Path, default=parent.DEST)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    summarize(args.input, args.parents, args.out or args.input)
