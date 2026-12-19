"""Check one-period interventions using conservative fluxes on alternate grids.

Python 3.11, NumPy 1.26.4. No trained models, accelerator or input generator.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np

LAWS = ("none", "F", "V", "VF", "A", "AF", "AV", "AVF")
STEPS = ("native", "half", "exact")
CASES = [(name, rule) for rule in STEPS for name in LAWS if rule != "exact" or "A" not in name]
POLICIES = ("contrast_veto", "oracle_veto")
GRIDS = ("low", "wide", "fine")
TASKS = ("jets", "turb")
TIMES = ("first", "50")
BLOCKS, WIDTH, H = 32, 64, 500


def need(value, message):
    if not value:
        raise ValueError(message)


def constants(env, scheme):
    need(env in TASKS and scheme in GRIDS, "Unexpected law")
    nu, period, count = (1/100, .05, 10) if env == "jets" else (1/1000, .1, 40)
    return nu, period, count*(2 if scheme == "fine" else 1), (21 if scheme == "low" else 42)


def wave_numbers(k):
    return np.arange(k+1)[None, :], np.r_[0:k+1, -k:0][:, None]


def enstrophy(w):
    # The two sides of each nonzero horizontal frequency have equal energy.
    return np.sum(np.abs(w[..., 1:])**2, axis=(-1, -2))+.5*np.sum(np.abs(w[..., 0])**2, axis=-1)


def nonlinear(w, n):
    """Differentiate the vorticity flux in the two coordinate directions."""
    k = w.shape[-1]-1
    need(n > 3*k and w.shape[-2] == 2*k+1, "Insufficient convolution grid")
    x, y = wave_numbers(k)
    psi = w/np.maximum(1, x*x+y*y)
    coeff = np.stack((w, 1j*y*psi, -1j*x*psi))
    padded = np.zeros((*coeff.shape[:-2], n, n//2+1), dtype=complex)
    iy = y[:, 0]
    padded[..., iy, :k+1] = coeff
    omega, u, v = np.fft.irfft2(padded, s=(n,n), axes=(-2,-1), norm="forward")
    fx, fy = np.fft.rfft2(np.stack((u*omega, v*omega)), axes=(-2,-1), norm="forward")[..., iy, :k+1]
    return -1j*(x*fx+y*fy)


def linear(w, load, rate, period, count):
    """Integrate the affine linear ODE by a single multiplier and input response."""
    if count == 0:
        response = np.full_like(rate, period, dtype=float)
        np.divide(np.expm1(period*rate), rate, where=rate != 0., out=response)
    else:
        dt = period/count
        z = rate*dt
        sub = dt*(1+z*(.5+z*(1/6+z/24)))
        response = np.zeros_like(sub)
        for _ in range(count):
            response += sub*(1+rate*response)
    return w+response*(rate*w+load)


def physical_replay(fields, fee, nu, period, count):
    """Three branches, eight physical laws, two clocks and four exact linear solutions."""
    k = fields.shape[-1]-1
    need(fields.shape == (4, 2*k+1, k+1) and k > 0, "Bad input")
    need(np.isfinite(fields).all() and np.max(np.abs(fields[:, 0, 0])) < 1.e-12, "Mean mode")
    n = {21: 72, 42: 135}.get(k, 4*k+1)
    x, y = wave_numbers(k)
    rate = -nu*(x**2+y**2)
    zero = np.zeros_like(rate)
    z, controlled, drive, actuator = fields
    start = np.stack((z, controlled, controlled))
    commands = np.stack((zero, zero, actuator))
    result = []
    for law, rule in CASES:
        load = commands + (drive if "F" in law else 0.)
        visc = rate if "V" in law else zero
        steps = {"native": count, "half": 2*count, "exact": 0}[rule]
        if "A" in law:
            dt = period/steps
            def slope(w):
                return nonlinear(w, n)+visc*w+load
            w = start
            for _ in range(steps):
                a = dt*slope(w)
                b = dt*slope(w+a/2)
                c = dt*slope(w+b/2)
                d = dt*slope(w+c)
                w = w+(a+2*b+2*c+d)/6
        else:
            w = linear(start, load, visc, period, steps)
        result.append(enstrophy(w)+np.array([0., 0., fee]))
    return enstrophy(fields[:2]), np.array(result)


def exercise(item):
    key, env, scheme, fields, fee, incoming, target = item
    nu, period, steps, k = constants(env, scheme)
    need(fields.shape == (4, 2*k+1, k+1), "Bad retained box")
    initial, predicted = physical_replay(fields, fee, nu, period, steps)
    need(np.allclose(initial, incoming, atol=2.e-11, rtol=2.e-11), "Incoming mismatch "+key)
    need(np.allclose(predicted, target, rtol=2.e-11, atol=2.e-11, equal_nan=True),
         "Independent integration differs for "+key)
    err = np.abs(predicted-target)
    good = np.isfinite(err)
    return key, dict(entries=int(good.sum()), max_abs=float(err[good].max(initial=0.)),
                     max_scaled=float((err[good]/(1.+np.abs(target[good]))).max(initial=0.)))


def flags(c):
    z, x, p = np.moveaxis(c, -1, 0)
    finite = np.isfinite(c).all(-1)
    threshold = 1.e-9*np.maximum(1., abs(c).max(-1))
    # Subtract the two costs directly before applying the veto tolerance.
    diff = x-p
    choose = finite & (diff > 1.e-9*np.maximum(1., np.maximum(p, x)))
    return dict(free=x-z, paid=np.where(choose, p, x)-z, accepted=choose,
                finite=finite, threshold=threshold)


def read(directory):
    meta = json.loads((directory/"inventory.json").read_text(encoding="utf8"))
    for file in ("trials.zip", "interventions.csv", "crossing.py", "README.md"):
        need(sha256((directory/file).read_bytes()).hexdigest() == meta["sha256"][file], "Digest "+file)
    jobs = meta["jobs"]
    need(len(jobs) == 192 and meta["cases"] == list(map(list, CASES)), "Incomplete assignments")
    examples = {}
    groups = {}
    with zipfile.ZipFile(directory/"trials.zip") as z:
        names = set(z.namelist())
        need(len(names) == len(z.infolist()), "Repeated file")
        for j, r in enumerate(jobs):
            env = TASKS[j % 2]
            scheme = GRIDS[j//64]
            block = (j//2) % BLOCKS
            need((r["env"], r["scheme"], r["block"]) == (env, scheme, block), "Unexpected assignment")
            file = f"jobs/{j:03d}.npz"
            payload = z.read(file)
            names.remove(file)
            need(sha256(payload).hexdigest() == r["sha256"], "Wrong trial table")
            with np.load(io.BytesIO(payload), allow_pickle=False) as f:
                a = dict(f)
            cursor = 0
            ok = a["ok"]
            # Incoming energies and the three reference branches must all agree.
            ref = a["reference"]
            full = a["costs"][:, CASES.index(("AVF", "native"))]
            observed = np.hstack((a["incoming"], full))
            need(a["costs"].shape == (len(ref), 20, 3) and ok.shape == (len(ref),), "Wrong costs")
            p = .01*np.sum(a["proposal"]*a["proposal"], axis=1)/8.
            need(np.allclose(p, a["fee"], rtol=2.e-15, atol=1.e-18), "Wrong fee")
            order = flags(ref[:, 2:])
            current = flags(full)
            need(np.array_equal(order["accepted"], a["accepted"]), "Original selection")
            same = np.isclose(observed, ref, atol=2.e-11, rtol=2.e-11).all(1)
            same &= a["prefix"][:, 1] <= 1.
            same &= current["accepted"] == a["accepted"]
            same &= (ref[:, 0] >= ref[:, 1]) == (observed[:, 0] >= observed[:, 1])
            for field in ("free", "paid"):
                same &= (current[field] > 0.) == (order[field] > 0.)
            need(np.array_equal(same, ok), "Unexplained replay mask")
            for ki, policy in enumerate(POLICIES):
                row = r["status"][policy]
                first, strict = np.array(row["first"]), np.array(row["strict"])
                intact = np.array(row["intact"])
                need(first.shape == strict.shape == intact.shape == (WIDTH,), "Length of eligibility vector")
                need(np.all((first == -1) | (intact & (first > 1) & (first <= H))) and
                     np.all(~strict | (first > 1)), "Invalid witness")
                for ti, timing in enumerate(TIMES):
                    eligible = first > 0 if ti == 0 else intact
                    expected = np.flatnonzero(eligible)
                    at = np.arange(cursor, cursor+len(expected))
                    cursor += len(expected)
                    index = a["index"][at]
                    need(np.all(index[:, 0] == ki) and np.all(index[:, 1] == ti)
                         and np.array_equal(index[:, 2], expected), "Missing start or label")
                    need(np.all(a["period"][at] == (first[expected] if ti == 0 else 50)),
                         "Shift in time of intervention")
                    if ti == 0:
                        need(np.all(ref[at, 0] >= ref[at, 1]) and np.all(order["paid"][at] > 0)
                             and np.all(order["free"][at] >= order["paid"][at]), "Wrong order")
                    name = "_".join([env, scheme, policy, timing])
                    valid = at[ok[at]]
                    if len(valid) and name not in examples:
                        i = valid[0]
                        fieldfile = f"fields/{name}.npy"
                        series = np.load(io.BytesIO(z.read(fieldfile)), allow_pickle=False)
                        names.remove(fieldfile)
                        need(sha256(series.tobytes()).hexdigest() == a["field_sha256"][i].decode(),
                             "Wrong first eligible input")
                        examples[name] = (name, env, scheme, series, a["fee"][i], a["incoming"][i],
                                          a["costs"][i])
                    for label in ((timing, "strict") if ti == 0 else (timing,)):
                        chosen = at[strict[expected]] if label == "strict" else at
                        key = (env, scheme, policy, label)
                        groups.setdefault(key, []).append((ok[chosen], a["costs"][chosen],
                                                          ref[chosen, 0] >= ref[chosen, 1]))
            need(cursor == len(ref), "Additional snapshot")
        need(not names, "Unused payload")
    return groups, list(examples.values())


def basis(c, endpoint):
    """Produce native, refined, separated, nonpositive, negative and unresolved events."""
    v = flags(c)
    e = v[endpoint]
    above = e > v["threshold"]
    below = e < -v["threshold"]
    return dict(native=v["finite"][:, 0], both=v["finite"].all(-1), up=e[:, 0] > 0,
                half=e[:, 1] > 0, lift=above.all(-1), absent=~above.any(-1),
                down=below.all(-1), tie=~above.any(-1) & ~below.any(-1),
                take=v["accepted"][:, 0], clock=v["accepted"][:, 0] != v["accepted"][:, 1],
                value=e[:, 0])


def events(data, law, field):
    v = np.concatenate([a for a, _, _ in data])
    c = np.concatenate([b for _, b, _ in data])
    ordered = np.concatenate([d for _, _, d in data])
    def comparison(name):
        return basis(c[:, [CASES.index((name, step)) for step in STEPS[:2]]], field)
    a, b = comparison("AVF"), comparison(law)
    ok = v & a["native"] & b["native"]
    both = v & a["both"] & b["both"]
    flags = dict(valid=ok, both=both, positive=ok & b["up"], full_positive=ok & a["up"],
                 removed=ok & (a["up"] > b["up"]), introduced=ok & (a["up"] < b["up"]),
                 persisted=ok & a["up"] & b["up"], half_positive=both & b["half"],
                 clock_disagrees=both & (b["half"] != b["up"]),
                 clear_full=both & a["lift"], clear=both & b["lift"],
                 clear_removed=both & a["lift"] & b["absent"],
                 clear_introduced=both & b["lift"] & a["absent"],
                 clear_reversed=both & a["lift"] & b["down"],
                 clear_persisted=both & a["lift"] & b["lift"], negative=both & b["down"],
                 near=both & b["tie"], eligible=np.ones(len(c), bool), ordered=ordered,
                 ordered_excess=ok & ordered & b["up"], missing_replay=~v, invalid=~ok,
                 invalid_pair=~both, accepted=ok & b["take"], new_accept=ok & (b["take"] > a["take"]),
                 new_veto=ok & (b["take"] < a["take"]), choice_disagrees=both & b["clock"])
    ids = np.repeat(np.arange(BLOCKS), [len(d[0]) for d in data])
    freq = {k: np.bincount(ids[mask], minlength=BLOCKS) for k, mask in flags.items()}
    values = {"full_mean": a["value"], "alternative_mean": b["value"],
              "mean_change": b["value"]-a["value"]}
    means = {k: float(np.mean(vals)) if len(v) and ok.all() else None for k, vals in values.items()}
    return freq, means


def verify_intervals(folder, groups):
    path = folder/"interventions.csv"
    rng = np.random.default_rng(20261217)
    labels = rng.integers(0, BLOCKS, size=(20000, BLOCKS))
    weights = np.stack([(labels == b).sum(1) for b in range(BLOCKS)], axis=1).astype(float)
    need(len(groups) == 36 and all(len(v) == BLOCKS for v in groups.values()), "Missing block")
    expected = {(*g, name, endpoint) for g in groups for name in LAWS for endpoint in ("free", "paid")}
    results = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[q] for q in ("env", "scheme", "policy", "timing", "law", "endpoint"))
            need(key in expected and int(row["assigned"]) == BLOCKS*WIDTH, "Duplicate row or new assignment")
            expected.remove(key)
            tally, means = events(groups[key[:4]], *key[4:])
            for col, mu in means.items():
                ok = row[col] == "" if mu is None else np.isclose(float(row[col]), mu,
                                                                  rtol=1.e-12, atol=1.e-12)
                need(ok, "Paired mean differs "+str((key, col)))
            for col, x in tally.items():
                need(int(row[col]) == x.sum(), "Count differs "+str((key, col)))
                results.append((x, (float(row[col+"_lo"]), float(row[col+"_hi"]))))
    need(not expected, "Missing comparisons")
    # Discrete totals are integers before dividing by the common denominator.
    for i in range(0, len(results), 100):
        totals, ci = zip(*results[i:i+100])
        boot = np.asarray(totals, dtype=float) @ weights.T
        q = np.percentile(boot, [2.5, 97.5], axis=1).T/(BLOCKS*WIDTH)
        need(np.allclose(q, ci, rtol=0., atol=2.e-14), "Changed interval")
    return len(results)


def corner_masks(valid, x, endpoint):
    """Classify each sign vector by all eight literals before counting."""
    trial = flags(x[:, :16].reshape(-1,2,8,3))
    up = (trial[endpoint] > trial["threshold"]).all(axis=1)
    down = (trial[endpoint] < -trial["threshold"]).all(axis=1)
    good = valid & trial["finite"].all(axis=(1,2))
    ready = good & np.logical_xor(up, down).all(axis=1)
    codes = np.packbits(up, bitorder="little", axis=1)[:,0]
    sets = dict(eligible=np.ones(len(x),bool), missing=~good, ambiguous=good & ~ready, complete=ready,
                always=ready & up.all(1), never=ready & down.all(1))
    n_terms = np.zeros(len(x), int)
    for term in "FVA":
        zeros = [k for k, law in enumerate(LAWS) if term not in law]
        ones = [LAWS.index("".join(t for t in "AVF" if t in LAWS[k] or t == term)) for k in zeros]
        increase = down[:,zeros] & up[:,ones]
        decrease = up[:,zeros] & down[:,ones]
        change = np.any(increase | decrease, axis=1)
        n_terms += change
        sets[term+"_determines"] = ready & increase.all(1)
        sets[term+"_opposite"] = ready & decrease.all(1)
        sets[term+"_matters"] = ready & change
        sets[term+"_mixed"] = ready & increase.any(1) & decrease.any(1)
    sets["multi"] = ready & (n_terms >= 2)
    return sets, np.bincount(codes[ready], minlength=256)


def segments(valid, x, endpoint, visc):
    left, right = (x[:, 18+j] if visc else x[:,16+j] for j in range(2))
    good = valid & np.isfinite(left).all(1) & np.isfinite(right).all(1)
    last = 3 if endpoint == "paid" else 2
    a, b = [q[:,1:last]-q[:,0:1] for q in (left, right)]
    scale = np.maximum(1., np.maximum(abs(left).max(1),abs(right).max(1)))*1.e-9

    def classify(v):
        m = v.min(1)
        return np.where(m>scale,1,np.where(m < -2.*scale,-1,0))

    l, r = classify(a), classify(b)
    upward = good & (l == -1) & (r == 1)
    downward = good & (l == 1) & (r == -1)
    below = good & (l == -1) & (r == -1)
    both = good & (l == 1) & (r == 1)
    counts = dict(eligible=np.ones(len(x),bool), unavailable=~good, ambiguous=good & (l*r == 0),
                  upward=upward, downward=downward, both_positive=both, both_negative=below)
    # Intersection of the open half-intervals where each candidate exceeds the reference.
    lower, upper = np.zeros(len(a)), np.ones(len(a))
    feasible = below.copy()
    for first, last in zip(a.T, b.T, strict=True):
        slope = last-first
        root = np.divide(scale-first, slope, out=np.zeros(len(a)), where=slope!=0)
        feasible &= np.maximum(first,last) > scale
        lower = np.where(slope>0, np.maximum(root,lower), lower)
        upper = np.where(slope<0, np.minimum(root,upper), upper)
    counts["interior_only"] = feasible & (lower < upper)
    for j in range(1,4):
        k = classify((a*(4-j)+b*j)*.25)
        counts[f"positive_{j}"] = good & (k == 1)
        counts[f"negative_{j}"] = good & (k == -1)

    def bisect(delta):
        start, finish = a[upward], b[upward]
        lo, hi = np.zeros(len(start)), np.ones(len(start))
        for _ in range(56):
            mid = (lo+hi)/2
            value = ((1-mid[:,None])*start+mid[:,None]*finish).min(1)
            above = value >= delta*scale[upward]
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid)
        return .5*(lo+hi)

    stats = dict.fromkeys(["q25","median","q75","max_band"])
    if upward.any():
        middle = bisect(0)
        stats["q25"], stats["median"], stats["q75"] = map(float,np.percentile(middle,[25,50,75]))
        stats["max_band"] = float(np.max(bisect(1)-bisect(-2)))
    return counts, stats


def posthoc(folder, groups):
    published = json.loads((folder/"inventory.json").read_bytes())["posthoc"]
    fields = ("env","scheme","policy","timing","endpoint")
    def keys(table):
        extra = ("viscosity",) if table == "amplitudes" else ()
        items = {tuple(r[k] for k in fields+extra): r for r in published[table]}
        need(len(items) == len(published[table]), "Duplicate secondary comparison")
        return items
    truth, levels, masks = (keys(k) for k in ("truth", "amplitudes", "patterns"))
    totals = []
    def check(row, events, ids):
        need(int(row["assigned"]) == 2048, "Wrong assignment total")
        for name, indicator in events.items():
            vec = np.bincount(ids[indicator], minlength=BLOCKS)
            need(int(row[name]) == int(vec.sum()), "Different event count "+name)
            totals.append((vec, [float(row[name+k]) for k in ("_lo","_hi")]))
    for group, blocks in groups.items():
        labels = np.repeat(np.arange(BLOCKS), [len(k[0]) for k in blocks])
        good, costs = (np.concatenate([b[k] for b in blocks]) for k in (0,1))
        for name in ("free", "paid"):
            key = (*group, name)
            d, hist = corner_masks(good, costs, name)
            record = masks.pop(key)
            need(all(int(record[f"mask_{i:03d}"]) == n for i, n in enumerate(hist)), "Truth table differs")
            check(truth.pop(key), d, labels)
            for visc in ("0","1"):
                row = levels.pop((*key,visc))
                bits, quantiles = segments(good, costs, name, visc=="1")
                check(row, bits, labels)
                for label, value in quantiles.items():
                    need((value is None and row[label] == "") or (value is not None and
                         abs(float(row[label])-value) <= 5.e-13), "Drive threshold differs")
    need(not truth and not levels and not masks and len(totals)==3384, "Secondary coverage")
    sampled = np.random.default_rng(20261217).integers(32,size=(20000,32))
    for start in range(0, len(totals), 24):
        values, bands = zip(*totals[start:start+24])
        # Draw the 32 block counts jointly before dividing by the full assignment.
        draws = np.take(np.stack(values).astype(np.int16), sampled, axis=1).sum(2)
        need(np.allclose(np.quantile(draws,[.025,.975],axis=1).T/2048, bands, atol=2.e-14, rtol=0.),
             "Secondary interval mismatch")
    return len(totals)


def check(folder, workers=1, stats_only=False):
    groups, samples = read(folder)
    count = verify_intervals(folder, groups)
    print("Matched", count, "event counts and whole-block intervals", flush=True)
    extra = posthoc(folder, groups)
    print("Checked", extra, "additional descriptive intervals at matched starts", flush=True)
    if stats_only:
        return dict(intervals=count, posthoc=extra)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(samples) or 1)) as pool:
            reports = dict(pool.map(exercise, samples))
    else:
        reports = dict(exercise(item) for item in samples)
    size = sum(r["entries"] for r in reports.values())
    peak = max((r["max_abs"] for r in reports.values()), default=None)
    print("Reintegrated", len(samples), "examples,", size,
          "finite charges, largest absolute difference", peak, flush=True)
    return dict(intervals=count, posthoc=extra, physical_replay=reports)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--statistics-only", action="store_true")
    cli.add_argument("--out", type=Path, default=None)
    args = cli.parse_args()
    result = check(Path(__file__).resolve().parent, args.workers, args.statistics_only)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
