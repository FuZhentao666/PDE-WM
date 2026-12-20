"""Resolve a signed pulse excess, then test a distinct pre-switch prediction.

Part I reads only the public development reduction. Part II uses independent
CPU probes, no controller weights and no simulation inputs from a blind panel.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import risk_impulse as cpu
else:
    import risk_impulse as cpu

ROOT = Path(__file__).resolve().parents[3]
PUBLIC = ROOT/"results/wave10_risk/trees"
BITS = (0, 1, 2, 3, 4, 6, 8, 10, 12, 16)
RELATIVE = (1.e-6, 1.e-5, 1.e-4, 1.e-3, .01, .05, .1)
GUARD = 1.e-10
ARC = .4*math.pi
KAPPA = -math.sin(ARC)/ARC
CONTRASTS = ("jump_minus_phase_hold", "jump_minus_half", "half_minus_phase_hold")
SEEDS = (850927229, 860929237)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _num(v):
    return float(v) if np.isfinite(v) else None


def _proportion(count, total):
    return count/total if total else None


def arc(p, r):
    """Extrema of p cos(theta) + r sin(theta) on [pi-a, pi+a]."""
    need(np.isfinite([p, r]).all(), "Invalid projection")
    c, s = math.cos(ARC), math.sin(ARC)
    mag = math.hypot(p, r)
    lo = -mag if p >= c*mag else -c*p-s*abs(r)
    hi = mag if -p >= c*mag else -c*p+s*abs(r)
    return lo, hi


def direction(phi):
    a, b = phi
    return np.array([math.cos(a), math.sin(a), math.cos(b), math.sin(b)])


def switch_range(g, phi, which):
    """Exact linear support per unit amplitude over both independent phase arcs."""
    need(which in CONTRASTS, "Unknown switch contrast")
    basis = np.asarray(g, dtype=float).reshape(2, 2)
    ref = direction(phi).reshape(2, 2)
    p = (basis*ref).sum(1)
    r = basis[:, 1]*ref[:, 0]-basis[:, 0]*ref[:, 1]
    l, h = np.sum([arc(a, b) for a, b in zip(p, r, strict=True)], axis=0)
    gamma, bias = ((1., -1.), (.5, 0.), (.5, -1.))[CONTRASTS.index(which)]
    return dict(low=gamma*l+bias*p.sum(), high=gamma*h+bias*p.sum(),
                mean=(gamma*KAPPA+bias)*p.sum(), projection=p.sum())



def shell_balance(past, gap, projections, amplitudes, counts, q, response):
    """Full remaining cost on the invariant |k|^2=16 shell.

    projections[j] are the old phase projection and its quadrature for
    each of the two incoming force components. Condition on the amplitude
    schedule and jump dates only. Do not supply realized future phases.
    """
    p = np.asarray(projections, dtype=float)
    b, n = np.asarray(amplitudes, dtype=float), np.asarray(counts)
    need(p.shape == (2, 2) and b.ndim == 1 and b.shape == n.shape
         and n.dtype.kind in "iu" and (n >= 0).all() and (n[1:] >= n[:-1]).all()
         and (b >= 0).all() and np.isfinite(p).all() and np.isfinite(b).all()
         and np.isfinite([q, response, past, gap]).all() and 0 < q <= 1 and response > 0,
         "Invalid invariant-shell parameters")
    powers = q**np.arange(1, len(b)+1)
    sums = np.cumsum(q**(2*np.arange(len(b))))[::-1]
    w = response*powers*sums*b
    projected, length = p[:, 0].sum(), np.linalg.norm(p, axis=1).sum()
    intercept = past+gap*np.sum(powers**2)
    mean = projected*np.sum(w*KAPPA**n)
    held = projected*w.sum()
    return dict(jump_mean=intercept+mean, half_mean=intercept+.5*mean,
                held=intercept+held, half_minus_held_lower=(-.5*length-projected)*w.sum(),
                half_minus_held_upper=(.5*length-projected)*w.sum())


def illustration():
    # Pulse at period 10, then 490 free periods. The actuator maps -1/4
    # to -1/20 times the unit-amplitude drive in the two-channel subspace.
    q = math.exp(-.016*.1)
    return shell_balance(-.0375+1/12800, -.0375, [[-.4, 0], [-.1, 0]],
                         np.ones(490), 1+np.arange(490)//12, q, (1-q)/.016)


def _constants(op):
    """Laplacian and bilinear advection bounds for the retained Fourier box."""
    lam = np.sum(np.abs(op.grad)**2, axis=0)
    active = lam > 0
    total = np.sum(op.multiplicity[active]/lam[active])
    return float(np.max(-op.damp[active])), op.transport*math.sqrt(total*lam.max())


def _source(op):
    return np.stack([cpu.forcing(v, op.n) for v in np.eye(4)])


def step_expansion(op, y, maximum=1.3):
    """One RK4 substep. Enclose energy as c + g'v + v'Kv/2 +/- R.

    The four source coefficients v are constant through the step and
    satisfy |v_j| <= maximum. This uses the incoming field and no future v.
    Pairing after squaring leaves a small difference of Gram matrices.
    """
    need(math.isfinite(maximum) and maximum > 0 and np.isfinite(y).all()
         and y.shape == op.damp.shape and not y[op.multiplicity == 0].any(),
         "Bad incoming flow or drive range")
    src = _source(op)
    linear, beta = _constants(op)
    pairs = np.triu_indices(4, 1)
    h = op.h
    y1, U1, r1 = y.copy(), np.zeros_like(src), 0.
    k0, k1, kr = np.zeros_like(y), np.zeros_like(src), 0.
    for shift, weight in zip((0., .5, .5, 1.), (1., 2., 2., 1.), strict=True):
        z, U, r = y+h*shift*k0, h*shift*k1, h*shift*kr
        pack = np.concatenate((z[None], U, z+U, U[pairs[0]]+U[pairs[1]]))
        nonlinear = op.nonlinear(pack)
        N, M = nonlinear[0], nonlinear[1:5]
        k0 = N+op.damp*z
        k1 = nonlinear[5:9]-N-M+op.damp*U+src
        off = nonlinear[9:]-M[pairs[0]]-M[pairs[1]]
        second = maximum**2*(op.norm(M).sum()+op.norm(off).sum())
        size = op.norm(z)+maximum*op.norm(U).sum()
        kr = second+(linear+beta*(2*size+r))*r
        y1 += (h*weight/6)*k0
        U1 += (h*weight/6)*k1
        r1 += (h*weight/6)*kr
    c, g = .5*op.inner(y1, y1), op.inner(U1, y1)
    gram = op.inner(U1[:, None], U1[None])
    R = (op.norm(y1)+maximum*op.norm(U1).sum()+.5*r1)*r1
    need(np.isfinite([c, R]).all() and np.isfinite(gram).all() and np.isfinite(g).all(),
         "Nonfinite energy expansion")
    return c, g, gram, R


def certificate(free, paid, phi, which, *, minimum=.8, maximum=1.3):
    """Range of a difference of two pulse gaps per unit upcoming amplitude."""
    need(0 < minimum <= maximum and np.isfinite(maximum), "Invalid amplitude range")
    g, K = paid[1]-free[1], paid[2]-free[2]
    result = switch_range(g, phi, which)
    common = direction(phi)
    variation = np.abs(K).sum()
    fixed = common @ K @ common
    a, b = ((1., 1.), (.75, 0.), (.25, 1.))[CONTRASTS.index(which)]
    gram = .5*maximum*(a*variation+b*abs(fixed))
    err = 2*(free[3]+paid[3])/minimum
    # A separate fixed numerical guard, not an interval-arithmetic proof.
    rad = gram+err+GUARD
    lo, hi = result["low"]-rad, result["high"]+rad
    return dict(lower=lo, upper=hi, linear_mean=result["mean"],
                support_low=result["low"], support_high=result["high"],
                gram_allowance=gram, remainder_allowance=err, sign=int(lo > 0)-int(hi < 0))


def _project(x):
    coeff = np.fft.rfft2(x, norm="forward")
    out = np.concatenate((coeff[..., :22, :22], coeff[..., -21:, :22]), axis=-2)
    out[..., 0, 0] = 0.
    return out


def inputs(seed):
    """A separate double precision NumPy ensemble in the Turb geometry."""
    rng = np.random.default_rng(seed)
    n = 64
    k = np.fft.fftfreq(n)*n
    rho = k[:, None]**2+k[None, :33]**2
    x = np.fft.rfft2(rng.normal(size=(n, n)))
    eta = np.fft.irfft2(x*np.exp(-.15*rho)*(rho > 0))
    initial = 3*eta/eta.std(ddof=1)
    grid = 2*np.pi*np.arange(n)/n
    jets = []
    for j, (a, b) in enumerate(((0, 2), (3, 8), (4, 14), (7, 4),
                                 (8, 10), (11, 0), (12, 6), (15, 12))):
        dy = ((grid-a*np.pi/8+np.pi) % (2*np.pi)-np.pi)[:, None]
        dx = ((grid-b*np.pi/8+np.pi) % (2*np.pi)-np.pi)[None, :]
        r2 = dx*dx+dy*dy
        carrier = np.cos(4*(dx if j % 2 else dy))
        f = np.exp(-.5*r2/1.2**2)*(.45+carrier)+.4*np.exp(-.5*r2/.2**2)
        jets.append((f-f.mean())/f.std()*(6.4/math.sqrt(2)))
    phi = rng.uniform(0., 2*np.pi, size=2)
    return dict(initial=_project(initial[None]), jets=_project(np.stack(jets)), phi=phi,
                amplitude=rng.uniform(.8, 1.3), before=int(rng.integers(7, 13)))


def _next(seed):
    rng = np.random.default_rng([seed, 1])
    return rng.uniform(.8, 1.3), np.pi*rng.uniform(.6, 1.4, size=2)


def _gaps(op, states):
    z = states[..., 0:1, :, :]
    d = states[..., 1:, :, :]-z
    return op.inner(z, d)+.5*op.inner(d, d)


def _contrasts(values):
    return np.stack([values[0]-values[1], values[0]-values[2], values[2]-values[1]])


def _advance(op, state, force, steps):
    for _ in range(steps):
        state = op.step(state, force)
    need(np.isfinite(state).all(), "Invalid CPU impulse state")
    return state


def probe(seed, grid, steps):
    """Apply every signed unit coordinate at quarter command, then zero.

    Three comparisons all begin at the very same pair of incoming fields.
    Future phases and amplitudes are used only to evaluate the predictions.
    """
    data = inputs(seed)
    cutoff = 21 if grid == 64 else 42
    op = cpu.Flux(grid, cutoff, 1000., .1/steps)
    initial, jets = (cpu.unpack(data[k], grid, cutoff) for k in ("initial", "jets"))
    kicks = np.concatenate((np.zeros_like(initial), .25*jets, -.25*jets))
    phi, b0 = data["phi"], data["amplitude"]
    old = cpu.forcing(b0*direction(phi), grid)
    state = np.repeat(initial, 17, axis=0)
    pre = np.full(16, .25**2/800)
    for j in range(data["before"]):
        state = _advance(op, state, old+kicks if not j else old, steps)
        pre += _gaps(op, state)
        if not j:
            first = pre.copy()
    linear = op.inner((state[1:]-state[0])[:, None], _source(op)[None])
    expansions = [step_expansion(op, y) for y in state]
    rows = []
    for i in range(16):
        for which in CONTRASTS:
            instant = switch_range(linear[i], phi, which)
            cert = certificate(expansions[0], expansions[i+1], phi, which)
            rows.append(dict(seed=seed, grid=grid, steps=steps, jet=i % 8,
                             u=.25 if i < 8 else -.25, jump_period=data["before"]+1,
                             old_amplitude=b0, contrast=which, first_net=first[i], pre_net=pre[i],
                             **{"rate_"+k: v for k, v in instant.items()}, **cert))
    b, turn = _next(seed)
    jump = direction(phi+turn)
    loads = np.stack((jump, direction(phi), .5*jump))*b
    force = np.stack([cpu.forcing(v, grid) for v in loads])
    rates = _contrasts(loads @ linear.T)/b
    # Keep all states in a single batch and the new load fixed for two periods.
    states = np.tile(state, (len(loads), 1, 1))
    applied = np.repeat(force, len(state), axis=0)
    snapshots = {}
    for j in range(2*steps):
        states = op.step(states, applied)
        if j+1 in (1, steps, 2*steps):
            snapshots[j+1] = _gaps(op, states.reshape(len(loads), *state.shape))
    need(np.isfinite(states).all(), "Nonfinite paired switch")
    first_step, next_gap, following = (_contrasts(snapshots[j])/b for j in (1, steps, 2*steps))
    for index, row in enumerate(rows):
        i, c = divmod(index, len(CONTRASTS))
        row.update(amplitude=b, turn_y=turn[0], turn_x=turn[1],
                   derivative=rates[c, i], step=first_step[c, i],
                   period=next_gap[c, i], period_two=following[c, i],
                   net_two=next_gap[c, i]+following[c, i])
        need(row["rate_low"]-GUARD <= row["derivative"] <= row["rate_high"]+GUARD,
             "Switch support violated")
        need(row["lower"] <= row["step"] <= row["upper"], "Substep enclosure violated")
    return rows


def _save(path, rows):
    need(rows, "No data to write")
    with path.open("x", newline="", encoding="ascii") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def simulate(out):
    probes = []
    for grid, steps in ((64, 40), (128, 80)):
        for seed in SEEDS:
            probes.extend(probe(seed, grid, steps))
            print("complete", grid, seed, flush=True)
    _save(out/"phase.csv", probes)


def phase_summary(path):
    with path.open(newline="", encoding="ascii") as f:
        records = list(csv.DictReader(f))
    expected = [(n, s, j % 8, .25 if j < 8 else -.25, c)
                for n in (64, 128) for s in SEEDS for j in range(16) for c in CONTRASTS]
    need([(int(d["grid"]), int(d["seed"]), int(d["jet"]), float(d["u"]), d["contrast"])
          for d in records] == expected, "Incomplete probe table")
    info = {}
    for name in CONTRASTS:
        sel = [r for r in records if r["contrast"] == name]
        a, b = [np.array([[float(r[k]) for k in ("lower", "upper", "sign", "step", "period",
                     "net_two", "rate_mean", "derivative", "first_net")]
                     for r in sel if int(r["grid"]) == g]) for g in (64, 128)]
        need(np.isfinite([a, b]).all(), "Invalid measurements")
        stats = {}
        for grid, values in ((64, a), (128, b)):
            low, high, sign, step, period, net, expect, actual, local = values.T
            need((low <= step).all() and (step <= high).all() and
                 np.array_equal(sign, (low > 0).astype(int)-(high < 0).astype(int)),
                 "Certificate mismatch")
            active = sign != 0
            ok = local < 0
            stats[str(grid)] = dict(n=len(low), width=float((high-low).mean()),
                    decided=int(active.sum()), positive=int((sign > 0).sum()),
                    negative=int((sign < 0).sum()), wrong=int((active & (step*sign <= 0)).sum()),
                    failed_period=int((active & (period*sign <= 0)).sum()),
                    failed_sum_two=int((active & (net*sign <= 0)).sum()),
                    saved_first=int(ok.sum()), decided_saved=int((ok & active).sum()),
                    wrong_rate_mean_sign=int((expect*actual <= 0).sum()),
                    wrong_period_mean_sign=int((expect*period <= 0).sum()))
        stats.update(same_decisions=int((a[:, 2] == b[:, 2]).sum()),
                     period_sign_changes=int((np.sign(a[:, 4]) != np.sign(b[:, 4])).sum()),
                     net_two_sign_changes=int((np.sign(a[:, 5]) != np.sign(b[:, 5])).sum()),
                     max_period_change=float(np.max(np.abs(a[:, 4]-b[:, 4]))))
        info[name] = stats
    return info


def public(root):
    """Only the v1 exact roster. Bind each origin to its fixed assignment."""
    ledger = json.loads((root/"ledger.json").read_bytes())
    meta = ledger["groups"]["exact"]
    need(ledger["development"] and ledger["clock"] == "post" and
         meta["sha256"] == "0aa5d002b5c5d811e6bffb81448b300dee5d2123012a56ac8384959b78c8bbe0"
         and digest(root/"exact.npz") == meta["sha256"], "Wrong exact development archive")
    with np.load(root/"exact.npz", allow_pickle=False) as f:
        data = dict(f)
    for name in ("starts", "work"):
        need(digest(root/(name+".csv")) == ledger["tables"][name]["sha256"], "Stale "+name)
    for k, field in meta["fields"].items():
        need(str(data[k].dtype) == field["dtype"] and list(data[k].shape) == field["shape"],
             "Mismatched "+k)
    need(np.array_equal(data["t"], np.arange(1, 501))
         and data["horizons"].tolist() == [20, 50, 100, 200, 500]
         and all(row.tolist() == [1, 2, 4, 8, 16, e]
                 for row, e in zip(data["windows"], data["horizons"], strict=True))
         and data["tree_valid"].all() and data["gain_valid"].all(),
         "Missing, invalid or unexpected release. Preserve it and stop")
    keys = ("job", "env", "variant", "proposal", "policy")
    with (root/"starts.csv").open(newline="", encoding="ascii") as stream:
        tags = [{**{k: row[k] for k in keys}, "start": int(row["start"]), "horizon": 500}
                for row in csv.DictReader(stream) if row["group"] == "exact"
                and row["window"] == "1" and row["horizon"] == "500"]
    order = [(d["job"], j) for d in meta["jobs"] for j in (0, 1)]
    need(len(order) == 22 and [(r["job"], r["start"]) for r in tags] == order
         and order == list(zip(data["job"], data["start"], strict=True)),
         "Missing fit or start")
    return tags, data


def reference(zero, chosen, earlier):
    """Total energy of each zero continuation. Never access its right neighbor."""
    x = np.asarray(zero)
    p, d = np.asarray(chosen), np.asarray(earlier)
    need(x.ndim == 1 and x.shape == p.shape == d.shape and len(x)
         and np.isfinite([x, p, d]).all(), "Invalid bookkeeping data")
    # Prefix lengths strictly smaller than the current origin only.
    result = x.sum()+np.r_[0., np.cumsum(d[:-1]-p[:-1])]
    need((result >= -1.e-7).all(), "Negative reference")
    return np.maximum(result, 0.)


def row_data(data, i):
    horizons = data["horizons"].tolist()
    keys = ("align", "slow_align", "fast_align", "square", "slow_square", "fast_square")
    fields = ["S", "T", "D", *("tail_"+k for k in keys)]
    primary = {k: data[k][i] for k in ("energy", "fee", "zero", "command_norm", "alarm")}
    chosen = primary["energy"]+primary["fee"]
    by_date = {}
    for j, h in enumerate(horizons):
        r = {k: data[k][i, j, :, :h] for k in fields}
        need(all(np.isfinite(v).all() for v in r.values()), "Unexpected invalid full tree")
        np.testing.assert_allclose(r["D"], r["T"]-r["S"], rtol=1.e-11, atol=1.e-8)
        np.testing.assert_allclose(r["T"], r["tail_align"]+r["tail_square"],
                                   rtol=1.e-11, atol=1.e-8)
        for k in ("align", "square"):
            np.testing.assert_allclose(r["tail_"+k], r["tail_fast_"+k]+r["tail_slow_"+k],
                                       rtol=1.e-11, atol=1.e-8)
        np.testing.assert_allclose(r["D"], np.broadcast_to(r["D"][0], r["D"].shape),
                                   rtol=1.e-11, atol=1.e-8)
        np.testing.assert_allclose(r["D"].sum(1), (chosen-primary["zero"])[:h].sum(),
                                   rtol=1.e-11, atol=1.e-8)
        r["reference"] = reference(primary["zero"][:h], chosen[:h], r["D"][0])
        by_date[h] = r
    primary.update(by_date=by_date, dates=horizons, chosen=chosen,
                   windows=data["windows"][-1, :-1].tolist())
    return primary


def remainder(row, m, calendar=0):
    """Unknown segment after m local charges, optionally extended to a public deadline."""
    H = row["dates"][-1]
    r = row["by_date"][H]
    i = row["windows"].index(m)
    end = np.minimum(np.arange(H)+m, H)
    # Exact for m=1. For m>1 subtract only the first charge, giving an upper bound.
    B = r["reference"]-(row["chosen"]+r["S"][0])
    parts = {k[5:]: v[i].copy() for k, v in r.items() if k.startswith("tail_")}
    offset = -r["S"][i].copy()
    if calendar:
        need(calendar < H and calendar in row["dates"], "Invalid disclosure time")
        short = row["by_date"][calendar]
        which = np.flatnonzero(end < calendar)
        offset[which] = short["D"][0, which]
        B[which] = r["reference"][which]-short["reference"][which]
        end[which] = calendar
        for key, val in parts.items():
            field = "tail_"+key
            val[which] = r[field][0, which]-short[field][0, which]
    need((B >= -1.e-7).all() and (parts["square"] >= -1.e-7).all(), "Impossible remainder")
    return dict(**parts, B=np.maximum(B, 0.), end=end, offset=offset)


def support(p, given):
    """Radius for the hidden signed term. No unrevealed alignment enters here."""
    need(given in ("none", "slow", "fast"), "Unknown band")
    B, Q = p["B"], p["square"]
    guard = GUARD*np.maximum.reduce([np.ones_like(B), B, Q])
    used = np.zeros_like(B)
    center = p["offset"]+Q
    unused = Q
    if given != "none":
        a, q = p[given+"_align"], p[given+"_square"]
        need((q >= -guard).all() and (q <= Q+2*guard).all(), "Bad projected displacement")
        used = np.maximum(abs(a)-guard, 0.)**2/(4*(np.maximum(q, 0.)+guard))
        center = center+a
        unused = Q-np.maximum(q-guard, 0.)
    need((used <= B+guard).all(), "Infeasible band projection")
    radius = 2*np.sqrt(np.maximum(B+guard-used, 0.)*np.maximum(unused+guard, 0.))
    return center, radius+guard, 1.e-8+4*guard


def encode(signed, radius, bits):
    """Fixed equal bins on [-1, 1]. No bin is centered on a label threshold."""
    need(type(bits) is int and 0 <= bits <= 24, "Bad resolution")
    x, C = np.broadcast_arrays(signed, radius)
    need(np.isfinite([x, C]).all() and (C >= 0).all() and (np.abs(x) <= C).all(),
         "Alignment outside its enclosure")
    norm = np.divide(x, C, out=np.zeros_like(x, dtype=np.float64), where=C > 0)
    levels = 1 << bits
    return np.minimum(np.floor((norm+1.)*(levels/2)).astype(np.int64), levels-1)


def decode(center, radius, guard, bits, code):
    """The decoder sees the bin, bounds and disclosed information only."""
    need(type(bits) is int and 0 <= bits <= 24, "Bad resolution")
    c, r, g, j = np.broadcast_arrays(center, radius, guard, code)
    levels = 1 << bits
    need(np.isfinite([c, r, g]).all() and (r >= 0).all() and (g >= 0).all()
         and j.dtype.kind in "ui" and ((j >= 0) & (j < levels)).all(), "Bad message")
    return c+r*(2*j/levels-1)-g, c+r*(2*(j+1)/levels-1)+g


def envelope(p, given, bits=0):
    center, radius, guard = support(p, given)
    if bits:
        field = {"none": "align", "slow": "fast_align", "fast": "slow_align"}[given]
        code = encode(p[field], radius, bits)
    else:
        code = np.zeros_like(center, dtype=np.int64)
    return decode(center, radius, guard, bits, code)


def decision(net, common, active, bounds):
    """Retain every eligible origin. Exhausted tails earn no resolved signs."""
    low, high = bounds
    need((low <= high).all() and not (active & ~common).any(), "Bad disclosure interval")
    loss, plus, minus = net > 0, low > 0, high < 0
    count = lambda x: int((active & x).sum())
    total, n = int(common.sum()), int(active.sum())
    decisions = count(plus | minus)
    wrong = count((plus & ~loss) | (minus & (net >= 0)))
    lost = int((common & loss).sum())
    return dict(eligible=total, remaining=n, exhausted=total-n, all_losses=lost, losses=count(loss),
                covered=count((low <= net) & (net <= high)), decided=decisions,
                positive=count(plus), negative=count(minus), identified_losses=count(plus & loss),
                wrong=wrong, wrong_rate=_proportion(wrong, decisions),
                fixed_rate=_proportion(decisions, total), active_rate=_proportion(decisions, n),
                loss_recall=_proportion(count(plus & loss), lost),
                mean_width=float((high-low)[active].mean()) if n else None)


def frontier(row):
    H = row["dates"][-1]
    active = row["command_norm"] > 0
    anchor = active & (np.arange(H)+1 < H)
    net = row["by_date"][H]["D"][0]
    cuts = [(m, 0) for m in row["windows"]]+[(row["windows"][-1], e)
                                              for e in row["dates"][:-1]]
    for given in ("none", "slow", "fast"):
        prior = None
        for m, e in cuts:
            p = remainder(row, m, e)
            lo, hi = envelope(p, given)
            if prior is not None:
                lo, hi = np.maximum(lo, prior[0]), np.minimum(hi, prior[1])
            prior = lo, hi
            live = active & (p["end"] < H)
            yield dict(axis="time", window=m, calendar=e, known=given, bits=0,
                       **decision(net, anchor, live, prior))
        for m in (1, row["windows"][-1]):
            p = remainder(row, m)
            live = active & (p["end"] < H)
            for bits in BITS:
                yield dict(axis="precision", window=m, calendar=0, known=given, bits=bits,
                           **decision(net, anchor, live, envelope(p, given, bits)))


def _ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.inf, dtype=float), where=y > 0)


def critical(net, signed_parts):
    """Smallest relative perturbation to reach zero. A strict flip requires more."""
    y = np.asarray(net, dtype=float)
    a = np.asarray(signed_parts, dtype=float)
    need(y.ndim == 1 and a.ndim == 2 and a.shape[1:] == y.shape
         and np.isfinite(a).all() and np.isfinite(y).all(), "Invalid cancellation data")
    scale = np.abs(a).sum(0)
    return np.where(y == 0., 0., _ratio(np.abs(y), scale))


def sensitivity(row):
    H = row["dates"][-1]
    history = row["by_date"][H]
    for i, m in enumerate(row["windows"]):
        p = remainder(row, m)
        ok = (row["command_norm"] > 0) & (p["end"] < H)
        aligned = p["align"][ok]
        slow, fast = p["slow_align"][ok], p["fast_align"][ok]
        net = history["D"][i, ok]
        square = p["square"][ok]
        saving = history["S"][i, ok]
        # For m=1 the remaining concatenated reference norm is exact.
        radius = 2*np.sqrt(p["B"][ok]*square)
        interior = np.abs(saving-square) < radius-GUARD*np.maximum(1., radius)
        gap = row["chosen"].sum()-row["zero"].sum()
        path = lambda value: abs(gap)/value if value else None
        budgets = dict(aggregate=[aligned], split=[slow, fast], low_only=[slow],
                       high_only=[fast], all_terms=[aligned, square, -saving])
        if m == 1:
            budgets["absolute_cosine"] = [radius]
        for name, terms in budgets.items():
            t = critical(net, terms)
            finite = t[np.isfinite(t) & (t > 0)]
            hits = {f"below_{level:g}": int(((t < level) & (net != 0)).sum()) for level in RELATIVE}
            count = len(t)
            frac = np.quantile(finite, [.1, .5, .9]) if len(finite) else [None]*3
            yield dict(window=m, error=name, n=count, ties=int((net == 0).sum()),
                       immutable=int(np.isinf(t).sum()), q10=frac[0], median=frac[1], q90=frac[2],
                       interior=int(interior.sum()) if m == 1 and name == "aggregate" else None,
                       interior_001=int((interior & (t < .001) & (net != 0)).sum())
                       if m == 1 and name == "aggregate" else None,
                       path_gap=gap, path_common=path(float(abs(np.sum(terms)))),
                       path_independent=path(float(np.abs(terms).sum())), **hits)


def coupling(row):
    """Separate temporal cancellation, alignment cancellation and policy differencing."""
    p = remainder(row, 1)
    r = row["by_date"][row["dates"][-1]]
    d = r["D"][0]
    G = row["chosen"].sum()-row["zero"].sum()
    total = r["T"][0].sum()
    A, Q = p["align"], p["square"]
    need(abs(total-A.sum()-Q.sum()) <= 1.e-6, "Summed cancellation broken")
    scale = lambda v: float(v/abs(G)) if G else None
    return dict(J=row["chosen"].sum(), J0=row["zero"].sum(), gap=G, savings=r["S"][0].sum(),
                tail=total, alignment=A.sum(), square=Q.sum(), slow_A=p["slow_align"].sum(),
                fast_A=p["fast_align"].sum(), slow_Q=p["slow_square"].sum(),
                fast_Q=p["fast_square"].sum(), direct_condition=scale(row["chosen"].sum()+row["zero"].sum()),
                pulse_condition=scale(np.abs(d).sum()), uniform_A=scale(abs(A.sum())),
                independent_A=scale(np.abs(A).sum()),
                independent_bands=scale(np.abs(p["slow_align"]).sum()+np.abs(p["fast_align"]).sum()))


def old_switch(root):
    """Archival contrast with joint amplitude and phase hold. Descriptive only."""
    with (root/"work.csv").open(encoding="ascii", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == "exact" and r["env"] == "turb"
                and r["proposal"] == "contrast" and r["policy"] == "veto"
                and r["variant"] in ("base", "hold")]
    result = []
    for start in range(2):
        a, b = [[r for r in rows if r["variant"] == arm and int(r["start"]) == start]
                for arm in ("base", "hold")]
        need([int(r["period"]) for r in a] == [int(r["period"]) for r in b] ==
             list(range(1, 17)), "Incomplete historical switch")
        different = [i for i in range(16) if abs(float(a[i]["base"])-float(b[i]["base"])) > 1.e-8]
        need(different and 7 <= different[0] <= 12, "Unexpected first change")
        k = different[0]
        for i in range(k):
            for field in ("base", "paid", "square", "load_projection"):
                need(abs(float(a[i][field])-float(b[i][field])) < 1.e-8,
                     "Unequal history before the first change")
        gap = lambda r: float(r["paid"])-float(r["base"])
        p = float(a[k-1]["load_projection"])
        result.append(dict(start=start, change_period=k+1, projection=p,
                           predicted_rate_sign=-int(np.sign(p)), period_effect=gap(a[k])-gap(b[k]),
                           first_fee=float(a[0]["fee"])))
    return result


def inventory(items):
    """Count both sign resolutions and genuinely costly origins on a fixed denominator."""
    keys = ("eligible", "remaining", "exhausted", "all_losses", "losses", "covered",
            "decided", "positive", "negative", "identified_losses", "wrong")
    counts = {k: sum(int(r[k]) for r in items) for k in keys}
    counts.update(fixed_rate=_proportion(counts["decided"], counts["eligible"]),
                  loss_recall=_proportion(counts["identified_losses"], counts["all_losses"]),
                  wrong_rate=_proportion(counts["wrong"], counts["decided"]),
                  mean_width=_proportion(sum(r["remaining"]*(r["mean_width"] or 0) for r in items),
                                         counts["remaining"]))
    return counts


def reduce(root, out):
    tags, data = public(root)
    signs, errors, path = [], [], []
    for i, tag in enumerate(tags):
        row = row_data(data, i)
        fields = dict(**tag, alarm=int(row["alarm"].any()))
        signs.extend(dict(**fields, **part) for part in frontier(row))
        errors.extend(dict(**fields, **part) for part in sensitivity(row))
        path.append(dict(**fields, **coupling(row)))
    need(all(r["covered"] == r["remaining"] and r["wrong"] == 0 for r in signs),
         "A diagnostic failed. Stop and report the mismatch")
    _save(out/"resolution.csv", signs)
    _save(out/"sensitivity.csv", errors)
    _save(out/"cancellation.csv", path)
    reported = {}
    for env in ("turb", "jets"):
        pick = lambda r: (r["env"], r["variant"], r["proposal"], r["policy"]) == (
            env, "base", "contrast", "veto")
        selected = [r for r in signs if pick(r) and r["axis"] == "precision" and r["window"] == 1]
        reported[env] = {band: {k: inventory([r for r in selected if r["known"] == band
                                and r["bits"] == k]) for k in BITS} for band in ("none", "slow", "fast")}
    return dict(rows=len(path), conditional_intervals=len(signs), study="development",
                reference=reported, first_joint_hold=old_switch(root))


def finish(out, result):
    need({p.name for p in out.iterdir()} ==
         {"resolution.csv", "sensitivity.csv", "cancellation.csv", "phase.csv"},
         "Incomplete or mixed output")
    result.update(cpu=phase_summary(out/"phase.csv"), shell=illustration(),
                  resolution_source=digest(Path(__file__)),
                  solver_source=digest(Path(cpu.__file__)),
                  inputs={k: digest(PUBLIC/k) for k in ("ledger.json", "exact.npz", "work.csv", "starts.csv")},
                  outputs={p.name: digest(p) for p in sorted(out.glob("*.csv"))})
    with (out/"summary.json").open("x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    result = reduce(PUBLIC, out)
    simulate(out)
    finish(out, result)


if __name__ == "__main__":
    main()
