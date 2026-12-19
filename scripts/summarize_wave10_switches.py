"""Post hoc joint laws and drive interpolation on the original one-period comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import summarize_wave10_crossing as original
from pde_wm.wave10.study import write_csv

require, cr = original.require, original.cr
EQUATIONS = ("none", "F", "V", "VF", "A", "AF", "AV", "AVF")
EFFECTS = {"F": 1, "V": 2, "A": 4}
BITS = np.array([1 << j for j in range(8)])
TOL = 1.e-9
N = original.TOTAL


def truth(group, name, chosen):
    """Require signs separated from zero for both clocks at every corner."""
    trials = original.worlds(group)
    require(tuple(trials) == EQUATIONS, "Unexpected intervention order")
    valid = chosen & np.logical_and.reduce([v["good"].all(1) for v in trials.values()])
    up = np.stack([(w[name] > w["tolerance"]).all(1) for w in trials.values()], axis=1)
    down = np.stack([(w[name] < -w["tolerance"]).all(1) for w in trials.values()], axis=1)
    clear = valid & (up | down).all(1)
    code = (up*BITS).sum(1)
    flags = dict(eligible=chosen, missing=chosen & ~valid, ambiguous=valid & ~clear, complete=clear,
                 always=clear & (code == 255), never=clear & (code == 0))
    for term, flag in EFFECTS.items():
        plus = np.flatnonzero(np.arange(8) & flag)
        off = up[:, plus-flag]
        on = up[:, plus]
        flags.update({term+"_determines": clear & ((~off) & on).all(1),
                      term+"_opposite": clear & (off & (~on)).all(1),
                      term+"_matters": clear & (off != on).any(1),
                      term+"_mixed": clear & (off & (~on)).any(1) & ((~off) & on).any(1)})
    single = np.sum([flags[t+suffix] for t in EFFECTS for suffix in ("_determines", "_opposite")], axis=0)
    require(np.all(single <= 1), "Incompatible global sign patterns")
    flags["multi"] = clear & (single == 0) & (code != 0) & (code != 255)
    require(np.array_equal(single + flags["multi"] + flags["never"] + flags["always"],
                           clear.astype(int)), "Lost valid pattern")
    histogram = np.bincount(code[clear], minlength=256)
    return flags, histogram


def threshold(left, right, target):
    """First common crossing of affine gaps ending strictly above the target."""
    require(left.shape == right.shape and target.shape == (len(left),) and
            (right > target[:, None]).all(), "Nonpositive right boundary")
    earlier = left < target[:, None]
    roots = np.divide(target[:, None]-left, right-left, where=earlier, out=np.zeros_like(left))
    cut = roots.max(1)
    require(((cut >= 0) & (cut <= 1)).all(), "Threshold off segment")
    return cut


def drive(group, name, chosen, viscosity):
    """Zero and proposal gaps share the drive's quadratic term with the untreated path."""
    lo, hi = ("V","VF") if viscosity else ("none","F")
    cols = [cr.CASES.index((k, "exact")) for k in (lo, hi)]
    cost = group["costs"][:, cols]
    valid = chosen & group["ok"] & np.isfinite(cost).all(axis=(1,2))
    scale = TOL*np.maximum(1., np.max(np.abs(cost), axis=(1,2)))
    size = 1 if name == "free" else 2
    gaps = cost[:, :, 1:1+size]-cost[:, :, :1]
    low, high = gaps[:,0], gaps[:,1]
    # This conservative common envelope covers the veto tolerance for every retained drive.
    neg0, neg1 = (m.min(1) < -2*scale for m in (low, high))
    pos0, pos1 = (m.min(1) > scale for m in (low, high))
    stable = valid & (pos0 | neg0) & (pos1 | neg1)
    rising = stable & neg0 & pos1
    flags = dict(eligible=chosen, unavailable=chosen & ~valid, ambiguous=valid & ~stable,
                 upward=rising, downward=stable & pos0 & neg1, both_positive=stable & pos0 & pos1,
                 both_negative=stable & neg0 & neg1)
    require(sum(int(b.sum()) for k, b in flags.items() if k != "eligible") == int(chosen.sum()),
            "Incomplete endpoint partition")
    # Negative at both endpoints does not imply a negative minimum throughout.
    peak = np.maximum(low.min(1), high.min(1))
    if size == 2:
        x = low[:,0]-low[:,1]
        y = high[:,0]-high[:,1]
        turns = np.divide(x, x-y, out=np.zeros_like(x), where=x!=y)
        use = (turns > 0) & (turns < 1)
        height = np.minimum(*(low+turns[:,None]*(high-low)).T)
        peak = np.where(use, np.maximum(peak, height), peak)
    flags["interior_only"] = flags["both_negative"] & (peak > scale)
    for j, t in enumerate((.25, .5, .75), 1):
        at = ((1-t)*low + t*high).min(1)
        flags[f"positive_{j}"] = valid & (at > scale)
        flags[f"negative_{j}"] = valid & (at < -2*scale)
    stats = dict(q25=None, median=None, q75=None, max_band=None)
    if rising.any():
        x, y, eps = low[rising], high[rising], scale[rising]
        lower, middle, upper = (threshold(x, y, m*eps) for m in (-2., 0., 1.))
        require(((lower <= middle) & (middle <= upper)).all(), "Unordered crossing bracket")
        q = np.quantile(middle, [.25,.5,.75])
        stats = dict(q25=float(q[0]), median=float(q[1]), q75=float(q[2]),
                     max_band=float(np.max(upper-lower)))
    return flags, stats

def groups(src, parents):
    data = defaultdict(dict)
    order = [b[2] for b in original.s.BLOCKS]
    for c, receipt, a in original.read(src, parents):
        for key, block in original.blocks(c, receipt, a):
            require(c["ds"] not in data[key], "Duplicate row")
            data[key][c["ds"]] = block
    require(len(data)==24, "Incomplete panels")
    for (env, scheme, policy, timing), bundles in sorted(data.items()):
        require(set(bundles) == set(order), "Changed blocks")
        group = {k: np.concatenate([bundles[b][k] for b in order]) for k in bundles[order[0]]}
        for t in ((timing, "strict") if timing == "first" else (timing,)):
            choose = group["strict"] if t == "strict" else group["eligible"]
            require(choose.shape == (N,) and np.all(~choose | group["eligible"]), "Wrong selection")
            for endpoint in ("free", "paid"):
                yield (dict(env=env,scheme=scheme,policy=policy,timing=t,endpoint=endpoint), group, choose)


def summarize(src, parents, out):
    joint, doses, patterns = [], [], []
    for labels, group, chosen in groups(src, parents):
        name = labels["endpoint"]
        flags, hist = truth(group, name, chosen)
        joint.append((labels, flags))
        patterns.append(dict(**labels, **{f"mask_{i:03d}": int(v) for i, v in enumerate(hist)}))
        for visc in (0,1):
            markers, stats = drive(group, name, chosen, visc)
            doses.append((dict(**labels, viscosity=visc, **stats), markers))
    require(len(joint) == len(patterns) == 72 and len(doses) == 144, "Incomplete switch table")
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"truth.csv", original.interval_rows(joint))
    write_csv(out/"patterns.csv", patterns)
    write_csv(out/"amplitudes.csv", original.interval_rows(doses))
    print("Joint comparisons", len(joint), "drive segments", len(doses),
          "descriptive intervals", sum(len(x[1]) for x in joint+doses))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=original.replay.PUBLIC)
    cli.add_argument("--parents", type=Path, default=original.parent.DEST)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    summarize(a.input, a.parents, a.out or a.input)
