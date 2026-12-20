"""Independent finite checks for signed pulse labels and bounds.

Run python -I -S risk_bounds.py. Only the standard library is needed.
This reader checks constructed examples. It does not read a study archive.
Vectors use energy coordinates with state charge c times squared Euclidean norm.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from math import ceil, inf, isqrt


def need(ok, why):
    if not ok:
        raise ValueError(why)


def rat(x):
    """Use the supplied real number, including the exact binary value of floats."""
    if isinstance(x, (bool, str, bytes)):
        raise ValueError("Expected a finite number")
    try:
        if hasattr(x, "as_integer_ratio"):
            a,b = x.as_integer_ratio()
            return F(int(a), int(b))
        value = F(x)
        return F(int(value.numerator), int(value.denominator))
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Expected a finite number") from exc


def sqrt_upper(x):
    """Rational upper square root, with at most 2**-100 additive slack."""
    x = rat(x)
    need(x >= 0, "Negative squared norm")
    a, b = x.numerator, x.denominator
    p, q = isqrt(a), isqrt(b)
    if p*p == a and q*q == b:
        return F(p, q)
    return F(1 + isqrt((a << 200) // b), 1 << 100)


def pulse(row, effort, m, *, remaining, clock="post", tol=0):
    """Offsets start at zero. An incomplete continuation must not be used here.

    A row contains (zero charge B, candidate charge P, alignment A, displacement
    energy Q) for the field only. All offsets derive from the same reached state.
    Return raw figures, never ratios to a possibly invalid untreated total.
    """
    need(type(remaining) is int and type(m) is int and min(remaining, m) > 0,
         "Invalid horizons")
    need(clock in ("post", "pre"), "Unknown charge clock")
    need(len(row) == remaining, "Incomplete continuation")
    effort, tol = rat(effort), rat(tol)
    need(effort >= 0 and tol >= 0, "Negative effort or tolerance")
    cut = min(m, remaining)
    gain = -effort
    tail = align = dist = uncertainty = F(0)
    records = []
    for j, raw in enumerate(row):
        b, p, a, q = map(rat, raw)
        need(min(b, p, q) >= 0, "Negative energy")
        epsilon = tol * max(1, b, p, abs(a), q)
        defect = abs(p-b-a-q)
        need(defect <= epsilon, "Charge identity failed")
        radius = 2 * sqrt_upper(b*q)
        need(max(abs(a)-epsilon, 0)**2 <= 4*b*q, "Infeasible alignment")
        if clock == "pre" and not j:
            need(q == a == 0 and b == p, "The current field is common to both branches")
        records.append((b, p))
        if j < cut:
            gain += b-p
        else:
            tail += p-b
            align += a
            dist += q
            uncertainty += radius + 2*epsilon
    return dict(S=gain, T=tail, D=tail-gain, signed=align, squared=dist,
                residual=tail-align-dist,
                norm_only=(dist-gain-uncertainty, dist-gain+uncertainty),
                charges=tuple(records))


def ledger(rows, efforts, m, *, clock="post", tol=0, require_adjacent=True):
    """All pulses on one realized history, with a full zero continuation.

    Scalar equality of adjacent charges is necessary, not sufficient to show
    state identity. A nonzero difference is explicitly retained in the sum.
    """
    n = len(rows)
    need(n and len(efforts) == n, "Missing decisions or effort entries")
    terms = [pulse(r, e, m, remaining=n-i, clock=clock, tol=tol)
             for i, (r, e) in enumerate(zip(rows, efforts, strict=True))]
    zero = sum(v[0] for v in terms[0]["charges"])
    actual = sum(p["charges"][0][1]+rat(e) for p, e in zip(terms, efforts, strict=True))
    signed = absolute = F(0)
    for past, future in zip(terms[:-1], terms[1:], strict=True):
        for (_, p), (b, _) in zip(past["charges"][1:], future["charges"], strict=True):
            signed += p-b
            absolute += abs(p-b)
            if require_adjacent:
                need(abs(p-b) <= rat(tol)*max(1, p, b), "Adjacent charge mismatch")
    d = sum(u["D"] for u in terms)
    need(d-(actual-zero) == signed, "Accounting sign mismatch")
    return dict(control=actual, untreated=zero, total_D=d, closure=signed,
                absolute=absolute, pulses=terms)


def _vector(x, n):
    need(len(x) == n, "Wrong vector length")
    return tuple(map(rat, x))


def _dot(u, v):
    return sum(a*b for a, b in zip(u, v, strict=True))


def _norm(x):
    return sqrt_upper(_dot(x, x))


def _op_bound(a):
    # ||A||_2^2 <= ||A||_1 ||A||_infinity.
    return sqrt_upper(max(sum(map(abs, r)) for r in a)
                      * max(sum(map(abs, r)) for r in zip(*a, strict=True)))


def _advance(a, x, b):
    return tuple(_dot(r, x)+bias for r, bias in zip(a, b, strict=True))


def affine_box(z, d, maps, drives, directions, saving, *, c=1,
               saving_error=0, zero_defects=None, difference_defects=None):
    """Bound full net excess D = T - S on the remaining field charges.

    Each independent scalar in [-1,1] has one row in directions. A row contains
    a perturbation of the initial zero-branch center, then perturbations of the
    common drive at each future step. The same scalar multiplies the whole row.
    The displacement starts at d. It follows the homogeneous transitions.
    Defects are norm upper bounds at offset zero and on each subsequent
    recurrence, after removing the specified common perturbations.
    """
    n = len(z)
    steps = len(maps)
    need(n > 0 and len(drives) == steps, "Map/drive mismatch")
    c, saving, saving_error = map(rat, (c, saving, saving_error))
    need(c > 0 and saving_error >= 0, "Invalid weight or saving error")
    z, d = _vector(z, n), _vector(d, n)
    directions = [[_vector(x, n) for x in v] for v in directions]
    need(all(len(v) == steps+1 for v in directions), "Missing direction offsets")

    def defects(x):
        out = _vector(x, steps+1) if x is not None else (F(0),)*(steps+1)
        need(min(out) >= 0, "Negative error bound")
        return out

    zerr, derr = defects(zero_defects), defects(difference_defects)
    rz, rd = zerr[0], derr[0]
    vectors = [v[0] for v in directions]
    coeff = [F(0) for _ in directions]
    mid = -saving
    lo_err = hi_err = saving_error
    for j, (a, b) in enumerate(zip(maps, drives, strict=True), start=1):
        need(len(a) == n, "Wrong matrix dimension")
        a = tuple(_vector(x, n) for x in a)
        z = _advance(a, z, _vector(b, n))
        d = _advance(a, d, (F(0),)*n)
        mid += c*(_dot(d, d) + 2*_dot(d, z))
        for k, v in enumerate(directions):
            vectors[k] = _advance(a, vectors[k], v[j])
            coeff[k] += 2*c*_dot(d, vectors[k])
        op = _op_bound(a)
        rz, rd = op*rz + zerr[j], op*rd + derr[j]
        if rz or rd:
            cap = _norm(tuple(x+y for x, y in zip(z, d, strict=True)))
            cap += rz + sum(map(_norm, vectors))
            base = 2*rz*_norm(d)
            hi_err += c*(base + 2*cap*rd + rd**2)
            lo_err += c*(base + cap**2 - max(0, cap-rd)**2)
    support = sum(map(abs, coeff))
    return dict(mid=mid, coefficients=tuple(coeff), support=support,
                error_low=lo_err, error_high=hi_err,
                low=mid-support-lo_err, high=mid+support+hi_err)


def rk4_pair(free, paid, drive, damping, h, transport, *, c=F(1, 2)):
    """One exact classical RK4 step in real energy coordinates.

    The right-hand side is transport(x) - diag(damping) x + drive.
    Common forcing stays fixed over the substep. Include only zero-action
    continuations here. Quadratic RK error is reported independently of
    the weighted transport work. All numbers in the callback should be exact.
    """
    n = len(free)
    h, c = rat(h), rat(c)
    free, paid, drive, damping = (_vector(x, n) for x in (free, paid, drive, damping))
    need(n > 0 and h > 0 and c > 0 and min(damping) >= 0, "Invalid RK4 parameters")
    b = (F(1, 6), F(1, 3), F(1, 3), F(1, 6))
    shifts = (0, F(1, 2), F(1, 2), 1)

    def branch(x):
        slopes = []
        load = diss = conv = defect = F(0)
        for i, offset in enumerate(shifts):
            v = tuple(x[k]+h*offset*slopes[-1][k] for k in range(n)) if i else x
            adv = _vector(transport(v), n)
            visc = tuple(-damping[k]*v[k] for k in range(n))
            slopes.append(tuple(adv[k]+visc[k]+drive[k] for k in range(n)))
            scale = 2*c*h*b[i]
            load += scale*_dot(v, drive)
            diss += scale*_dot(v, visc)
            conv += scale*_dot(v, adv)
            if i:
                defect -= 2*c*h*h*b[i]*offset*_dot(slopes[i], slopes[i-1])
        step = tuple(h*_dot(col, b) for col in zip(*slopes, strict=True))
        defect += c*_dot(step, step)
        y = tuple(x[k]+step[k] for k in range(n))
        change = c*(_dot(y, y)-_dot(x, x))
        need(change == load+diss+conv+defect, "Stage balance error")
        return y, dict(load=load, viscous=diss, transport=conv, rk=defect, change=change)

    z, a = branch(free)
    x, b_paid = branch(paid)
    return z, x, {key: b_paid[key]-value for key, value in a.items()}


def band_interval(b, q, a_low, q_low):
    """Bounds for a single exact field excess given one projected signed component."""
    b, q, a_low, q_low = map(rat, (b, q, a_low, q_low))
    need(min(b, q_low, q-q_low) >= 0 and a_low*a_low <= 4*b*q_low,
         "Inconsistent band energies")
    used = a_low*a_low/(4*q_low) if q_low else F(0)
    delta = 2*sqrt_upper((b-used)*(q-q_low))
    full = 2*sqrt_upper(b*q)
    return max(-b,q-full,q+a_low-delta), min(q+full,q+a_low+delta)


def tree_diagnostics(record, windows=(1,2,4,8,16), *, tol=1.e-10):
    """Optional NumPy replay of project-clock arrays from the paired prefix tree.

    Report per-start *retrospective* sign intervals among nonzero commands with
    at least one uninspected charge. No future data can be used as gate inputs.
    Failed trees remain as unavailable rows and finite alarms stay in the data.
    """
    import numpy as np
    x = np.asarray(record["paired"],dtype=np.float64)
    need(x.ndim==4 and x.shape[0]==x.shape[1] and x.shape[-1]==7, "Bad paired axes")
    h, _, n, _ = x.shape
    fee = np.asarray(record["fee"],dtype=np.float64)
    action = np.asarray(record["executed"],dtype=np.float64)
    bad, alarm = (np.asarray(record[k]) for k in ("bad","alarm"))
    need(min(h,n)>0 and fee.shape==bad.shape==alarm.shape==(h,n)
         and action.shape==(h,n,8) and np.isin(bad,[0,1]).all() and np.isin(alarm,[0,1]).all(),
         "Missing decision records")
    need(np.isfinite(tol) and tol>=0 and len(windows) and len(windows)==len(set(windows))
         and all(type(m) is int and m>0 for m in windows), "Bad windows or guard")
    origins = np.arange(h)
    lag = origins[:,None]-origins[None,:]
    triangle = lag>=0
    result = []
    for i in range(n):
        row = np.where(triangle[...,None],x[:,:,i,:],0.)
        b,p,a,q,u,v,_ = np.moveaxis(row,2,0)
        valid = bool(np.isfinite(row).all() and np.isfinite(fee[:,i]).all()
                     and np.isfinite(action[:,i]).all() and not bad[:,i].any())
        active = (action[:,i]!=0).any(-1)
        common = dict(start=i,valid=valid,alarm=bool(alarm[:,i].any()),horizon=h,
                      nonzero=int(active.sum()) if valid else None)
        if valid:
            need(np.allclose(fee[:,i],.01*np.mean(action[:,i]**2,axis=-1),rtol=2.e-8,atol=1.e-12)
                 and (fee[:,i]>=0).all(), "Action price mismatch")
            # The first construction uses only B,Q. The second adds A_low,Q_low.
            guard = tol*np.maximum(1.,np.maximum(b,q))
            eps = tol*np.maximum(1.,np.maximum(np.maximum(b,q),np.maximum(abs(u),abs(v))))
            need((b>=0).all() and (p>=0).all() and (q>=0).all() and (v>=0).all() and
                 (v<=q+2*eps).all(), "Negative charge or inconsistent band energy")
            radius = 3*guard + 2*np.sqrt((b+guard)*(q+guard))
            lo,hi = np.maximum(-b,q-radius), q+radius
            used = np.divide(np.maximum(abs(u)-eps,0.)**2,4*(v+eps),
                             out=np.zeros_like(v),where=(v+eps)>0)
            need((used<=b+eps).all() and ((v+eps>0)|(u==0)).all(), "Impossible measured band")
            unseen = np.maximum(q+eps-np.maximum(v-eps,0.),0.)
            remainder = 4*eps + 2*np.sqrt(np.maximum(b+eps-used,0.)*unseen)
            lower,upper = np.maximum(lo,q+u-remainder), np.minimum(hi,q+u+remainder)
            need((lower<=upper).all(), "Inconsistent sign intervals")
            # These checks can use all stored fields. They never narrow an interval.
            audit = tol*np.maximum(1.,np.maximum.reduce((b,p,abs(a),q)))
            need((abs(p-b-a-q)<=audit).all(), "Broken paired charge identity")
            need((abs(a)<=audit+2*np.sqrt(b*q)).all(), "Inconsistent full alignment")
            need((abs(p[:,:-1]-b[:,1:])[triangle[:,1:]]
                  <=audit[:,:-1][triangle[:,1:]]).all(), "Adjacent charge mismatch")
            need((q[:,~active]<=audit[:,~active]).all(), "Nonzero motion at zero command")
            full = (p-b).sum(0)+fee[:,i]
            need(np.isfinite(full).all() and np.isfinite(lo).all() and np.isfinite(hi).all(),
                 "Nonfinite diagnostic")
        for m in windows:
            include = active & (origins+m < h)
            if valid:
                unknown = lag>=m
                observed = np.where(unknown,0.,p-b).sum(0)+fee[:,i]
            for kind in ("norm","low"):
                item = dict(**common,window=m,bound=kind,eligible=None,covered=None,decided=None,
                            wrong=None,positive=None,negative=None,losses=None,mean_width=None)
                if valid:
                    l,r = (lo,hi) if kind=="norm" else (lower,upper)
                    left = observed+np.where(unknown,l,0.).sum(0)
                    right = observed+np.where(unknown,r,0.).sum(0)
                    over,under = left>0, right<0
                    count = lambda mask: int((include&mask).sum())
                    item.update(eligible=int(include.sum()),covered=count((left<=full)&(full<=right)),
                                decided=count(over|under),positive=count(over),negative=count(under),
                                losses=count(full>0),wrong=count((over&(full<=0))|(under&(full>=0))),
                                mean_width=float((right-left)[include].mean()) if include.any() else None)
                result.append(item)
    return result


def stratified_total(samples):
    """Independent simple random samples without replacement within strata.

    Each stratum is (population size, {zero-based local index: value}).
    Values must be full-horizon net differences or the specified summands.
    A one-draw noncensus stratum has an unavailable variance estimate.
    """
    total, variance = F(0), F(0)
    count = 0
    for size, observations in samples:
        n = len(observations)
        need(type(size) is int and 0 < n <= size and all(type(i) is int and 0 <= i < size
             for i in observations), "Broken sampling scheme")
        terms = list(map(rat, observations.values()))
        mean = sum(terms)/n
        count += 1
        total += size*mean
        if n < size:
            if n == 1:
                variance = None
            elif variance is not None:
                variance += F(size*(size-n), n*(n-1))*sum((x-mean)**2 for x in terms)
    need(count, "Empty sampling plan")
    return total, variance


def policy_score(cost, untreated, predictions, weights, margin, *, valid=True):
    """One policy/start in a fixed menu. Supply only nonzero executed actions.

    Invalid records remain in the block maximum with score +infinity.
    A gate violation is a protocol error. Zero-active rows must agree with
    the baseline exactly, or be marked unavailable.
    """
    need(len(predictions) == len(weights), "Missing exposure weights")
    margin = rat(margin)
    need(margin >= 0, "Negative margin")
    if not valid:
        return inf
    cost, untreated = rat(cost), rat(untreated)
    if cost < 0 or untreated <= 0:
        return inf
    if not len(predictions):
        return F(0) if cost == untreated else inf
    pred = list(map(rat, predictions))
    w = list(map(rat, weights))
    need(min(w) > 0, "Nonpositive exposure")
    need(all(x+margin*y <= 0 for x, y in zip(pred, w, strict=True)), "Gate was not obeyed")
    return (cost-untreated-sum(pred))/sum(w)


def block_score(scores, *, starts, policies):
    """Maximum of the full policy by start rectangle. Do not pool individual starts."""
    need(type(starts) is type(policies) is int and starts > 0 and policies > 0 and
         len(scores) == policies and all(len(row) == starts for row in scores),
         "Incomplete block")
    return max(F(0), max(x if x == inf else rat(x) for row in scores for x in row))


def quantile(scores, alpha):
    """One-sided split rank for independent calibration blocks and a fixed menu."""
    alpha = rat(alpha)
    need(0 < alpha < 1, "Invalid miscoverage")
    x = sorted(v if v == inf else rat(v) for v in scores)
    need(len(x) and x[0] >= 0, "Expected nonnegative block scores")
    k = ceil((len(x)+1)*(1-alpha))
    return x[k-1] if k <= len(x) else inf


def phase_grid():
    """Certify sign predictions at two viscosities and two transport phases.

    The discrete drive on the first coordinate is sign times g. Uniform
    estimates of g suffice. The orthogonal component cancels in the
    difference because the two paths have the same second coordinate.
    """
    b = F(3,16)-F(1,12800)
    cap = F(7,8)
    results = {}
    for decay, phase, schedule in product((F(1,2),F(1,4)), (1,-1), ("independent","persistent")):
        q = phase*decay
        gmin = F(49,80) if decay == F(1,2) else F(0)
        gmax = cap
        maps = [[[q]], [[q]]]
        signs = [(x,y) for x, y in product((-1,1), repeat=2)
                 if schedule=="independent" or x==y]
        cases = []
        short = []
        for x, y in signs:
            pair = []
            for g in (gmin, gmax):
                net = affine_box([F(1,2)],[-F(1,4)],maps,[[x*g],[y*g]],[],b)
                prefix = affine_box([F(1,2)],[-F(1,4)],maps[:1],[[x*g]],[],b)
                pair.append(net["mid"])
                short.append(prefix["mid"])
            need(min(pair)>0 or max(pair)<0, "Sign unresolved over drive segment")
            cases.append(min(pair)>0)
        need(max(short)<0, "The second prefix must also save")
        probability = F(sum(cases), len(signs))
        expected = F(0) if decay==F(1,4) else (
            F(1,4) if schedule=="independent" else (F(1,2) if phase==1 else F(0)))
        need(probability==expected, "Unexpected loss probability")
        rows = [[[0],[gmax],[0]],[[0],[0],[gmax]]] if schedule=="independent" else [[[0],[gmax],[gmax]]]
        interval = affine_box([F(1,2)],[-F(1,4)],maps,[[0],[0]],rows,b)
        need((interval["high"] < 0)==(probability==0), "Broken envelope")
        results[decay,phase,schedule] = dict(probability=probability,low=interval["low"],
                                             high=interval["high"],prefix_upper=max(short))
    return results


def run():
    """Two exact examples, one with transient amplification and one viscous shear."""
    b = F(11, 16)
    d = -F(1, 2)
    directions = [[[0], [1], [0]], [[0], [0], [1]]]
    results = {}
    for label, coeff, expected in (("amplifying", [2, F(1, 4)], (-F(31, 8), F(21, 8))),
                                   ("viscous", [F(1, 2)]*2, (-F(59, 64), F(7, 8)))):
        maps = [[[k]] for k in coeff]
        trial = affine_box([1], [d], maps, [[0],[0]], directions, b)
        need((trial["mid"], trial["support"]) == expected, "Bad support")
        for radius in (1, 2):
            candidates = []
            for f, g in product((-radius, radius), repeat=2):
                paid, free = 1+d, F(1)
                net = -b
                for a, u in zip(coeff, (f, g), strict=True):
                    paid, free = a*paid+u, a*free+u
                    net += paid**2-free**2
                candidates.append(net)
            enclosure = (trial["mid"]-radius*trial["support"], trial["mid"]+radius*trial["support"])
            need((min(candidates), max(candidates)) == enclosure, "Wrong corner comparison")
            need((enclosure[1] < 0) == (radius == 1), "Expected a sign change")
            print(label, "radius", radius, "range", *(str(x) for x in enclosure))
            results[label, radius] = enclosure
    need(quantile([0]*18, F(1,20)) == inf and quantile([0]*19,F(1,20)) == 0,
         "Small-sample rank")
    for (q, phase, schedule), case in phase_grid().items():
        print("shear", q, phase, schedule, "overrun", case["probability"],
              "bounds", case["low"], case["high"], "prefix upper", case["prefix_upper"])
    return results


if __name__ == "__main__":
    run()
