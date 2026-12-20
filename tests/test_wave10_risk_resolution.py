"""Independent checks of the sign intervals and switch predictions."""
import math

import numpy as np
import pytest

from paper.wave10.review import risk_resolution as r


def example():
    # Noncommuting impulse and free motions in two energy coordinates.
    h = 7
    controls = np.array([.2, -.3, 0., -.1, .15, 0., -.12])
    fee = .25*controls**2
    def simulate(count):
        x = np.array([1., -.3])
        fields = []
        for i in range(h):
            u = controls[i] if i < count else 0.
            x = np.array([1.5*x[0]+x[1]+u, .1*x[0]*x[1]+(-1)**i/7-2*u])
            fields.append(x)
        return np.array(fields)
    z = np.array([simulate(j) for j in range(h+1)])
    charges = (z*z).sum(-1)
    by_date = {}
    for H in (3, 5, 7):
        data = {k: np.zeros((2, H)) for k in ("D", "T", "S", "tail_align", "tail_square",
                    "tail_slow_align", "tail_slow_square", "tail_fast_align", "tail_fast_square")}
        data["reference"] = np.array([charges[i, i:H].sum() for i in range(H)])
        for j, m in enumerate((1, 2)):
            for t in range(H):
                p, b = z[t+1, t:H], z[t, t:H]
                d = p-b
                delta = (p*p-b*b).sum(-1)
                data["D"][j, t] = delta.sum()+fee[t]
                data["S"][j, t] = -delta[:m].sum()-fee[t]
                data["T"][j, t] = delta[m:].sum()
                for key, values in (("square", d*d), ("align", 2*b*d)):
                    a, c = values[m:].sum(0)
                    data["tail_"+key][j, t] = a+c
                    data["tail_slow_"+key][j, t] = a
                    data["tail_fast_"+key][j, t] = c
        by_date[H] = data
    return dict(dates=[3, 5, 7], command_norm=np.abs(controls), windows=[1, 2],
                by_date=by_date, chosen=charges[-1]+fee, zero=charges[0])


def test_reference_has_no_dependence_on_own_or_later_labels():
    x = example()
    for h, data in x["by_date"].items():
        z = x["zero"][:h]
        paid = x["chosen"][:h]
        d = data["D"][0]
        observed = r.reference(z, paid, d)
        np.testing.assert_allclose(observed, data["reference"])
        for t in range(h):
            changed = d.copy()
            changed[t:] += 10
            assert r.reference(z, paid, changed)[t] == observed[t]
    with pytest.raises(ValueError, match="bookkeeping"):
        r.reference([1, 2], [0, 1], [0, math.inf])


def test_disclosure_coverage_and_fixed_denominator():
    x = example()
    entries = list(r.frontier(x))
    assert {e["eligible"] for e in entries} == {4}
    assert all(e["covered"] == e["remaining"] and not e["wrong"] for e in entries)
    for band in ("none", "slow", "fast"):
        for m in (1, 2):
            rows = [z for z in entries if z["axis"] == "precision" and
                    z["known"] == band and z["window"] == m]
            assert (np.diff([z["decided"] for z in rows]) >= 0).all()
            assert (np.diff([z["mean_width"] for z in rows]) <= 0).all()
    rem = r.remainder(x, 1)
    original = r.envelope(rem, "slow")
    # The b=0 decoder has no access to the unreported sign or charged candidate.
    rem["fast_align"][:] = np.nan
    rem["align"][:] = np.nan
    np.testing.assert_equal(r.envelope(rem, "slow"), original)
    with pytest.raises(ValueError, match="Alignment"):
        r.envelope(rem, "slow", 4)


def test_exact_bin_endpoints_zero_radii_and_failure_checks():
    for bits in (0, 1, 12, 24):
        values = np.array([-1., -.5, 0., .2, .5, 1., 0.])
        radius = np.r_[np.ones(6), 0.]
        code = r.encode(values, radius, bits)
        lo, hi = r.decode(0., radius, 0., bits, code)
        assert np.all((lo <= values) & (values <= hi))
        np.testing.assert_allclose(hi-lo, 2*radius/(1 << bits))
    with pytest.raises(ValueError, match="Alignment"):
        r.encode([1.e-4], [0.], 1)
    with pytest.raises(ValueError, match="message"):
        r.decode(0., 1., 0., 2, np.array([4]))
    c = r.critical([-.25, 0., 7.], [[9, 5, 0], [-1, 1, 0]])
    np.testing.assert_allclose(c, [.025, 0., np.inf])


def test_arc_extrema_and_conditional_mean_counterexample():
    theta = np.linspace(np.pi-r.ARC, np.pi+r.ARC, 200001)
    for x, y in ((1, 2), (1, -1), (0, 0), (-1, -1), (0, 2), (-3, .02)):
        lo, hi = r.arc(x, y)
        values = x*np.cos(theta)+y*np.sin(theta)
        np.testing.assert_allclose([lo, hi], [values.min(), values.max()], atol=1.e-9, rtol=0)
    # The expected contrast is positive but a feasible phase makes it negative.
    bounds = r.switch_range([-1, 1.5, 0, 0], [0, 0], r.CONTRASTS[0])
    assert bounds["mean"] > 0 and bounds["low"] < 0
    np.testing.assert_allclose(np.cos(theta[:-1]+(theta[1]-theta[0])/2).mean(),
                               r.KAPPA, atol=1.e-10, rtol=0)


def test_nonlinear_substep_interval_contains_independent_draws():
    rng = np.random.default_rng(1337)
    op = r.cpu.Flux(32, 9, 1000., .0025)
    z = op.modes(rng.normal(size=(2, 32, 32)))*(op.multiplicity > 0)
    base, paid = z
    x = [r.step_expansion(op, y) for y in z]
    phi = rng.uniform(0., 2*np.pi, size=2)
    certs = [r.certificate(*x, phi, c) for c in r.CONTRASTS]
    actual = []
    for b in (.8, 1., 1.3):
        amounts = np.array([[.6, .6], [.6, 1.4], [1.4, 1.4], [1.4, .6],
                            [1., 1.], rng.uniform(.6, 1.4, 2)])
        for delta in amounts*np.pi:
            jump = r.direction(phi+delta)
            values = []
            for v in (b*jump, b*r.direction(phi), b*jump/2):
                end = op.step(z, r.cpu.forcing(v, op.n))
                costs = op.inner(end, end)/2
                for truth, (C, g, K, rad) in zip(costs, x, strict=True):
                    approx = C+g @ v+v @ K @ v/2
                    assert abs(approx-truth) <= rad+1.e-13
                values.append(costs[1]-costs[0])
            actual.append(r._contrasts(values)/b)
    for i, bounds in enumerate(certs):
        observed = np.array(actual)[:, i]
        assert bounds["lower"] <= observed.min() <= observed.max() <= bounds["upper"]


def test_forcing_shell_is_exact_and_both_signs_are_nonempty():
    op = r.cpu.Flux(32, 9, 1000., .0025)
    coeff = r.cpu.forcing([1., 0., .1, 0.], op.n)
    origin = np.zeros_like(coeff)
    z = r.step_expansion(op, origin)
    for sign in (-1, 1):
        y = r.step_expansion(op, sign*coeff)
        bounds = r.certificate(z, y, [0., 0.], r.CONTRASTS[0])
        assert bounds["sign"] == -sign
        # Exact RK4 multiplier for the closed, equal-eigenvalue invariant shell.
        w = 16/1000*op.h
        q = 1-w+w*w/2-w**3/6+w**4/24
        ratio = q*(1-q)/(16/1000)
        delta = r.cpu.forcing([-2., 0., -2., 0.], op.n)
        expected = sign*ratio*op.inner(coeff, delta)
        given = (y[1]-z[1]) @ np.array([-2., 0., -2., 0.])
        np.testing.assert_allclose(given, expected, atol=1.e-12, rtol=0)
        assert bounds["lower"] <= expected <= bounds["upper"]


def test_reference_counts_and_crossed_families():
    tags, data = r.public(r.PUBLIC)
    assert len(tags) == 22
    cells = [item for i in range(2) for item in r.frontier(r.row_data(data, i))
             if item["axis"] == "precision" and item["window"] == 1 and
             item["known"] == "none" and item["bits"] == 8]
    summary = r.inventory(cells)
    assert summary["remaining"] == summary["covered"] == 656
    assert summary["decided"] == 586 and summary["wrong"] == 0
    assert summary["identified_losses"] == 287 and summary["all_losses"] == 317
    with pytest.raises(ValueError, match="disclosure"):
        r.remainder(r.row_data(data, 0), 1, 37)


def test_many_period_shell_predictions_and_reversal():
    # The exact ordering holds uniformly in all phases when -P > R/2.
    a = r.illustration()
    assert a["half_minus_held_lower"] > 0
    assert a["jump_mean"] > a["half_mean"] > 0 > a["held"]
    phi = np.array([.15, -.35])
    # Explicit coordinates absorb unequal y/x basis norms sqrt(8) and sqrt(2).
    initial = np.array([1., -.2, .7, 1.5])
    delta = np.array([-.2, .6, .1, -.3])
    base = initial+delta
    projections = []
    for i in range(2):
        cos, sin = np.cos(phi[i]), np.sin(phi[i])
        a, b = delta[2*i:2*i+2]
        projections.append([a*cos+b*sin, b*cos-a*sin])
    amplitudes = np.array([1., 1.2, .98, .9, .87])
    for q in (1., .95):
        coeff = .1
        p = r.shell_balance(-.25, (base@base-initial@initial)/2, projections,
                            amplitudes, [0, 1, 1, 2, 3], q, coeff)
        rng = np.random.default_rng(1234)
        phases = [phi, *rng.uniform(0, 2*np.pi, size=(4, 2))]

        def direct(drive):
            z, x = initial, base
            total = -.25
            for force in drive:
                x, z = q*x+coeff*force, q*z+coeff*force
                total += .5*(x@x-z@z)
            return total
        hold = direct([b*r.direction(phi) for b in amplitudes])
        half = direct([b*r.direction(angle)/2 for b, angle in zip(amplitudes, phases, strict=True)])
        assert p["held"] == pytest.approx(hold, abs=1.e-13)
        assert p["half_minus_held_lower"] <= half-hold <= p["half_minus_held_upper"]
