"""Deterministic independent checks for the CPU first-switch intervals."""
from __future__ import annotations

from itertools import product
import math

import numpy as np
import pytest

from paper.wave10.review import risk_rkbound as fp
from paper.wave10.review import risk_rkcert as work
from paper.wave10.review import risk_rkguard as guard
from paper.wave10.review import risk_rkreplay as replay
from paper.wave10.review import risk_rkreport as report
from paper.wave10.review import risk_rkscale as scale
from paper.wave10.review import risk_rkverify as verify


def data(n=16, k=4, steps=10, reynolds=100.):
    return dict(grid=n, cutoff=k, dt=.0025, substeps=steps, reynolds=reynolds)


def direction(theta, psi):
    return np.array([math.cos(theta), math.sin(theta), math.cos(psi), math.sin(psi)])


def basis(op):
    return np.stack([fp.cpu.forcing(v, op.n) for v in np.eye(4)])


def nonshell(op):
    a = np.zeros((2, *op.damp.shape), dtype=np.complex128)
    a[:, 2, 1] = .33-.12j
    a[:, -1, 3] = .28+.01j
    a[1, 3, 2] = -.3+.2j
    a[1, -2, 1] = .2+.31j
    return a


@pytest.mark.parametrize("n", [16, 32, 64, 128])
def test_checked_roots_and_negative_positive_signs(n):
    x = np.arange(n*n).reshape(n, n)/n**2
    a = np.stack((x+1j*x.T, x[::-1]+1j*np.eye(n)))
    expected = np.fft.ifft2(a, norm="forward")
    actual = guard.fft2(a)
    np.testing.assert_allclose(actual, expected, atol=1.e-10)
    np.testing.assert_allclose(guard.fft2(actual, reverse=True), a, atol=1.e-14)
    for j in range(n):
        assert abs(guard.cosine(j, n)-math.cos(2*math.pi*j/n)) < 2.e-15
    guard.setup(n, n//3, 100.)


def test_exact_rk_defect_spectrum_and_rotation_support():
    b = np.asarray(work.WEIGHTS)
    A = np.diag([.5, .5, 1.], k=-1)
    D = np.outer(b, b)-b[:, None]*A-b[None, :]*A.T
    L = np.tri(4)[:, 1:]
    np.testing.assert_allclose(D.sum(0), 0., atol=1.e-15)
    np.testing.assert_allclose(36*L.T@D@L, [[1, -3, -1], [-3, -3, -3], [-1, -3, 1]])
    V = np.array([[1., 1., 1.], [2., 0., -1.], [1., -1., 1.]])
    np.testing.assert_array_equal(V.T@V, np.diag([6., 2., 3.]))
    np.testing.assert_allclose(36*L.T@D@L@V, V*np.array([-6., 2., 3.]), atol=1.e-14)
    arc = np.linspace(np.pi-fp.BAND, np.pi+fp.BAND, 10001)
    for a, b in ((1., -1.2), (-.3, 1.2), (-2., -.5), (0., 0.)):
        values = a*np.cos(arc)+b*np.sin(arc)
        assert guard.dual(a, b)+1.e-14 >= np.max(values)
        assert -guard.dual(-a, -b)-1.e-14 <= np.min(values)
    assert guard.COS_MIN < (math.sqrt(5)-1)/4-2.e-5


def test_exact_shell_rk_at_each_substep():
    spec = data(steps=20)
    op = replay.operator(spec)
    old = direction(.3, -.25)
    pair = np.stack([.3*fp.cpu.forcing(old, op.n), .2*fp.cpu.forcing(old, op.n)])
    interval = work.enclose(pair, old, spec)
    pilot = guard.interval(pair, old, op.n, 4, spec["reynolds"], op.h)
    quick = fp.enclose(op, pair, old, spec["substeps"])
    a = 16/spec["reynolds"]
    z = -op.h*a
    rho = 1+z+z**2/2+z**3/6+z**4/24
    power = rho**np.arange(1, spec["substeps"]+1)
    for amp in (.8, 1.3):
        rotated = amp*direction(.3+.61*np.pi, -.25+1.39*np.pi)
        u = fp.cpu.forcing(rotated-amp*old, op.n)
        scalar = op.inner(pair[1]-pair[0], u)
        exact = (scalar*power*(1-power)/a)[:, None]*fp.SCALE[None]
        y, _, _ = fp.actual(op, pair, old, rotated, spec["substeps"])
        np.testing.assert_allclose(y, exact, atol=2.e-14, rtol=1.e-10)
        difference, margin, ordered, defect, realized = scale.check(interval, exact)
        assert np.all(difference[:, 0] > 0) and np.all(margin >= defect)
        assert np.all(ordered == 1) and np.all(realized)
        for result, target in ((interval, exact), (quick, exact), (pilot, exact[0])):
            assert np.all(report.check_interval(result, target) == 1)


def test_affine_solver_independent_of_flux_form_on_nonshell_modes():
    spec = data(32, 9, steps=6, reynolds=1000.)
    op = replay.operator(spec)
    pair = nonshell(op)
    params = work.setup(op.n, 9, 1000., op.h)
    field = np.zeros((2, 5, op.n, op.n), np.complex128)
    field[:, 0] = guard.canonical(pair)[0]
    field[:, 1:] = params[3]
    f, q = work.evaluate_stage(field, params)[:2]
    np.testing.assert_allclose(f[:, 0, :, :17], op.nonlinear(pair)+op.damp*pair, atol=5.e-15)
    np.testing.assert_allclose(q, 0., atol=5.e-12)  # all forcing modes have |k|^2=16
    for branch in range(2):
        for j, u in enumerate(basis(op)):
            dx = op.nonlinear(np.stack([pair[branch], u]), tangent=True)[1]
            np.testing.assert_allclose(f[branch, j+1, :, :17], dx+u+op.damp*u, atol=2.e-14)
    phi, psi = .65, -.2
    initial = direction(phi, psi)
    fixed = guard.interval(pair, initial, 32, 9, 1000., op.h)
    checked = work.enclose(pair, initial, spec)
    ordinary = fp.enclose(op, pair, initial, 6)
    for a, b, c in product((.8, 1.3), (.6, 1., 1.4), (.6, 1., 1.4)):
        y, _, _ = fp.actual(op, pair, initial, a*direction(phi+b*math.pi, psi+c*math.pi), 6)
        report.check_interval(fixed, y[0])
        report.check_interval(checked, y)
        report.check_interval(ordinary, y)


def test_orthogonality_makes_both_signs_possible():
    spec = data(steps=2)
    op = replay.operator(spec)
    old = direction(0, 0)
    pair = np.stack([0*basis(op)[0], .2*basis(op)[1]])
    bounds = work.enclose(pair, old, spec)
    lower, upper = bounds[..., 0], bounds[..., 1]
    assert np.all(lower < 0) and np.all(upper > 0)
    samples = [fp.actual(op, pair, old, direction(a*math.pi, math.pi), 2)[0] for a in (.6, 1.4)]
    assert np.all(samples[0]*samples[1] < 0)
    pair[1] = pair[0]
    same = work.enclose(pair, old, spec)
    assert not report.check_interval(same, np.zeros((2, 2))).any()
    with pytest.raises(ValueError, match="outside declared arc"):
        fp.actual(op, pair, old, old, 2)
    with pytest.raises(ValueError, match="Invalid pre-event drive"):
        work.enclose(pair, np.zeros(4), spec)


def test_replay_cuts_at_switch_and_charges_once():
    op = replay.operator(data(steps=2))
    old = direction(.3, -.4)
    jets = np.concatenate((basis(op), -basis(op)))
    x = nonshell(op)[0]
    action = np.array([.2, 0., -.15, .15, 0., .05, 0., -.1])
    pair, record = replay.replay(op, 2, x, jets, old, action, 7)
    y = np.stack([x, x])
    costs = []
    for t in range(14):
        pulse = np.zeros_like(x) if t >= 2 else np.einsum("i,ijk->jk", action, jets)
        f = fp.cpu.forcing(old, op.n)
        y = op.step(y, np.stack((f, f+pulse)))
        if t % 2:
            costs.append(.5*op.inner(y, y))
    np.testing.assert_allclose(pair, y, atol=1.e-14)
    np.testing.assert_allclose(record["pre_energy"], costs, atol=1.e-14)
    assert abs(record["pre_cost"]-.01*np.mean(action**2)-np.diff(costs, axis=1).sum()) < 1.e-14
    with pytest.raises(ValueError, match="Reference mismatch"):
        replay.compare(record["local"]+1.e-4, record["local"], "fee")


def test_immutable_chunks_and_no_silent_drops(tmp_path):
    replay.save(tmp_path, "sample", dict(x=np.arange(3)), dict(protocol=1))
    data, info = replay.load(tmp_path, "sample")
    assert info["protocol"] == 1
    np.testing.assert_array_equal(data["x"], np.arange(3))
    with pytest.raises(FileExistsError):
        replay.save(tmp_path, "sample", {}, {})
    p = tmp_path/"sample.npz"
    p.write_bytes(p.read_bytes()+b"damaged")
    with pytest.raises(ValueError, match="Changed file"):
        replay.load(tmp_path, "sample")
    b = np.array([[-np.inf, np.inf], [1., 2.], [-2., -1.]])
    stats = report.counts(b, np.array([0., 1., -1.]))
    assert (stats["n"], stats["decided"], stats["unbounded"]) == (3, 2, 1)
    with pytest.raises(ValueError, match="Interval miss"):
        report.counts(b, np.zeros(3))


@pytest.mark.parametrize("scheme,n", [("low", 256), ("fine", 16)])
def test_bank_callback_is_full_before_prefix(monkeypatch, scheme, n):
    torch = pytest.importorskip("torch")
    from pde_wm.wave10.common import hashes, tensor_id
    from pde_wm import wave10_risk_panels as panel
    c = dict(stage="jump", env="turb", initial=123, noise=456, proposal="contrast", variant="base",
             scheme=scheme, bank_n=256, bank_horizon=500, horizon=20, n=n, refit=[4, 7])
    calls = []

    def fixture(env, seed, noise, rows, periods):
        calls.append((env, seed, noise, rows, periods))
        drive = torch.tensor([1., 0., 1., 0.], dtype=torch.float64).repeat(rows, periods, 1)
        drive[:, 7:] *= -1.
        x = torch.arange(rows, dtype=torch.float64).view(-1, 1, 1).to(torch.complex128)
        bank = dict(initial=x, drive=drive, noise=torch.zeros(rows, periods+1, 1),
                    jets=torch.zeros(8, 1, 1, dtype=torch.complex128))
        ids = list(map(tensor_id, x))
        return bank, dict(seed=noise, input_id="fixture", starts=ids, projected=ids)

    monkeypatch.setattr(panel.v, "inputs", fixture)
    bank, proof = panel.input_bank(c)
    assert calls == [("turb", 123, 456, 256, 500)]
    q = {k: torch.zeros(n) for k in ("prior_delta", "fee", "pre_cost", "local", "actual")}
    q.update(initial=bank["drive"][:, 0], post_force=bank["drive"][:, 7],
             switch=torch.full((n,), 7), action=torch.zeros(n, 8), component=torch.zeros(n, 4),
             pre_invalid=torch.zeros(n, dtype=torch.bool), pre_energy=torch.zeros(12, 2, n),
             energy=torch.zeros(8, 4, 2, n), rate=torch.zeros(4, n), alarm=torch.zeros(n, dtype=torch.bool),
             invalid=torch.zeros(n, dtype=torch.bool), sign=torch.zeros(n))
    summary = dict(source=proof, solver=panel.v.settings("turb", scheme), hashes_result=hashes(q), fit=[4, 7])
    pre, after = verify.split_record(c, (bank, proof), q, summary)
    np.testing.assert_equal(pre["seed_field"].ravel(), np.arange(16))
    assert pre["action"].shape == (16, 8)
    assert "post_force" not in pre and "end_energy" not in pre
    assert after["end_energy"].shape == (4, 2, 16)
    with pytest.raises(ValueError, match="full-bank"):
        verify.split_record(dict(c, bank_n=16), (bank, proof), q, summary)
    q["action"][0, 0] = .02
    with pytest.raises(ValueError, match="Record"):
        verify.split_record(c, (bank, proof), q, summary)


def test_direct_decimal_convolution_at_two_substeps():
    """Independent 60-digit, unaliased complex Fourier sum with no FFT library."""
    from decimal import Decimal as D, localcontext
    spec = data(16, 4, 2, 100.)
    op = replay.operator(spec)
    initial = np.array([1., 0., 1., 0.])
    pair = nonshell(op)
    pair[1] += .1*fp.cpu.forcing(initial, op.n)
    x = guard.canonical(pair)[0]
    source = guard.canonical(np.stack([fp.cpu.forcing(initial, op.n)]*2))[0][0]
    modes = [(i, j) for i, j in product(range(-4, 5), repeat=2) if i or j]
    index = {t: i for i, t in enumerate(modes)}

    def flatten(a):
        return [(D(float(a[p].real)), D(float(a[p].imag))) for p in modes]

    with localcontext() as ctx:
        ctx.prec = 60
        table = []
        damp = [-D(i*i+j*j)/100 for i, j in modes]
        for i, (a, b) in enumerate(modes):
            for j, (c, d) in enumerate(modes):
                target = (a+c, b+d)
                if target in index and a*d != b*c:
                    table.append((index[target], i, j, D(a*d-b*c)/(a*a+b*b)))

        def add(a, b, weight):
            return [(p+weight*r, q+weight*s) for (p, q), (r, s) in zip(a, b, strict=True)]

        def integrate(start, sign):
            w = flatten(start)
            force = flatten(sign*source)

            def rhs(v):
                y = [[p+fr*t, q+fi*t] for (fr, fi), (p, q), t in zip(v, force, damp, strict=True)]
                for target, j, k, weight in table:
                    p, q = v[j]
                    r, s = v[k]
                    y[target][0] += weight*(p*r-q*s)
                    y[target][1] += weight*(p*s+q*r)
                return y

            out = []
            h = D("0.0025")
            for _ in range(2):
                k1 = rhs(w)
                k2 = rhs(add(w, k1, h/2))
                k3 = rhs(add(w, k2, h/2))
                k4 = rhs(add(w, k3, h))
                for k, weight in zip((k1, k2, k3, k4), (1, 2, 2, 1), strict=True):
                    w = add(w, k, h*weight/6)
                out.append(sum(a*a+b*b for a, b in w)/2)
            return np.array(out)

        expected = np.stack([(integrate(x[1], -b)-integrate(x[0], -b))
                             -(integrate(x[1], b)-integrate(x[0], b)) for b in (1., .5)], axis=1)
    expected = expected.astype(float)
    actual = fp.actual(op, pair, initial, -initial, 2)[0]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3.e-15)
    report.check_interval(guard.interval(pair, initial, 16, 4, 100., op.h), expected[0])
    report.check_interval(work.enclose(pair, initial, spec), expected)


def test_released_interface_end_to_end_and_resume(tmp_path):
    import json
    spec = data()
    op = replay.operator(spec)
    j = dict(config=dict(n=16), spec=spec, name="fixture")
    index = dict(jobs=[j], prefix=16, **verify.sources())
    (tmp_path/"ledger.json").write_text(json.dumps(index), encoding="utf-8")
    for stage in ("first", "multi", "flux"):
        (tmp_path/stage).mkdir()
    old, replacement = direction(.3, .2), direction(.3+np.pi, .2+np.pi)
    jets = np.concatenate([basis(op), -basis(op)])
    x, u = nonshell(op)[0], np.array([.1, .2, .15, .3, 0., 0., 0., 0.])
    pair, pre = replay.replay(op, 10, x, jets, old, u, 7)
    _, energy, rate = fp.actual(op, pair, old, replacement, 10)
    source = {k: np.repeat(np.asarray(v)[..., None], 16, axis=-1) for k, v in pre.items()}
    source.update(component=np.tile(pre["component"], (16, 1)), initial=np.tile(old, (16, 1)),
                  switch=np.full(16, 7), action=np.tile(u, (16, 1)), pre_invalid=np.zeros(16, bool),
                  seed_field=np.tile(x, (16, 1, 1)), jets=jets)
    outcome = dict(post_force=np.tile(replacement, (16, 1)), initial=source["initial"],
                   end_energy=np.repeat(energy[..., None], 16, axis=-1), rate=np.tile(rate[:, None], (1, 16)),
                   actual=np.full(16, rate[0]-rate[1]), invalid=np.zeros(16, bool), alarm=np.zeros(16, bool),
                   sign=np.zeros(16, int), switch=source["switch"])
    replay.save(tmp_path, "fixture_source", source, j)
    replay.save(tmp_path, "fixture_outcome", outcome, j)
    verify.evaluate(tmp_path, 0, 0, 1)
    label = replay.part("fixture", 0, 1)
    obj = tmp_path/"multi"/(label+".npz")
    stamp = obj.stat().st_mtime_ns
    verify.evaluate(tmp_path, 0, 0, 1)
    assert obj.stat().st_mtime_ns == stamp
    obj.write_bytes(obj.read_bytes()+b"damage")
    with pytest.raises(ValueError, match="Changed file"):
        verify.evaluate(tmp_path, 0, 0, 1)


def test_paired_amplitudes_must_share_the_linear_response():
    spec = data(steps=2)
    op = replay.operator(spec)
    u = direction(.2, -.1)
    pair = nonshell(op)
    pair[1] += .1*fp.cpu.forcing(u, op.n)
    bounds = work.enclose(pair, u, spec)
    y = fp.actual(op, pair, u, -u, 2)[0]
    scale.check(bounds, y)
    bad = bounds.copy()
    bad[0, 1, 7] += .01
    with pytest.raises(ValueError, match="response drift"):
        scale.predict(bad)
    bad = bounds.copy()
    bad[1, 1, 2] += .01
    with pytest.raises(ValueError, match="quadratic"):
        scale.predict(bad)
    with pytest.raises(ValueError, match="Interval miss"):
        scale.check(bounds, 1000.*y)
