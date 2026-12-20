"""Synthetic and analytic checks for the standalone impulse replay."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from paper.wave10.review import risk_impulse as cpu
from pde_wm import wave10_galerkin as main
from pde_wm import wave10_risk_tree as tree


def synthetic(seed=701, h=4, n=2, g=16, k=5, steps=3):
    rng = np.random.default_rng(seed)
    spatial = rng.normal(size=(n+8, g, g))
    f = np.fft.rfft2(spatial, norm="forward")
    w = np.concatenate([f[:, :k+1, :k+1], f[:, -k:, :k+1]], axis=1)
    w[:, 0, 0] = 0.
    return dict(initial=w[:n], jets=w[n:], controls=rng.uniform(-.3, .3, (n, 8)),
                drive=rng.normal(size=(n, h, 4)), grid=g, cutoff=k, substeps=steps,
                dt=.1/steps, reynolds=1000., transport=1.)


def reference(bank):
    # The study's differentiating-vorticity solver. The standalone reader does
    # not import this implementation or obtain any intermediate states from it.
    n, h, _ = bank["drive"].shape
    g = bank["grid"]
    op = tree.Flow(bank, "cpu", "weak_transport" if bank["transport"] == .75 else "base")
    zp = main.embed(torch.tensor(bank["initial"]), g)
    jets = main.spatial_map(torch.tensor(bank["jets"]), g, "cpu")
    force = main.spatial_map(main.forcing_basis(4), g, "cpu")
    f = main.linear_combination(torch.tensor(bank["drive"]).reshape(-1, 4), force, g).reshape(n, h, g, -1)
    command = main.linear_combination(torch.tensor(bank["controls"]), jets, g)
    free = torch.cat([zp, zp], dim=0)
    out = []
    for t in range(h):
        ff = f[:, t].repeat(2, 1, 1)
        if t == 0:
            ff[n:] += command
        for _ in range(bank["substeps"]):
            free = op.step(free, ff)
        out.append(tree.pair_terms(op, free.reshape(2, n, g, -1), f[:, t])[0].numpy())
    return np.stack(out, axis=1)


def run_one(tmp_path, bank):
    p = tmp_path/"data.npz"
    np.savez(p, **bank)
    return cpu.run(p, tmp_path/"out")


@pytest.mark.parametrize("variant,full", [(1., True), (.75, False)])
def test_independent_flux_matches_study_form_and_drives(tmp_path, variant, full):
    bank = synthetic()
    bank["transport"] = variant
    bank["controls"][0] = 0.
    truth = reference(bank)
    bank["reference"] = truth if full else truth[..., [2, 3, 1]]
    if not full:
        for name in ("initial", "jets"):
            bank[name] = main.embed(torch.tensor(bank[name]), bank["grid"]).numpy()
    report = run_one(tmp_path, bank)
    assert report["complete"] and report["starts"] == 2
    assert all(v["passed"] for v in report["checks"].values())
    with np.load(tmp_path/"out"/"response.npz", allow_pickle=False) as f:
        assert f["pair"].shape == (2, 4, 7)
        assert f["work"].shape == (2, 4, 3, 5)
        assert np.allclose(f["pair"], truth, rtol=1.e-12, atol=1.e-12)
        assert np.array_equal(f["pair"][0, :, 2:], np.zeros((4, 5)))
        assert (f["work"][:, 1:, :, 1] == 0.).all()
        assert np.count_nonzero(f["work"][:, :, 2, 0]) == 0
        assert np.max(abs(f["work"][:, :, 1, 3])) > 1.e-9
        assert np.max(abs(f["work"][:, :, 1, 3]+f["work"][:, :, 2, 3])) < 1.e-13
    with (tmp_path/"out"/"windows.csv").open() as f:
        w = list(csv.DictReader(f))
        assert len(w) == 6 and float(w[-1]["supplied_tail"]) == 0.
        assert w[0]["zero_direction_probe"] == "1"
        for row in w:
            assert float(row["supplied_net"]) == pytest.approx(float(row["supplied_tail"])-float(row["savings"]))
    with pytest.raises(FileExistsError):
        cpu.run(tmp_path/"data.npz", tmp_path/"out")


def test_dual_response_at_an_unseen_tangent():
    bank = synthetic()
    op = cpu.Flux(16, 5, 100., .02, .75)
    z, v = cpu.unpack(bank["initial"], 16, 5)
    q = cpu.unpack(bank["jets"], 16, 5)
    # Directly test several covectors against a non-actuator field perturbation.
    tangent = op.nonlinear(np.stack((z, v)), tangent=True)[-1]+op.damp*v
    assert np.allclose(op.inner(q, tangent), op.inner(op.transpose(z, q), v), atol=1.e-12, rtol=1.e-12)
    f = cpu.forcing(bank["drive"][0, 0], 16)
    _, stages = op.stages(z, f)
    state, forcing = op.backward(stages, q)
    combined = op.step(np.stack((z, v)), np.stack((f, q[3])), tangent=True)[-1]
    assert np.allclose(op.inner(q, combined), op.inner(state, v)+op.inner(forcing, q[3]), atol=1.e-12)


def test_single_shear_exact_rk4_and_full_horizon(tmp_path):
    # omega = a cos(4y). Advection vanishes exactly. The input and the
    # reference load have that same mode and the dynamics are scalar.
    bank = synthetic(h=16, n=1, steps=2)
    for name in ("initial", "jets", "drive", "controls"):
        bank[name].fill(0.)
    bank["initial"][0, [4, -4], 0] = .5
    bank["jets"][0, [4, -4], 0] = .5
    bank["drive"][0, :, 0] = np.linspace(-.2, .3, 16)
    bank["controls"][0, 0] = -.15
    bank["reynolds"] = 8.
    report = run_one(tmp_path, bank)
    assert report["windows"] == [1, 2, 4, 8, 16]
    with np.load(tmp_path/"out"/"response.npz", allow_pickle=False) as f:
        pair, gradients = f["pair"][0], f["gradients"][0]
        work = f["work"][0]
    rate = -16./bank["reynolds"]
    z = rate*bank["dt"]
    factor = (1.+z+z*z/2+z**3/6+z**4/24)**bank["substeps"]
    response = (factor-1.)/rate
    amp, jac = 1., 0.
    grad = 0.
    for t in range(16):
        amp = factor*amp-4*bank["drive"][0, t, 0]*response
        jac = factor*jac+response*int(t == 0)
        delta = -.15*jac
        grad += .5*amp*jac
        assert np.allclose(pair[t, :4], [.25*amp**2, .25*(amp+delta)**2,
                                         .5*amp*delta, .25*delta**2], rtol=1.e-12, atol=1.e-14)
        assert pair[t, 4] == pytest.approx(pair[t, 2], abs=1.e-14)
        if t+1 in report["windows"]:
            j = report["windows"].index(t+1)
            assert gradients[j, 0] == pytest.approx(grad, abs=1.e-12)
            assert np.all(gradients[j, 1:] == 0.)
    assert np.max(abs(work[:, :, 4])) > 1.e-12
    assert np.allclose(work[:, :, 3], 0., atol=1.e-14)
    with (tmp_path/"out"/"windows.csv").open() as f:
        last = list(csv.DictReader(f))[-1]
        assert float(last["nonlinear_remainder"]) == pytest.approx(pair[:, 3].sum(), abs=1.e-13)
        assert float(last["excess"]) == pytest.approx((pair[:, 1]-pair[:, 0]).sum()+.01*.15**2/8)


def test_reject_corrupt_reference_with_unchanged_outputs(tmp_path):
    bank = synthetic(n=1, h=2)
    bank["reference"] = reference(bank)
    bank["reference"][0, 1, 2] += 1.
    with pytest.raises(ValueError, match="reference_alignment"):
        run_one(tmp_path, bank)
    result = json.loads((tmp_path/"out"/"summary.json").read_text())
    assert not result["complete"] and result["checks"]["adjoint"]["passed"]
    assert result["checks"]["reference_alignment"]["max_abs"] == pytest.approx(1.)
    assert result["checks"]["reference_alignment"]["worst_index"] == [0, 1]
    assert (tmp_path/"out"/"response.npz").is_file()


@pytest.mark.parametrize("key", ("grid", "drive", "jets", "initial", "controls", "reference"))
def test_malformed_inputs_never_pass(tmp_path, key):
    bank = synthetic(n=1, h=1)
    if key == "grid":
        bank["grid"] = 14
    if key == "drive":
        bank[key] = bank[key].astype(np.float32)
    if key == "jets":
        bank[key][2, 1, 0] += 1j
    if key == "initial":
        bank[key][0, 0, 0] = 1.
    if key == "controls":
        bank[key][0, 0] = np.nan
    if key == "reference":
        bank[key] = np.zeros((1, 1, 4))
    with pytest.raises(ValueError):
        run_one(tmp_path, bank)
    result = json.loads((tmp_path/"out"/"summary.json").read_text())
    assert not result["complete"] and "failure" in result


def test_cli_isolated_and_longer_than_derivative_window(tmp_path):
    src = Path(cpu.__file__).resolve()
    path = tmp_path/"input.npz"
    np.savez(path, **synthetic(n=1, h=17, steps=1))
    subprocess.run([sys.executable, "-I", "-B", str(src), str(path), "--out", "replay"],
                   cwd=tmp_path, check=True)
    report = json.loads((tmp_path/"replay"/"summary.json").read_text())
    assert report["complete"] and report["windows"] == [1, 2, 4, 8, 16]
    with (tmp_path/"replay"/"periods.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 17 and rows[-1]["tangent"] == ""
        value = float(rows[-1]["alignment"])+float(rows[-1]["square"])
    with (tmp_path/"replay"/"windows.csv").open() as f:
        last = list(csv.DictReader(f))[-1]
        assert float(last["supplied_tail"]) == pytest.approx(value)
