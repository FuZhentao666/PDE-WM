"""Orthogonal intervention, information channels and mixed derivative checks."""
import pytest
import torch

from pde_wm.envs.spectral_control_envs import ControlledKuramotoSivashinsky1D
from pde_wm.wave10.filters import projections
from pde_wm import wave10_kernel as k
from scripts import run_wave10_kernel as run


def test_supplement():
    cfg = [r for p in run.PHASES for r in run.tasks(p)]
    assert len({r["experiment_id"] for r in cfg}) == len(cfg) == 194
    assert {r["ds"] for r in cfg} == {42, 202709}
    assert {r["experiment_id"] for pair in run.parents() for r in pair} == {
        a["experiment_id"] for r in cfg[2:] for a in r["parents"]}
    assert len({r["experiment_id"] for pair in run.parents() for r in pair}) == 96
    with pytest.raises(ValueError):
        list(run.tasks("independent"))


def test_reflection_and_minimum_norm():
    g = torch.Generator().manual_seed(178)
    z, v, w = [torch.randn(shape, dtype=torch.float64, generator=g) for shape in ((12, 32), (12, 32), (32, 8))]
    e = k.readout_inverse(w)
    q = torch.eye(32)-w @ e
    p = z @ w
    for name in k.TREATMENTS:
        out = k.intervene(name, z, p, w, e, v)
        torch.testing.assert_close(out @ w, p)
        if name == "reflect":
            torch.testing.assert_close(out.norm(dim=1), z.norm(dim=1))
            torch.testing.assert_close(k.intervene(name, out, p, w, e), z)
        elif name == "zero":
            torch.testing.assert_close(out @ q, torch.zeros_like(out))
            assert (out.norm(dim=1) <= z.norm(dim=1)).all()
        else:
            torch.testing.assert_close(out @ q, v @ q)
    with pytest.raises(ValueError):
        k.readout_inverse(w*0)
    with pytest.raises(ValueError):
        k.intervene("shadow", z, p, w, e)


def test_no_truth_channel():
    for t in ("zero", "shadow", "reflect"):
        with pytest.raises(ValueError):
            k.Intervention(None, t, oracle=True)
    with pytest.raises(ValueError):
        k.Intervention(None, "oracle")


@pytest.mark.parametrize("horizon", [1, 6])
def test_physical_independent_differences(horizon):
    env = ControlledKuramotoSivashinsky1D(n_grid=32, action_dim=3, substeps=2).double()
    g = torch.Generator().manual_seed(1903)
    x = .25*torch.randn((3, 1, 32), dtype=torch.float64, generator=g)
    phi = torch.randn((32, 6), dtype=torch.float64, generator=g)
    m = k.mixed_response(env, x, phi, horizon)
    assert m.shape == (3, horizon*3, 6)
    check = k.difference(env, x, phi, horizon, None, m)
    torch.testing.assert_close(check[:, 0], check[:, 1], atol=5e-8, rtol=5e-5)
    torch.testing.assert_close(k.mixed_response(env, x[1:2], phi, horizon), m[1:2])


def test_mixed_linear_plan_derivative():
    g = torch.Generator().manual_seed(932)
    a, b, f, z, u = [torch.randn(shape, dtype=torch.float64, generator=g) for shape in (
        (7, 7), (7, 3), (7,), (7,), (6, 3))]
    a *= .2

    def cost(x, plan):
        total = 0.
        for v in plan:
            x = a @ x + b @ v + f
            total = total + x.square().sum() + .01*v.square().mean()
        return total/6

    resp = torch.autograd.functional.hessian(cost, (z, u))[1][0].reshape(18, 7)
    torch.testing.assert_close(resp, (2./6)*projections(dict(a_lin=a, b_lin=b)))
