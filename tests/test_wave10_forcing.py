"""Causal masking and actuator-space checks for phase forcing."""
import pytest
import torch

from pde_wm.envs.spectral_control_envs import build_env
from pde_wm.wave10.forcing import PROJECTIONS,coefficients,load_map,geometry,feedback
from pde_wm.wave10.physical import maps


@pytest.mark.parametrize("env",["ns2d_turb_switch","ns2d_jets_switch"])
def test_known_geometry_matches_simulator_formula(env):
    pde = build_env(env)
    fp = torch.tensor([[.14,1.92,.81],[3.15,.02,1.19],[2.07,2.03,1.05]])
    y,x,a = fp.T[:,:,None,None]
    curl = -a*pde.kf*(torch.cos(pde.kf*pde.y_grid+y)+.5*torch.cos(pde.kf*pde.x_grid+x))
    want = (curl*pde.dt*pde.substeps).flatten(1) @ maps(pde)[0]
    got = coefficients(fp) @ load_map(pde)
    torch.testing.assert_close(got,want,atol=1.e-6,rtol=1.e-5)
    operators, summary = geometry(pde,"cpu")
    assert summary["rank"] == 2
    q = operators["forcing_span"]
    torch.testing.assert_close(q@q,q)
    torch.testing.assert_close(q @ operators["orthogonal"],torch.zeros_like(q))
    torch.testing.assert_close(got @ q,got,atol=1.e-6,rtol=1.e-5)


def test_matched_length_never_uses_a_larger_box():
    op,meta = geometry(build_env("ns2d_turb_switch"),"cpu")
    z = torch.randn(64,8,generator=torch.Generator().manual_seed(101))*3
    z[:1]=0.
    outputs = {name:feedback(z,name,op) for name in PROJECTIONS}
    assert all(torch.isfinite(x).all() and x.abs().max()<=1.200001 for x in outputs.values())
    torch.testing.assert_close(outputs["matched_norm"].norm(dim=1),outputs["forcing_span"].norm(dim=1))
    values = outputs["matched_norm"][1:]/z[1:].clamp(-1.2,1.2)
    torch.testing.assert_close(values,values[:,:1].expand_as(values))
    draws = [op[key] for key in meta["nulls"]]
    assert len(draws)==5
    assert all(torch.trace(p).item()==pytest.approx(meta["rank"]) for p in draws)
    assert all(not torch.allclose(a,b) for i,a in enumerate(draws) for b in draws[:i])
    for p in draws:
        torch.testing.assert_close(p@p,p)
