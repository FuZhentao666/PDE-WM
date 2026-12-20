"""The direction contrast cannot change the common radius on the same history."""
import pytest
import torch

from pde_wm.wave10_risk_direction import config,options
from scripts.run_wave10_risk import roster


def test_old_inputs_only():
    assert len(roster("dirtrial"))==2
    for c,q in zip(roster("direction"),roster("crossmodel"),strict=True):
        assert c==dict(q,stage="direction",arms=["proposal_min","field_min","field","orient"])
    assert config("direction")==roster("direction")


@pytest.mark.parametrize("kind",("zero","tiny","opposite","reference_zero","random"))
def test_norm_and_limit(kind):
    g=torch.Generator().manual_seed(12)
    u=.3*torch.randn(12,7,8,generator=g,dtype=torch.float64).clamp(-1,1)
    v=.3*torch.randn(12,7,8,generator=g,dtype=torch.float64).clamp(-1,1)
    if kind=="zero":
        u.zero_()
    if kind=="tiny":
        v*=1.e-20
    if kind=="reference_zero":
        v.zero_()
    if kind=="opposite":
        v=-u*.75
    z=options(u,v)
    for a in z.values():
        assert torch.isfinite(a).all() and (a.abs()<=.3).all()
    for a,ref in (("proposal_min",u),("field_min",v)):
        torch.testing.assert_close(z[a].norm(dim=-1),torch.minimum(u.norm(dim=-1),v.norm(dim=-1)))
        assert ((z[a]*ref).sum(-1)>=0).all()
        assert (z[a].abs()<=ref.abs()).all()
    torch.testing.assert_close(z["orient"].square(),u.square())
    assert ((z["orient"]*v).sum(-1)>=0).all()
    if kind=="opposite":
        torch.testing.assert_close(z["orient"],-u)
    if kind=="reference_zero":
        torch.testing.assert_close(z["orient"],u)
