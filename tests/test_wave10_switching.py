"""Exposure, truncation and endpoint controls in withdrawal experiments."""
import pytest
import torch

from pde_wm.wave10.switching import truncate, validate


def example():
    action = torch.tensor([[[2.], [3.], [4.], [float("nan")]], [[2.], [5.], [-1.], [6.]]])
    cuts = (0, 1, 3, 4)
    x = truncate(action, cuts)
    field = x.cumsum(1).square().squeeze(-1)
    trace = dict(action=x, field=field, cumulative=field.cumsum(1))
    ref = {name: {k:v[sl].clone() for k,v in trace.items()} for name,sl in
           (("zero",slice(0,2)), ("target",slice(6,8)))}
    return trace, ref, cuts


def test_nan_is_excluded_only_after_switch():
    t, ref, cuts = example()
    assert torch.isfinite(t["action"][:6]).all() and not torch.isfinite(t["action"][6]).all()
    assert t["action"][2,:,0].tolist() == [2.,0.,0.,0.]
    validate(t, ref, cuts, 2)


@pytest.mark.parametrize("name,row,step", [("field",0,3), ("field",2,0), ("action",5,3), ("cumulative",7,3)])
def test_changed_prefix_or_active_suffix_is_rejected(name,row,step):
    t, ref, cuts = example()
    t[name][row,step] += 2.
    with pytest.raises(ValueError):
        validate(t, ref, cuts, 2)


def test_no_unregistered_cuts():
    for bad in ((1,3,4), (0,1,1,4), (0,4,3), (0,1,2)):
        with pytest.raises(ValueError):
            truncate(torch.ones(2,4,1), bad)
