"""Closed-form replay checks independent of all protected samples."""
import numpy as np
import pytest
import torch

from scripts import decompose_wave10_phase as replay, verify_wave10_frozen_phase as frozen
from pde_wm.wave10.forcing import feedback


@pytest.mark.parametrize("env",["turb","jets"])
def test_replay_is_the_sequential_rule_with_action_history(env):
    rng = torch.Generator().manual_seed(711)
    model = frozen.load_weights(frozen.DEFAULT,env)
    windows = {l:frozen.kernel(model,l) for l in range(1,7)}
    # Use more than one computational chunk. Include large inputs to exercise
    # proposal clipping and mask imputation.
    n,t,s = 19,16,model.sensors
    def rand(*shape):
        return torch.randn(*shape,dtype=torch.double,generator=rng)
    delta = 100.*rand(n,t-1,s)
    ops = frozen.geometry(frozen.DEFAULT,env,4)
    initial = rand(n,s)
    action = torch.zeros(n,8,dtype=torch.double)
    history = []
    mem = None
    y = initial
    for i in range(t):
        if i:
            y = y + delta[:,i-1]+action@model.response
        _,out,mem = model(y[:,None],None,torch.ones_like(y[:,None]),None,action[:,None],mem)
        history.append(out[:,0])
        action = -feedback(out[:,0],"forcing_span",ops)
    expected = torch.stack(history,dim=1)
    torch.testing.assert_close(replay.apply_taps(windows,delta),expected,rtol=3.e-11,atol=3.e-11)
    assert expected.abs().max() > 1.2


def test_accounting_catches_a_corruption_and_preserves_missingness():
    rng = torch.Generator().manual_seed(764)
    u,v,r = torch.randn(3,17,21,8,generator=rng,dtype=torch.double)
    h = torch.arange(1.,9.,dtype=torch.double)
    values = replay.coupling(u,v,r,h.diag()).numpy()
    observed = (r.square()*h-(v-r).square()*h).sum(-1).mean(1).numpy()
    cols = replay.check_numbers(values,observed)
    assert np.allclose(cols["proxy"],observed)
    bad = values.copy()
    bad[0,5] += .025
    with pytest.raises(AssertionError):
        replay.check_numbers(bad,observed)
    v[0,3,2] = torch.nan
    partial = np.array(replay.vector(replay.coupling(u,v,r,h.diag())),float)
    with pytest.raises(ValueError):
        replay.check_numbers(partial,observed)
    observed[0] = np.nan
    cols = replay.check_numbers(partial,observed)
    assert np.isnan(cols["proxy"][0]) and np.isfinite(cols["pure"][0])
