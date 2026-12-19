import numpy as np
import pytest
import torch

from pde_wm import wave10_enstrophy as audit, wave10_phase as phase
from scripts.audit_wave10_enstrophy import decode, encode


def test_step_and_exposure():
    # RMS and time start at step zero. Include a finite observation after a
    # large but still finite jump. A nonfinite pair cannot prove an excess.
    q = np.array([[0,1,2,3.02,3.02],[1,2.005,np.nan,np.nan,np.nan],[0.,2,6,7,8],[0.,5,5,5,5]])
    data = q**2/2
    x = audit.check(data[:,1:],data[:,0],1.,[4,4,1,0])
    assert x["checked"].tolist()==[4,1,1,0]
    assert x["first"].tolist()==[3,-1,1,-1]
    assert x["step"].tolist()==[3,1,1,-1]
    assert x["count"].tolist()==[1,0,1,0]
    np.testing.assert_allclose(x["peak"],[1.02,1.005,2.,np.nan],equal_nan=True)
    with pytest.raises(ValueError):
        audit.check(data[:,1:],data[:,0],1.,[4,5,0,0])


@pytest.mark.parametrize("env",["jets","turb"])
def test_bound_contains_all_box_actions_and_schedules(env):
    pde,_,_ = phase.operators(env,0,2)
    b = audit.bound(pde)
    g = np.random.default_rng(42)
    a = g.uniform(-1.5,1.5,(128,8))
    U = pde.ctrl_curls.detach().double().numpy().reshape(8,-1)
    assert np.sqrt(np.mean((a@U)**2,axis=1)).max()<=b["action"]
    assert b["control_vertices"]==256
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(6170)
        for mode in ("multi_jump","drift"):
            fp,_ = pde.sample_forcing_schedule(32,500,device=torch.device("cpu"),mode=mode)
            assert fp[...,2].abs().max()<=audit.MAX_LOAD
            assert fp[...,2].abs().max()*pde.kf*1.5<=b["forcing"]


def test_complete_growth_archive_preserves_bad_values():
    data = np.arange(501*2,dtype=np.float32).reshape(2,501)
    data[0,310:]=np.nan
    data[1,-1]=np.inf
    v = encode(data)
    np.testing.assert_equal(data,decode(v))
    v["sha256"]="0"*64
    with pytest.raises(ValueError):
        decode(v)


def test_step_bound_independent_inputs(tmp_path):
    from scripts.audit_wave10_enstrophy import DEST, compare_limits, reference_limits
    pde = phase.operators("jets",0)[0]
    bounds = reference_limits(pde, DEST.parent/"runtime")
    thresholds = [bounds[os]["step"] for os in ("windows","linux")]
    assert 0 < abs(thresholds[0]-thresholds[1]) < 1.e-9
    compare_limits(np.array([[0.,1.,32.]]),[2],bounds)
    edge = np.mean(thresholds)*(1.+audit.BUFFER)
    with pytest.raises(ValueError,match="changed a growth"):
        compare_limits(np.array([[0.,edge**2/2]]),[1],bounds)
    import gzip
    (tmp_path/"windows_curls.f32.gz").write_bytes(gzip.compress(b"wrong"))
    with pytest.raises(ValueError,match="Changed E4"):
        reference_limits(pde,tmp_path)
