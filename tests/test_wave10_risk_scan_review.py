"""Numerical independence and corruption checks for the temporal sensing reader."""
import numpy as np
import pytest
import torch
from pde_wm import wave10_risk_scan as s
from scripts import reduce_wave10_risk_scan as export
from paper.wave10.review import risk_scan_review as review
from paper.wave10.review.risk_tables import ENDS


def fixture(m):
    generator = torch.Generator().manual_seed(419)
    loc = s.sites(dict(num_sensors=m, spatial_shape=[64,64], spatial_dim=2))
    readout = torch.randn(4096,8,dtype=torch.float64,generator=generator)*1.e-3
    g = s.geometry(loc, readout)
    geom = {k:t.tolist() for k,t in g.items()}
    geom["sites"] = {k:t.tolist() for k,t in loc.items()}
    z = torch.randn(500,16,2*m,dtype=torch.float64,generator=generator)
    d = torch.randn(500,16,8,dtype=torch.float64,generator=generator)
    x = dict(union=z, common=d, **s.stale(z,d,g["weights"]))
    return geom, x, g["weights"]


@pytest.mark.parametrize("m", [16,36])
def test_moments_and_alias(m):
    geom,x,w = fixture(m)
    for k in ("weights","task","coefficient"):
        assert review.fingerprint(np.array(geom[k]))==s.common.tensor_id(torch.tensor(geom[k],dtype=torch.float64))
    q = {k:t.numpy()[None] for k,t in export.stats(x,w).items()}
    mask = review.validate_geometry(geom,m)
    review.moments(q,mask)
    q["diff_moment"][0,1,2] += .01
    with pytest.raises(AssertionError):
        review.moments(q,mask)
    geom["sites"]["mixed0"][0][0] += 1
    with pytest.raises(ValueError):
        review.validate_geometry(geom,m)


def test_full_shapes():
    geom,x,w = fixture(16)
    r = len(review.ARMS)
    n = 16
    y = {k:np.repeat(t.numpy()[None],12,0) for k,t in export.stats(x,w).items()}
    dims = (12, len(ENDS), r, n)
    for k in ("physical_alarm","reference_alarm","latent_alarm","alarm","negative","adverse",
              "invalid_reference","invalid_numerator"):
        y[k] = np.zeros(dims,bool)
    y["valid"] = np.ones(dims,bool)
    y["cost"] = y["zero"] = np.ones(dims)
    y["nonzero"] = y["effort"] = y["gain"] = np.zeros(dims)
    for k in ("physical","latent","invalid","reference","invalid_reference"):
        y["first_"+k] = -np.ones((12,r,n),int)
    y["target0"] = y["initial_label"][:,None].repeat(r,1)
    y["pred0"] = y["executed0"] = np.zeros_like(y["target0"])
    for k in ("cap","jitter","probe_mse","feedback_mse","probe_bad"):
        y[k] = np.zeros((12,r,n))
    y["selection_ms"] = np.ones((12,500,r))
    order = [dict(info=dict(config=dict(fit=i%3,start=(i//3)*16),
                            check=dict(alarm=0, invalid=0, nonfinite_probe=0))) for i in range(12)]
    a,b,c,d = review.summaries("turb",y,order,geom)
    assert [len(x) for x in (a,b,c,d)]==[45,6,1728,192]
    assert all(v["tied"]==192 for v in b[:-1])
    assert np.isclose(np.mean([v["diff"] for v in d]),b[-1]["mean"])
    y["gain"] = y["gain"].copy()
    y["gain"][1,-1,3,2] = 3.
    with pytest.raises(AssertionError):
        review.summaries("turb",y,order,geom)


def test_invalid_contrast():
    test = np.ones((3,64))
    test[1,1] = np.nan
    q = review.pair(test,np.zeros_like(test),"jets","gain")
    assert q["invalid"]==1 and q["higher"]==191
    assert q["mean"] is None and q["lo"] is None and q["hi"] is None
