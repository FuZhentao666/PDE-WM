"""Compare full traces with exported prefix costs using artificial paths."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from pde_wm.wave10 import telemetry, panel, bank
from pde_wm.wave10.common import tensor_id
from scripts import export_wave10_precision as x


def fake(n=9, h=50):
    rng = torch.Generator().manual_seed(729)
    f = torch.rand((5*n, h), generator=rng)
    a = torch.rand((5*n, h, 8), generator=rng)*.3
    a[:n] = 0.
    t = dict(field=f, action=a, effort=bank.effort(a.flatten(0, 1)).reshape(5*n, h),
             latent_flag=torch.zeros_like(f).bool(), module=torch.zeros_like(f).long())
    f[0, 5:] = torch.nan
    f[-1, -1] = 122.
    t["module"][0, 5:] = 7
    t["latent_flag"][n+1, 13] = True
    t["cost"] = f+t["effort"]
    t["cumulative"] = torch.tensor(t["cost"].numpy().cumsum(-1))
    t["physical_flag"] = (f > 100) | ~torch.isfinite(t["cumulative"])
    labels = ["zero", *map(panel.arm_id, x.s.POLICIES)]
    b = dict(pair_id="abc", input_id="in", eval_seed=600, offset=0, horizon=h, period=.05,
             dt=.01, substeps=5, zero=f[:n])
    values = {}
    for i, k in enumerate(labels):
        z = {name: v[i*n:(i+1)*n] for name, v in t.items() if i or name != "latent_flag"}
        values[k] = telemetry.summarize(z, b)
        values[k]["action_sha256"] = tensor_id(z["action"])
    return dict(labels=labels, trace=t, pair_id="abc"), dict(rows=values, zero_id=tensor_id(f[:n]), input_id="in")


def test_cost_and_time_match():
    t, m = fake()
    with np.errstate(invalid="ignore"):
        r = x.paid_arrays(t, m, np.ones(9, np.float32), n=9, ends=(20, 50))
    np.testing.assert_array_equal(r["first"][:, 0, 3], np.full(5, 6))
    assert r["code"][0, 0] == 7 and r["first"][1, 1, 1] == 14
    assert r["first"][-1, -1, 0] == 50 and not r["aborted"]
    assert np.isnan(r["costs"][:, :, 0, 3]).all()
    assert np.isfinite(r["costs"][-1, -1, -1, 0])


@pytest.mark.parametrize("key", ["pair_id", "input_id", "fee", "summary", "reference", "latency", "physical"])
def test_trace_edits_rejected(key):
    t, m = fake()
    if key == "pair_id":
        t["pair_id"] = "a"
    if key == "input_id":
        m["input_id"] = "b"
    if key == "fee":
        t["trace"]["effort"][28, 4] += 1
    if key == "summary":
        m["rows"]["zero"]["by_horizon"]["50"]["raw_cost"][2] = 11.
    if key == "reference":
        t["trace"]["action"][1, 0, 1] = 1.
    if key == "latency":
        t["trace"]["latent_flag"][10, 8] = True
    if key == "physical":
        t["trace"]["physical_flag"][-1, -1] = False
    with np.errstate(invalid="ignore"), pytest.raises(ValueError):
        x.paid_arrays(t, m, np.ones(9, np.float32), n=9, ends=(20, 50))


def test_protocol_digest_and_zero_denom():
    assert len(x.roster()) == 320
    with pytest.raises(ValueError):
        x.roster(dict(x.FROZEN, config_sha256="y"))
    x.validate_arrays(x.blank(True), True)
    p = x.blank(False)
    p["costs"][..., 0:2] = 1
    p["costs"][..., 2:] = 0
    x.validate_arrays(p, False)
    bad = deepcopy(p)
    bad["costs"][0, 0, 5, :2] = 0
    with pytest.raises(ValueError):
        x.validate_arrays(bad, False)
    p["first"][0, 1, 0] = 509
    with pytest.raises(ValueError):
        x.validate_arrays(p, False)
