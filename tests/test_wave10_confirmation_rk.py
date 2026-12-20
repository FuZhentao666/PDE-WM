"""Linking existing RK summaries must not drop an undecided or missing start."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import verify_wave10_confirmation_rk as check


def test_historical_original_bytes():
    rk = Path(__file__).resolve().parents[1]/"results"/"wave10_risk"/"rkbound"
    for file in ("counts", "paired", "scale"):
        meta = "scale" if file == "scale" else "starts"
        record = json.loads((rk/(meta+".json")).read_bytes())
        key = "paired_sha256" if file == "paired" else "counts_sha256"
        assert check.rr.sha(rk/(file+".csv")) == record[key]


def test_scale_invalid_sign():
    y = np.array([[1., .4], [-1., -.6], [0., 0.]])
    delta = y[:,0]-y[:,1]
    data = dict(error=abs(.5*y[:,0]-y[:,1]), deviation=np.ones(3),
                difference=np.column_stack((delta-.1, delta+.1)), strict=np.array([1,-1,0]),
                observed=np.array([True, True, False]))
    check.check_amplitude(data, y)
    data["strict"][1] = 1
    with pytest.raises((ValueError, AssertionError, RuntimeError), match="wrong scale direction"):
        check.check_amplitude(data, y)


def test_paired_transfer_keeps_all(monkeypatch):
    n = 16
    roster = [{"env": env, "kind":"jump_"+grid}
              for env in ("turb", "jets") for grid in ("low", "fine") for _ in range(32)]
    sign = np.ones(n, dtype=np.int8)
    sign[:2] = [0, -1]
    q = dict(switch=np.full(n,8), direction=sign, alarm=np.zeros(n,bool),
             delta=np.ones((8,2,n)), next_excess=np.ones((4,2,n)), future_valid=np.ones((4,2,n),bool))
    q["future_valid"][-1,:,2] = False
    q["next_excess"][-1,:,2] = np.nan
    x = {a:np.stack([q[b]]*128) for a,b in (("switch","switch"),("instantaneous","direction"),("alert","alarm"))}
    x["observed"] = np.ones((128,n,1,2))
    x["multi"] = np.stack((x["observed"]-.1, x["observed"]+.1), axis=-1)
    monkeypatch.setattr(check.audit, "archive", lambda *args:q)
    rows = list(check.transfer(roster,x,None))
    assert len(rows)==64
    for r in rows:
        assert r["missing"] == (32 if r["horizon"]==8 else 0)
        assert r["wrong_or_zero"] == (32 if r["rule"]=="instant" else 0)
        assert r["decided"] == (480 if r["rule"]=="instant" else 512)
    x["observed"][0,1,0,0] += .001
    with pytest.raises((ValueError, AssertionError, RuntimeError), match="Reference mismatch"):
        list(check.transfer(roster,x,None))
