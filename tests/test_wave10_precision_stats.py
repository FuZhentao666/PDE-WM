"""Use constructed alarm masks to check the prospective precision calculation."""
from collections import Counter
import math

import numpy as np
import pytest

from scripts import summarize_wave10_precision as p
from scripts import export_wave10_precision as x


def test_upper_limit():
    counts = [0]*320
    b = p.precision(counts)
    assert b["upper95"] == pytest.approx(1-.05**(1/320), abs=1.e-15)
    assert b["below_one_percent"] and b["failures"] == b["affected"] == 0
    for a in (1, 2, 7, 11, 41, 47, 60, 125, 255, 256):
        counts[90] = a
        b = p.precision(counts)
        assert b["failures"] == a and b["affected"] == 1
        assert b["below_one_percent"] == (b["upper95"] < .01)
        assert math.isclose((1-b["upper95"])**320, (1-a/256)/20, rel_tol=2.e-13)
    assert p.precision([0]*319+[256])["upper95"] == 1.
    assert p.precision([1]*80+[0]*240)["upper95"] < p.precision([80]+[0]*319)["upper95"]
    for bad in ([0]*319, [1]*321, [1]*319+[257], [0]*319+[-1], [0]*319+[5.5]):
        with pytest.raises(ValueError):
            p.precision(bad)


def test_union_is_across_paired_starts():
    dat = x.blank(False)
    info = dat["costs"]
    info[..., 0:2] = 10
    info[..., 2:] = 0
    info[1, ..., 0:2] = 11
    info[1, ..., 3] = -10.
    t = dat["first"]
    t[0, 0, 0] = 11
    t[1, 0, 1] = 9
    t[2, 0, 0] = 24
    t[1, 2, 0] = 57
    t[4, 4, 2] = 500
    dat["code"][4, 4] = 3
    x.validate_arrays(dat, False)
    events = p.normalize(dat)
    assert events[-1, :5, -1].tolist() == [9, -1, 57, -1, 500]
    times = {(a, k): Counter() for a in (*p.s.ARMS, "union") for k in p.MASKS}
    pol, pairs, r = [], [], []
    p.analyze(0, dat, pol, pairs, r, times)
    assert [row["failure"] for row in r if row["arm"] == "union"] == [1, 1, 2, 2, 3]
    assert [row["gain"] for row in pol if row["arm"] == "contrast"] == [-10.]*5
    assert pairs[0]["left"] == "contrast" and pairs[0]["right"] == "state"
    assert pairs[0]["gain_pp"] == -10. and pairs[0]["savings"] == -1.
    assert times["union", "failure"] == Counter({-1: 253, 9: 1, 57: 1, 500: 1})
    p.analyze(1, x.blank(True), pol, pairs, r, times)
    assert pairs[-1]["gain_pp"] is None and pol[-1]["invalid"] == pol[-1]["adverse"] == 1
    assert all(row["failure"] == 256 for row in r if row["block"] == 1)


def test_end_to_end_synthetic(tmp_path, monkeypatch):
    def stream(folder, *, history):
        assert history == tmp_path.parent
        dat = x.blank(False)
        dat["costs"][..., :2] = 10
        dat["costs"][..., 2:] = 0
        for i in range(320):
            data = x.blank(True) if i == 281 else dat
            rec = dict(earlier_attempts=[], metrics=dict(periods=640000 if i != 281 else 0))
            yield [rec, rec], data
    monkeypatch.setattr(p.extract, "records", stream)
    original = p.aggregate
    def fast(*args):
        return original(*args, B=32)
    monkeypatch.setattr(p, "aggregate", fast)
    p.summarize(tmp_path, history=tmp_path.parent)
    import json
    status = json.loads((tmp_path/"validation.json").read_bytes())
    assert status["numerical_aborts"] == 1 and status["precision"]["failures"] == 256
    assert status["precision"]["upper95"] == 1 and status["precision"]["below_one_percent"] is False
    assert len((tmp_path/"paired_blocks.csv").read_text().splitlines()) == 16001
