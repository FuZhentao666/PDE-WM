"""Finite and nonfinite disagreements on identical recorded action sequences."""
import numpy as np
import pytest
import torch
from pde_wm.wave10_policy_audit import differences
from scripts import diagnose_wave10_platform as replay


def test_nans_and_relative_error():
    x = np.array([[1., np.nan, np.inf, -np.inf, 100., 0.]])
    y = np.array([[1., np.nan, np.inf, np.inf, 100.5, -.04]])
    result = replay.classify(x, y)
    assert result.shape == (5, 1, 6)
    np.testing.assert_array_equal(result.sum(axis=(1, 2)), [3, 1, 2, 2, 1])
    assert not result[4, 0, 4] and result[4, 0, 5]


def test_action_vectors_and_bitwise_archive(tmp_path):
    x = torch.zeros(10, 3, 8)
    y = torch.zeros_like(x)
    x[1, :2] = torch.nan
    y[1, 1] = torch.nan
    x[0, 1] = .01
    y[0, 2, 0] = 2.e-5
    y[2, 2, 3] = torch.inf
    pred = replay.classify(x.numpy(), y.numpy(), True)
    ref = differences(y, x)
    np.testing.assert_array_equal(pred.sum((1, 2)),
                                  [ref["finite_different"]+ref["nonfinite_different"],
                                   ref["class_changed"], ref["over_1e6"], ref["over_1e3"]])
    dst = tmp_path/"sample.npz"
    replay.pack(dst, dict(commands=pred), {}, {})
    with np.load(dst) as a:
        recovered = np.unpackbits(a["commands"], axis=-1, count=3, bitorder="little")
        np.testing.assert_array_equal(pred, recovered)
    with pytest.raises(ValueError):
        replay.pack(dst, {}, {}, {})


def test_positions_and_starts_are_different():
    from scripts.summarize_wave10_platform import events, predicates
    v = np.zeros((9, 2, 3, 500), dtype=bool)
    v[0, 0, 0, 200:] = True
    v[1, 0, 0, 190:] = True
    v[1, 1, 0, 180:] = True
    v[1, 1, 1, 499] = True
    m = predicates(v)
    report = events(m["alarm_changed"].any(axis=0))
    assert report == dict(slots=321, starts=2, first=181, median_first=340.5,
                          last_first=500, affected_20=0, affected_50=0, affected_100=0,
                          affected_200=1, affected_500=2)
    assert not m["alarm_only_host"][0].any()
    assert events(m["alarm_only_host"][1])["slots"] == 321
    assert events(m["alarm_only_original"][0])["first"] is None
