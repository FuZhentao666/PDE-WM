"""Exercise the anonymous reader without supplying any fresh observations."""
from collections import Counter
import csv

import numpy as np
import pytest

from paper.wave10.review import refits as audit
from scripts import build_wave10_precision_packet as packet
from scripts import summarize_wave10_precision as stats
from scripts import export_wave10_precision as extract


def simulated():
    data = {k: np.zeros(shape, dtype=dtype) for k, (shape, dtype) in audit.DESIGN.items()}
    ids = np.arange(414408, dtype="<i8").view("u1").reshape(-1, 8)
    data["receipts"][:, :8] = ids[:320]
    data["earlier"][:, :8] = ids[:76488]
    data["initial"][:, :, :8] = ids[76488:].reshape(320, 1056, 8)
    data["first"].fill(-1)
    data["first"][1:15, 1, 4, 1] = 17
    data["first"][13, 2, 4, 0] = 25
    data["first"][6, 4, 200, 2] = 500
    data["code"][6, 4, 200] = 3
    paid, field, fee, gain = np.moveaxis(data["costs"], -1, 0)
    rng = np.random.default_rng(76)
    field[:] = rng.uniform(7., 23., size=paid.shape).astype("f4").cumsum(2)
    fee[:, 1:] = .02
    paid[:] = field+fee
    gain[:] = (paid[:, :1]-paid)/paid[:, :1]*100
    return data


@pytest.mark.parametrize("t", [0, 3, 22, 85, 252, 255, 256])
def test_bound(t):
    a = [t]+[0]*319
    assert audit.bound(a) == stats.precision(a)


def test_masks():
    data = simulated()
    r, indicators = audit.risk(data)
    assert r["precision"]["failures"] == 15 and r["precision"]["affected"] == 14
    assert r["per_block"][13] == 1
    assert sum(v["starts"] for v in r["first"] if v["first_tick"] == -1 and
               v["arm"] == "union" and v["alarm"] == "failure") == 81920-15
    values = audit.estimates(data, indicators)
    for b in (0, 6, 13, 18, 145, 319):
        pol, pair, risk = [], [], []
        times = {(name, event): Counter() for name in (*audit.POLICIES, "union") for event in audit.EVENTS}
        stats.analyze(b, extract.content(data, b), pol, pair, risk, times)
        for key, array in values.items():
            kind, h, a, c, field = key
            row = next(v for v in (pol if kind == "policy" else pair) if v["horizon"] == int(h) and
                       v.get("arm", v.get("left")) == a and v.get("right", "") == c)
            assert array[b] == pytest.approx(row[field], abs=1.e-10)
    data["receipts"][77] = data["receipts"][100]
    with pytest.raises(ValueError, match="Repeated receipt"):
        audit.verify(data)
    data["receipts"][77, 31] = 1
    data["initial"][1, 5] = data["earlier"][301]
    with pytest.raises(ValueError, match="Reused inputs"):
        audit.verify(data)


def test_intervals(tmp_path):
    from pde_wm.wave10_batch_stats import estimate
    values = {("policy", str(i), "direct", "", "gain"): np.cos(np.arange(320)*(i+.1)) for i in range(3)}
    values[("policy", "400", "zero", "", "gain")] = np.full(320, np.nan)
    actual = audit.intervals(values)
    for k in values:
        expected = estimate(values[k])
        for x, field in zip(actual[k], ("mean", "ci_low", "ci_high"), strict=True):
            assert (x is None and expected[field] is None) or x == pytest.approx(expected[field], abs=1.e-13)
    out = tmp_path/"reference.csv"
    audit.dump(out, actual)
    audit.compare(out, actual)
    with out.open("a", newline="") as f:
        csv.writer(f).writerow(list(next(iter(actual)))+[1, 2, 3])
    with pytest.raises(ValueError):
        audit.compare(out, actual)


def test_full_synthetic_study(tmp_path, monkeypatch):
    data = simulated()
    for k, v in extract.blank(True).items():
        data[k][199] = v
    def records(folder, *, history):
        for i in range(320):
            rec = dict(earlier_attempts=[], metrics=dict(periods=640000 if i != 199 else 0))
            yield [rec, rec], {k: data[k][i] for k in extract.PLAN}
    monkeypatch.setattr(extract, "records", records)
    stats.summarize(tmp_path)
    ref, risk = packet.reference(tmp_path)
    independent, flags = audit.risk(data)
    from scripts import wave10_report_followups as report
    from scripts import plot_wave10_precision as plot
    archive = tmp_path/"jets_precision"
    archive.mkdir()
    for file in list(tmp_path.glob("*.csv"))+[tmp_path/"validation.json"]:
        (archive/file.name).write_bytes(file.read_bytes())
    assert "81,920" in report.precision(tmp_path)
    assert "未低于" in report.precision_short(tmp_path)
    plot.save(plot.render(*plot.read(archive)), tmp_path, "mock")
    assert (tmp_path/"mock.png").stat().st_size > 10000
    assert risk == independent
    computed = audit.intervals(audit.estimates(data, flags))
    assert len(ref) == len(computed) == 1000
    audit.dump(tmp_path/"comparison.csv", ref)
    audit.compare(tmp_path/"comparison.csv", computed)
