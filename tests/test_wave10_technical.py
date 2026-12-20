"""Technical replays do not add to the evidence denominator."""
from pathlib import Path
from collections import Counter

import pytest

from scripts import index_wave10_technical as t


def test_real_inspections():
    a=Path(__file__).resolve().parents[1]/"results/wave10_archive"
    rows=t.inspect(a)
    info,ledger=t.summary(rows,True)
    assert info["devices"]["cpu"]["jobs"]==333
    assert info["groups"]["inspection"]["recorded_prior_failures"]==6
    assert info["groups"]["mask"]["seconds"]==pytest.approx(9820.2)
    assert not info["complete"]
    assert len(ledger.splitlines())==334
    with pytest.raises(ValueError):
        t.summary(rows)


def example():
    return [t.row(k,f"a{i}",t.MASKS[i] if k=="mask" else t.PINS[k],"test",1.,{"id":i})
            for k,n in t.SIZES.items() for i in range(n)]


def test_record_counts_and_no_new_tests():
    rows=example()
    idx,body=t.summary(rows)
    assert idx["complete"] and idx["new_independent_tests"]==0
    assert idx["checks"]==len(rows)==2075
    assert Counter(x["device"] for x in rows)=={"cuda":1055,"cpu":1020}
    for k in idx["devices"]:
        record=idx["devices"][k]
        assert record["process_hours"]==pytest.approx(record["jobs"]/3600.)
    assert body==t.summary(rows)[1]
    with pytest.raises(ValueError):
        t.summary(rows[1:]+rows[-1:])
    # A partial release can omit an entire singleton check. Removing one
    # record within a published grouping study must still fail.
    omitted=[r for r in rows if r["study"]!="rehearsal"]
    assert not t.summary(omitted,True)[0]["complete"]
    broken=[r for r in rows if r["check_id"]!="panel_width/a42"]
    with pytest.raises(ValueError):
        t.summary(broken,True)
    with pytest.raises(ValueError):
        t.summary(omitted,False)


def test_bad_receipt():
    for code,seconds in [(t.PILOT,0),(t.PILOT,float("nan")),("123",1)]:
        with pytest.raises(ValueError):
            t.row("inspection","x",code,"test",seconds,{})


def test_technical_inventory_matches_published_device_counts():
    guide=(Path(__file__).resolve().parents[1]/"docs/WAVE10_TECHNICAL_INDEX.md").read_text(encoding="utf8")
    rows=[r.split(" | ") for r in guide.splitlines() if " | CPU | " in r or " | Accelerator | " in r]
    assert len(rows)==len(t.SIZES)
    assert f"the following {len(rows)} sets of checks" in guide
    expected=Counter(("Accelerator" if k in t.GPU else "CPU",n) for k,n in t.SIZES.items())
    assert Counter((r[1],int(r[2])) for r in rows)==expected
    assert f"{sum(t.SIZES.values()):,} technical assignments" in guide
