"""Public review should fail closed and leave the checkout untouched."""
import gzip
import json

import pytest

from scripts import reproduce_wave10 as check


def test_numeric_tolerance_preserves_discrete_outcomes():
    check.values({"x": [1., None, False]}, {"x": [1.+1.e-9, None, False]}, "ok")
    for old, new in [(False, 0), ("1.0", 1.), (10**15, 10**15+1), (10**15, float(10**15)),
                     (1., 1.0001), ([0], [0, 0]), ({"defined": None}, {}),
                     ({"x": None}, {"x": 0.}), ([True], [1])]:
        with pytest.raises(ValueError):
            check.values(old, new, "bad")


@pytest.mark.parametrize("line", ['{"a":1,"a":1}', "[NaN]", "[Infinity]", "[1e500]"])
def test_no_duplicate_or_invalid_aggregate(tmp_path, line):
    path = tmp_path/"data.json.gz"
    with gzip.open(path, "wt") as f:
        f.write(line)
    with pytest.raises(ValueError):
        check.read(path)


def test_csv_missingness_and_structure(tmp_path):
    a, b = tmp_path/"a.csv", tmp_path/"b.csv"
    a.write_bytes(b"arm,p,missing\r\nA,0.5,\r\n")
    b.write_text("arm,p,missing\nA,0.5000000001,\n")
    check.compare(a, b)
    for incorrect in ["arm,p,missing\nA,0.5,0\n", "arm,p,missing\nA,0.5\n", "arm,p,missing\n",
                      "arm,p,p\nA,0.5,\n", "arm,p,missing\nB,0.5,\n"]:
        b.write_text(incorrect)
        with pytest.raises(ValueError):
            check.compare(a, b)


def test_stale_file_cannot_pass(tmp_path, monkeypatch):
    src, tmp = tmp_path/"src", tmp_path/"tmp"
    d = src/"wave10_archive"
    d.mkdir(parents=True)
    tmp.mkdir()
    (src/"wave10_manifest.json").write_text("{}")
    (d/"example.json").write_text('{"n":4}')
    review = check.Rebuild(src, tmp, 1, False)
    out = review.prepare()/"wave10_archive/example.json"
    monkeypatch.setattr(check, "run", lambda *args: None)
    with pytest.raises(ValueError, match="Missing"):
        review.rebuild((out,), "absent")
    assert not out.exists()
    with pytest.raises(ValueError, match="destination"):
        review.rebuild((tmp/"results/../../src/wave10_archive/example.json",), "escape")
    assert check.read(d/"example.json") == {"n": 4}
    monkeypatch.setattr(check, "run", lambda *args: out.write_text(json.dumps({"n": 4})))
    review.rebuild((out,), "actual")
    assert review.verified == 1


def test_partial_and_simulation_flags_never_mix(monkeypatch):
    actions = []
    monkeypatch.setattr(check, "run", lambda *args: actions.append(args))
    for args in [["--only", "phase"], ["--simulate"], ["--cards", "5"],
                 ["--simulate", "--run-root", "a", "--cards", "0", "0"],
                 ["--simulate", "--run-root", "a", "--cards", "0", "--partial"]]:
        with pytest.raises(SystemExit):
            check.main(args)
    assert not actions
    check.main(["--simulate", "--run-root", "a", "--cards", "4", "5", "--workers", "10"])
    job, = actions
    assert job[0] == "replay_wave10_supplements"
    assert "--execute" in job and "--with-core" in job
    assert job[-5:] == ("--slots", 10, "--cards", 4, 5)


def test_suite_scope(tmp_path):
    assert check.suites(tmp_path, False, None) == check.SUITES
    assert "internal" not in check.suites(tmp_path, True, None)
    assert check.suites(tmp_path, True, ["phase", "phase", "failure"]) == ("failure", "phase")
    assert check.suites(tmp_path, True, ["internal"]) == ("internal",)


def test_synthetic_reference_is_chosen_before_reading_the_result(monkeypatch,tmp_path):
    from pathlib import Path
    root=check.ROOT/"results"
    for name in check.SYNTHETIC:
        item=Path("wave10_archive")/name/"verification.json"
        with monkeypatch.context() as m:
            m.setattr(check.sys,"platform","linux")
            assert check.published(root,item)==root/"wave10_archive/runtime/linux"/name/"verification.json"
        with monkeypatch.context() as m:
            m.setattr(check.sys,"platform","win32")
            assert check.published(root,item)==root/item
    for p in ("wave10_archive/internal/primary.csv","wave10_archive/theory/stage_bound.json",
              "wave10_archive/failure/verification.json"):
        assert check.published(root,Path(p))==root/p
    bad=tmp_path/item
    bad.parent.mkdir(parents=True)
    bad.write_text("{}")
    with pytest.raises(ValueError,match="Changed synthetic"):
        check.published(tmp_path,item)


def test_platform_records_agree_on_all_nonnumeric_fields():
    def same_discrete(x,y):
        assert type(x) is type(y)
        if type(x) is dict:
            assert x.keys()==y.keys()
            for k in x:
                if k not in ("torch","torch_version"):
                    same_discrete(x[k],y[k])
        elif type(x) is list:
            for a,b in zip(x,y,strict=True):
                same_discrete(a,b)
        elif type(x) is not float:
            assert x==y
    root=check.ROOT/"results/wave10_archive"
    for k in check.SYNTHETIC:
        same_discrete(check.read(root/k/"verification.json"),check.read(root/"runtime/linux"/k/"verification.json"))


def test_nested_csv_vector():
    check.values("[1.0, 2, 0.2]", "[1.00000000001, 2, 0.1999999999999]", "witness", csv_cell=True)
    for wrong in ("[2.0,2,0.2]", "[1.0,2.0,0.2]", "[1.0, 2]", "[1.0,2,0.2,0]", "[1.0,2,0.201]"):
        with pytest.raises(ValueError):
            check.values("[1.0, 2, 0.2]", wrong, "witness", csv_cell=True)


def test_earlier_start_certificate_does_not_release_an_unfinished_followup(tmp_path):
    for name in ("charge","jets_precision"):
        d=tmp_path/"wave10_archive"/name
        d.mkdir(parents=True)
        (d/"preflight.json.gz").write_bytes(b"input only")
        assert name not in check.suites(tmp_path,True,None)
        (d/"manifest.json").write_bytes(b"{}")
        assert name in check.suites(tmp_path,True,None)
