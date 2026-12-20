"""The publication checker must reject missing records even in numeric columns."""
import pytest
from scripts import verify_wave10_confirmation as check


def test_precision_and_shape(tmp_path):
    old,new=tmp_path/"old.csv",tmp_path/"new.csv"
    old.write_text("env,n,gain,tail\nturb,2048,3.1415,\n",encoding="utf8")
    new.write_text("env,n,gain,tail\nturb,2048,3.1415000001,\n",encoding="utf8")
    assert check.compare(old,new)==(1,1)
    for invalid in ("env,n,gain,tail\nturb,2048,3.1415,0\n","env,n,gain,tail\nturb,2049,3.1415,\n",
                    "env,n,gain,tail\nturb,2048,3.1515,\n","env,n,gain,tail\nturb,2048,3.1415\n",
                    "env,n,gain,tail\nturb,2048,3.1415,\nturb,2048,3.1415,\n","env,n,gain,tail\n"):
        new.write_text(invalid,encoding="utf8")
        with pytest.raises(ValueError):
            check.compare(old,new)


def test_require_receipt_first(tmp_path, monkeypatch):
    observed=[]
    def stop(cmd, **kw):
        observed.append(cmd)
        raise RuntimeError("no receipt")
    monkeypatch.setattr(check.subprocess,"run",stop)
    with pytest.raises(RuntimeError,match="receipt"):
        check.run(tmp_path/"inputs", tmp_path/"output", tmp_path/"missing.zip")
    assert len(observed)==1 and observed[0][-1]=="--release" and not (tmp_path/"output").exists()
