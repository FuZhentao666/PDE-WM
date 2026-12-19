from zipfile import ZipFile
import json

import numpy as np
import pytest

from paper.wave10.review import audit
from scripts import build_wave10_supplement as bundle


def test_archive_accepts_theory_subset_and_refuses_reuse(tmp_path):
    src=tmp_path/"inputs"
    src.mkdir()
    for e in audit.BASE:
        with ZipFile(src/(e+"-audit.zip"),"w") as z:
            for file in (*audit.PACKETS[e],"README.md"):
                data=(bundle.SOURCE/file).read_bytes().replace(b"\r\n",b"\n") if file.endswith(".py") else b""
                z.writestr(file,data)
    for name in audit.DERIVED:
        (src/name).write_bytes(b"")
    bundle.assemble(bundle.ROOT/"results",src,True)
    out=tmp_path/"verified"
    result=audit.audit(src,out,["ratio"])
    assert result["partial"] and not result["complete_run"]
    assert json.loads((out/"verified.json").read_bytes())==result
    with pytest.raises(FileExistsError):
        audit.audit(src,out,["ratio"])
    with pytest.raises(ValueError,match="Unavailable"):
        audit.audit(src,tmp_path/"x",["feedback"])
    (src/"windows.py").write_bytes(b"changed")
    with pytest.raises(ValueError,match="Modified"):
        audit.inventory(src)


@pytest.mark.parametrize("value",[b"c:/Users/name",b"/home/person",b"github.com/anon",
                                  b"bw-worker9",b"pde_wm",b"copyright",b"x@institution.edu"])
def test_attribution_check(value):
    with pytest.raises(ValueError,match="attribution"):
        bundle.clean_text("item",value)


@pytest.mark.parametrize("unsafe",["../name","sub/path","name.py"])
def test_zip_allowlist(tmp_path,unsafe):
    raw=tmp_path/"bad.zip"
    with ZipFile(raw,"w") as z:
        for s in (*audit.PACKETS["rotation"],"README.md",unsafe):
            z.writestr(s,b"")
    with pytest.raises(ValueError,match="Unexpected contents"):
        audit.extract(raw,"rotation",tmp_path/"check")
    assert not (tmp_path/"check").exists()


def test_csv_validation_preserves_large_integers_and_blanks(tmp_path):
    expected=tmp_path/"a"
    trial=tmp_path/"b"
    first="label,integer,float,empty\nks,99999999999999999999,2.0,\n"
    expected.write_text(first,encoding="utf-8")
    trial.write_text(first.replace("2.0","2.00000000001"),encoding="utf-8")
    assert audit.match(expected,trial)==1
    for v in [first+"a,b,c,d\n",first.strip()+"0.0\n",first.replace("99,","98,"),
              first.replace("ks","jets"),first.replace("2.0","2.0001"),first.replace("2.0","NaN")]:
        trial.write_text(v,encoding="utf-8")
        with pytest.raises(ValueError):
            audit.match(expected,trial)


def test_endpoint_and_alarm_reuse():
    a,b={},{}
    for env in ("ks","jets","turb"):
        for arm,t in (("zero",0),("contrast",500)):
            x=np.full((32,1,256,4),-1.)
            x[...,0]=1.
            x[:,0,1,1]=50
            y=np.zeros((32,256,4))
            y[...,1]=1.
            y[...,2]=501
            y[:,1,2]=50
            a[f"block_{env}_{arm}"]=x
            b[f"cut_{env}_{t}"]=y
    a["block_turb_zero"][0,0,0,0]=np.nan
    b["cut_turb_0"][0,0,1]=np.nan
    assert audit.shared(a,b)==dict(matched=49152,missing=1)
    x=b["cut_turb_0"]
    x[0,0,1]=0
    with pytest.raises(ValueError,match="endpoint"):
        audit.shared(a,b)
    x[0,0,1]=np.nan
    x[0,1,2]=51
    with pytest.raises(ValueError,match="alarm"):
        audit.shared(a,b)
