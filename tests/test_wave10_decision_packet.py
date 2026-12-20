from copy import deepcopy
import csv
from itertools import product
from zipfile import ZipFile

import pytest

from paper.wave10.review import decision_audit as read
from scripts import build_wave10_decision_packet as pack


def test_menu_rejects_illegal_clock_angle_and_alias():
    values=[[1,3],[12,30],[-14,57],[801,1299]]
    record=dict(key=[0,5,498],age=9,values=values,labels=[],menu=[],intervals=[])
    for signs in product((0,1),repeat=4):
        date,y,x,b=[row[k] for row,k in zip(values,signs)]
        m=dict(r=date,trial=[] if date==3 else [y,x,b])
        if m not in record["menu"]:
            record["menu"].append(m)
            record["intervals"].append([2,3])
        record["labels"].append(record["menu"].index(m))
    read.menu_check(record)
    for k in range(3):
        bad=deepcopy(record)
        if k==0:
            bad["age"]=7
        if k==1:
            bad["values"][2][0]=71
        if k==2:
            bad["labels"][-1]=0
        with pytest.raises(ValueError):
            read.menu_check(bad)


def test_rejects_metadata_and_changed_entries(tmp_path):
    for raw in (b"/home/account/scratch",b"d:/Workspace/",b"1a"*20):
        with pytest.raises(ValueError):
            pack.emit(tmp_path,{"one.md":raw})
    pack.emit(tmp_path,{"one.json":b"[1234]"})
    pack.emit(tmp_path,{"SHA256SUMS":pack.checksums(tmp_path)})
    assert read.verify(tmp_path)==1
    file=tmp_path/"one.json"
    file.write_bytes(b"[]")
    with pytest.raises(ValueError):
        read.verify(tmp_path)
    file.write_bytes(b"[1234]")
    (tmp_path/"unknown.py").touch()
    with pytest.raises(ValueError):
        read.verify(tmp_path)


def read_csv(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def test_reader_reproduces_main_bounds(tmp_path):
    import sys
    import subprocess
    root=pack.ROOT/"results"/"wave10_risk"
    z=tmp_path/"evidence.zip"
    pack.package(root,z)
    dst=tmp_path/"data"
    out=tmp_path/"checked"
    with ZipFile(z) as p:
        p.extractall(dst)
    assert read.verify(dst)>=19
    subprocess.run([sys.executable,"-B","-I","decisions.py","--out",str(out)],cwd=dst,check=True)
    origin=root/"development"
    for label in ("history","clock","bit"):
        name="last_"+label+".csv"
        assert (origin/name).read_bytes()==(out/name).read_bytes()
    rows=read_csv(out/"queries.csv")
    adaptive=read_csv(origin/"query_events.csv")
    static=read_csv(origin/"query_contrast.csv")
    assert len(rows)==715
    for q,a,b in zip(rows,adaptive,static,strict=True):
        for k in ("fit","start","t","accepted","k"):
            assert q[k]==a[k]==b[k]
        assert q["required"]==a["required"]==a["depth"]
        for v in ("lo","hi"):
            assert q["adaptive_det_"+v]==a["det_"+v]
            assert q["adaptive_mix_"+v]==a["mix_"+v]==b["adaptive_"+v]
            assert q["pre_mix_"+v]==b["pre_"+v]
