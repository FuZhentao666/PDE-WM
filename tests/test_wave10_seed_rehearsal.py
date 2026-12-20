"""Train and compare are deliberately separate in the anonymous rehearsal."""
import csv
from hashlib import sha256
import io
import json
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from scripts import build_wave10_example as pkg
from tests.test_wave10_precision_export import fake


@pytest.fixture(scope="module")
def case():
    code=pkg.sources()["from_seed.py"]
    assert b"import pde_wm" not in code and b"torch.load" not in code
    c=ModuleType("from_seed")
    exec(code,c.__dict__)
    return c


def test_preflight_order_and_identity(tmp_path,case):
    path=tmp_path/"inputs.zip"
    rows=[]
    for i in range(320):
        rows.append(dict(dataset=case.seeds(i)[0],env="jets",teachers=[f"{j:064x}" for j in range(8)],
                         input_id="1"*64,fields=dict(train_100="2"*64),
                         starts={k:{"ordered":"3"*64} for k in ("train_100","test_id")},
                         sizes=dict(train_100=256,val_id=32,test_id=256,test_ood=256,test_drift=256)))
    with ZipFile(path,"w") as z:
        z.writestr("refits.json",json.dumps(rows))
    assert case.assignment(path,0)["dataset"]==17150033 and case.assignment(path,319)["label"]==141822
    with pytest.raises(ValueError,match="block"):
        case.assignment(path,-1)
    with ZipFile(path,"w") as z:
        z.writestr("refits.json",json.dumps(rows[::-1]))
    with pytest.raises(ValueError,match="Reordered"):
        case.assignment(path,5)


def test_telemetry_including_invalid_reference(tmp_path,case):
    prev=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        traces,scores=fake(256,500)
        path=tmp_path/"traces.npz"
        np.savez(path,**{k:v.numpy() for k,v in traces["trace"].items()})
        diagnostics=dict(zip(case.POLICIES,scores["rows"].values(),strict=True))
        report=dict(policies=list(case.POLICIES),device="cpu",threads=1,plant="jets",study_size=True,
                    test_starts=256,horizon=500,shards=8,continuation=192,updates=800,scale=.25,
                    train_episodes=256,diagnostics=diagnostics)
        data=case.endpoints(report,path)
    finally:
        torch.set_num_threads(prev)
    assert data["costs"].shape==(5,5,256,4) and (data["first"][:,0,3]==6).all()
    assert data["first"][1,1,1]==14 and data["first"][4,255,0]==500
    assert np.isnan(data["costs"][:,:,0,3]).all()
    rows=case.differences(data,data)
    assert len(rows)==30 and rows[-1]["cpu"]==3 and not rows[-1]["lost"]
    assert all(row["gain_delta"] is None and row["gain_changed"]==0 for row in rows if row["policy"]!="union")
    diagnostics["contrast"]["first_latent"][1]=13
    with pytest.raises(ValueError,match="alarm"):
        case.endpoints(report,path)


def test_external_reference_frozen_and_no_change_of_block(tmp_path,case):
    def h(data):
        return sha256(data).hexdigest()
    start=h(json.dumps(["00"*32]*256,separators=(",",":")).encode())
    spec=dict(block=0,dataset=17150033,label=130019,test_starts=start,train_starts=start)
    (tmp_path/"identity.json").write_text(json.dumps(dict(observed=spec,expected=spec)))
    data=dict(first=np.full((5,256,4),-1,np.int16),costs=np.ones((5,5,256,4),np.float32),
              code=np.zeros((5,256),np.uint8))
    data["first"][1,1,1]=99
    np.savez(tmp_path/"endpoints.npz",**data)
    fields={k:h((tmp_path/k).read_bytes()) for k in ("identity.json","endpoints.npz")}
    info=dict(files=fields,matched=spec)
    (tmp_path/"receipt.json").write_text(json.dumps(info))
    b=io.BytesIO()
    data["first"][1,1,1]=-1
    data["first"][3,90,2]=28
    data["costs"][4,-1,6,3]+=4.
    np.savez(b,costs=data["costs"][None],first=data["first"][None],initial=np.zeros((1,1056,32),np.uint8))
    inv=dict(arms=list(case.POLICIES),assignment=[case.seeds(0)],horizons=list(case.HORIZONS),
             sha256={"panels.npz":h(b.getvalue())})
    file=tmp_path/"refits.zip"
    with ZipFile(file,"w") as z:
        z.writestr("inventory.json",json.dumps(inv))
        z.writestr("panels.npz",b.getvalue())
    args=SimpleNamespace(run=tmp_path,refits=file,out=tmp_path/"compare.csv")
    case.compare(args)
    with args.out.open() as f:
        rows=list(csv.DictReader(f))
    assert rows[-1]["added"]==rows[-1]["lost"]=="1" and rows[-2]["gain_delta"]==str(-4/256)
    with pytest.raises(FileExistsError):
        case.compare(args)
    (tmp_path/"identity.json").write_bytes(b"{}")
    with pytest.raises(ValueError,match="Changed CPU files"):
        case.compare(args)
