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


def test_recorded_costs_match_both_programs(case):
    from scripts import check_wave10_rehearsal as chk
    rng=np.random.default_rng(151)
    z=[dict(costs=rng.normal(size=(5,5,256,4)).astype("f4"),
            first=rng.choice([18,20,100,350,499,-1],size=(5,256,4)))for _ in range(2)]
    z[1]["costs"][1,1,1,3]=np.nan
    z[0]["costs"][2,4,20,0]=np.nan
    z[1]["costs"][2,4,20,0]=np.nan
    assert chk.summarize(*z)==case.differences(*z)
    assert chk.schedule()["configuration"]["block"]==0
    assert chk.PRIMARY["ds"]==17150033 and chk.PRIMARY["seed"]==130019
    assert all(sha256(pkg.sources()[k]).hexdigest()==v for k,v in chk.FILES.items())


def test_reject_wrong_program_and_retain_failure(tmp_path):
    from scripts import check_wave10_rehearsal as chk
    demo=tmp_path/"example.zip"
    pkg.build(demo)
    inputs=tmp_path/"inputs.zip"
    with ZipFile(inputs,"w") as f:
        f.writestr("refits.json","[]")
    base=tmp_path/"test"
    with pytest.raises(SystemExit) as done:
        chk.launch(base,demo,inputs)
    assert done.value.code!=0
    record=json.loads((base/"attempt_001/attempt.json").read_bytes())
    assert record["status"]=="failed" and "incomplete inputs" in record["failure_reason"]
    assert json.loads((base/"attempt_001/started.json").read_bytes())["status"]=="running"
    with ZipFile(demo,"w") as f:
        f.writestr("example.py","raise RuntimeError")
    with pytest.raises(ValueError,match="Wrong simulation"):
        chk.launch(base,demo,inputs)


def test_endpoint_receipt(tmp_path,case):
    from scripts import check_wave10_rehearsal as chk
    from scripts.wave10_stream_jobs import put,digest
    expected=dict(dataset=17150033)
    put(tmp_path/"identity.json",dict(expected=expected,observed=expected))
    orig=chk.ref.blank(False)
    orig["costs"].fill(0.)
    orig["costs"][...,:2]=np.arange(1,6,dtype="f4")[None,:,None,None]
    np.savez(tmp_path/"endpoints.npz",**{k:v for k,v in orig.items() if k!="aborted"})
    doc=dict(threads=1,device="cpu",source=chk.FILES,teacher_id="d"*64,basis_id="a"*64,
             models={key:f"{i:064x}" for i,key in enumerate(case.POLICIES[1:])},shards=8,horizon=500,updates=800,
             test_starts=256,continuation=192,checks=dict(total_local=512000),seconds=100.,
             files={k:sha256((tmp_path/k).read_bytes()).hexdigest() for k in ("identity.json","endpoints.npz")},
             matched=expected,valid_frames=300000)
    put(tmp_path/"receipt.json",doc)
    put(tmp_path/"assignment.json",dict(**chk.schedule(),checkpoint=doc["models"],metrics=digest(doc),
        pid=22,status="complete",failure_reason=None,node="test",exit_code=0,runtime=100.,earlier_attempts=[],
        artifact_path="wave10_archive/rehearsal/endpoints.npz"))
    record,receipt,data=chk.verify_run(tmp_path)
    np.testing.assert_array_equal(data["costs"],orig["costs"])
    (tmp_path/"identity.json").write_bytes(b"{}")
    with pytest.raises(ValueError,match="File digest mismatch"):
        chk.verify_run(tmp_path)


def test_report_verifies_all_cpu_horizons(tmp_path,monkeypatch):
    from scripts import check_wave10_rehearsal as chk, wave10_report_followups as report
    root=tmp_path/"rehearsal"
    assert report.rehearsal(tmp_path)==""
    root.mkdir()
    (root/"assignment.json").write_text(json.dumps(dict(runtime=120,earlier_attempts=[])))
    before=chk.ref.blank(False)
    after=chk.ref.blank(False)
    for z in (before,after):
        z["costs"].fill(0)
    before["first"][1,14,2]=20
    after["first"][1,16,3]=22
    after["costs"][1,:,16,3]=np.nan
    actual=chk.summarize(before,after)
    monkeypatch.setattr(chk,"check",lambda a:actual)
    def save():
        with (root/"comparison.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(actual[0]))
            writer.writeheader()
            writer.writerows(actual)
    save()
    result=report.rehearsal(tmp_path)
    assert "新增 1 个，消失 1 个" in result and "CPU 无效" in result and "—" in result
    table=actual[1]
    table["cost_changed"]+=1
    save()
    table["cost_changed"]-=1
    with pytest.raises(ValueError,match="Unverified CPU"):
        report.rehearsal(tmp_path)
