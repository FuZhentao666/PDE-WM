"""Check generated-data linkage without reading or fitting a policy."""
import copy
import json
import types

import numpy as np
import pytest

from paper.wave10.review import precision
from scripts import build_wave10_input_packet as builder


def group():
    ds=511013
    sha=builder.digest
    sizes=dict(train_100=400,val_id=32,test_id=256,test_ood=256)
    raw={k:[sha([k,i]) for i in range(n)] for k,n in sizes.items()}
    gen=dict(sizes=sizes,starts=raw,initial_id={k:sha(r) for k,r in raw.items()},
             hashes={k:sha([k]) for k in sizes},ds=ds)
    hashes=dict(initial=gen["initial_id"]["test_id"],noise=sha("noise"),mask=sha("mask"),forcing=None)
    inputs=sha(hashes)
    bank=dict(eval_seed=740000+ds,n=256,horizon=500,hashes=hashes,input_id=inputs)
    prep=dict(anchor_id="prepared",split_id=gen["hashes"]["train_100"])
    teachers=[]
    for j in range(8):
        info=dict(training_seed=5000000+100*ds+j,split="train_100",anchor_id="prepared",
                  input_id=sha(["teacher",j]),stream_id=sha(["stream",j]))
        teachers.append(dict(configuration=dict(n=256,horizon=192,shard=j),metrics=info))
    stream=sha([t["metrics"]["stream_id"] for t in teachers])
    panels=[]
    for t in (601,42):
        entries={}
        obs={}
        for name in (("fir",) if t==42 else ("contrast","state","direct")):
            k=f"{name}_extended_0.5_history"
            obs[k]=dict(seed=t,anchor_id="prepared",stream_id=stream)
            entries[k]=dict(input_id=inputs)
        config=dict(seed=t,n=256,horizon=500,refine=1,intensity=1.,schedule="stationary")
        info=dict(input_id=inputs,observer=obs,rows=entries,zero_id="z",evaluation_seed=740000+ds)
        panels.append(dict(configuration=config,metrics=info))
    return {"generate":[dict(metrics=gen)],"prepare":[dict(metrics=prep)],"teach":teachers,
            "bank":[dict(configuration=dict(schedule="stationary"),metrics=bank)],"panel":panels}


def test_assignment_and_overlap():
    g=group()
    seen=set()
    r=builder.validate("ks",511013,g,seen)
    assert len(r["teachers"])==8 and len(seen)==944
    with pytest.raises(ValueError,match="Repeated"):
        builder.validate("ks",511013,g,seen)


@pytest.mark.parametrize("mutator",[
    lambda g:g["panel"][1]["metrics"].update(zero_id="other"),
    lambda g:g["panel"][0]["configuration"].update(refine=2),
    lambda g:g["panel"][0]["configuration"].update(seed=42),
    lambda g:g["bank"][0]["metrics"]["hashes"].update(noise="changed"),
    lambda g:g["prepare"][0]["metrics"].update(split_id="wrong"),
    lambda g:g["teach"][1]["metrics"].update(stream_id="from another fit"),
    lambda g:g["teach"][1]["metrics"].update(split="test_id"),
    lambda g:g["panel"][0]["metrics"]["rows"]["state_extended_0.5_history"].update(input_id="shift"),
    lambda g:g["teach"].pop(),
])
def test_changes_fail(mutator):
    g=group()
    mutator(g)
    with pytest.raises(ValueError):
        builder.validate("ks",511013,g,set())


def test_complete_receipts():
    rows=[dict(env=k,dataset=j,sizes=dict(test_id=256)) for k in builder.ENVS for j in range(37)]
    checks={f"{r['env']}_{r['dataset']}":dict(receipt=builder.digest(r),changed=[]) for r in rows}
    ok=dict(complete=True,matched=True,regenerated=111,starts=dict.fromkeys(builder.ENVS,37*256),checks=checks)
    builder.verify(rows,ok)
    for field in ("complete","matched"):
        with pytest.raises(ValueError):
            builder.verify(rows,{**ok,field:False})
    bad=copy.deepcopy(ok)
    bad["checks"]["jets_5"]["changed"]=["noise"]
    with pytest.raises(ValueError):
        builder.verify(rows,bad)


def test_diagnostic_and_generated_code(monkeypatch):
    for k in ("ROCR_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(k,"")
    x=np.arange(12,dtype=np.float32)
    assert precision.differences(x,x)["changed"]==0
    y=x.copy()
    y[7]+=1
    assert precision.differences(x,y)["changed"]==1
    with pytest.raises(ValueError):
        precision.differences(y,x.astype(float))
    module=types.ModuleType("regenerated")
    exec(builder.code(),module.__dict__)
    assert module.SEEDS==(*builder.DATASETS,*dict(builder.BLOCKS))
    ref={"bank":{"noise":"test"},"teachers":[1,2]}
    assert module.compare(ref,json.loads(json.dumps(ref)))==[]
    assert module.compare(ref,{"bank":{"noise":"other"},"teachers":[1,3]})==["bank.noise","teachers.1"]


def test_isolated_refit_draw_resume(tmp_path,monkeypatch):
    import sys
    from scripts import replay_wave10_refit_inputs as run
    from pde_wm.wave10_precision import BLOCKS
    for k in ("ROCR_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(k,"")
    generated=types.ModuleType("regenerate")
    exec(builder.code(),generated.__dict__)
    assert generated.REFITS==run.SEEDS==tuple(d for d,_ in BLOCKS)
    seed=generated.REFITS[-1]
    sizes=dict(train_100=256,val_id=32,test_id=256,test_ood=256,test_drift=256)
    items={k:[builder.digest([k,i]) for i in range(n)] for k,n in sizes.items()}
    ids=[x for v in items.values() for x in v]
    data=dict(dataset=seed,teachers=list(range(8)),
              starts={k:dict(ordered=builder.digest(v)) for k,v in items.items()})
    monkeypatch.setitem(sys.modules,"regenerate",generated)
    monkeypatch.setattr(generated,"simulate",lambda pair:(data,ids))
    import torch
    monkeypatch.setattr(torch,"get_num_threads",lambda:1)
    monkeypatch.setattr(run,"time",types.SimpleNamespace(monotonic=iter((3.,7.)).__next__))
    first=run.regenerate((seed,tmp_path))
    monkeypatch.setattr(generated,"simulate",lambda *args:pytest.fail("Repeated draw"))
    assert first==run.regenerate((seed,tmp_path))
    path=tmp_path/(str(seed)+".json")
    body=json.loads(path.read_bytes())
    body["starts"].reverse()
    path.write_text(json.dumps(body),encoding="utf8")
    with pytest.raises(ValueError,match="order"):
        run.regenerate((seed,tmp_path))


def test_reference_assignment_and_trial_contamination():
    from scripts import check_wave10_refit_inputs as verify
    ds=verify.draw.SEEDS[0]
    sha=builder.digest
    starts={k:[sha([k,i]) for i in range(n)] for k,n in (
        ("train_100",256),("test_id",256),("val_id",32),("test_ood",256),("test_drift",256))}
    initial={k:sha(v) for k,v in starts.items()}
    fields={k:sha([k]) for k in starts}
    bank=dict(initial=initial["test_id"],forcing=sha(0),noise=sha(1),mask=sha(2))
    gen=dict(starts=starts,initial_id=initial,split_hashes=fields,
             bank=dict(eval_seed=740000+ds,hashes=bank,input_id=sha(bank)))
    teachers=[dict(input_id=sha([j]),ds=ds,training_seed=5000000+100*ds+j,
                   split="train_100") for j in range(8)]
    a=dict(dataset_seed=ds,environment="jets",metrics=gen)
    b=dict(dataset_seed=ds,environment="jets",metrics=dict(prepare_id=sha(gen),continuations=teachers))
    row=verify.reference(ds,a,b)
    assert row["starts"]["test_id"]["ordered"]==sha(starts["test_id"])
    assert row["teachers"]==[sha([k]) for k in range(8)]
    teachers.reverse()
    with pytest.raises(ValueError,match="teacher"):
        verify.reference(ds,a,b)
    teachers.clear()
    with pytest.raises(ValueError,match="Incomplete"):
        verify.reference(ds,a,b)


def test_all_refit_receipts_and_source(monkeypatch):
    from scripts import check_wave10_refit_inputs as verify
    from hashlib import sha256
    rows=[dict(dataset=ds) for ds in verify.draw.SEEDS]
    monkeypatch.setattr(builder,"code",lambda:b"code")
    summary=dict(generated=320,starts=337920,splits=1600,teachers=2560,
                 workers=14,threads=1,complete=True,process_seconds=1.,
                 source=sha256(b"code").hexdigest(),
                 receipts={str(r["dataset"]):builder.digest(r) for r in rows})
    assert verify.validate(rows,summary)==rows
    with pytest.raises(ValueError,match="Incomplete"):
        verify.validate(rows[:-1],summary)
    with pytest.raises(ValueError,match="generator"):
        verify.validate(rows,dict(summary,source="bad"))
    summary["receipts"][str(rows[-1]["dataset"])]="0"*64
    with pytest.raises(ValueError,match="discrepancy"):
        verify.validate(rows,summary)


def test_jets_projection_differences():
    import torch
    rng=np.random.default_rng(1111)
    white=rng.normal(size=(32,1,64,64)).astype("f4")
    kernel=np.exp(-np.arange(64*33).reshape(64,33)*.01).astype("f4")
    starts=precision.rebuild(torch,white,kernel)
    data={"gaussian":white,"initial":starts,"filter_spec":kernel}
    assert all(v["changed"]==0 for v in precision.crossed(data,data).values())
    altered=white.copy()
    altered[0,0,32,27]+=.25
    updated=dict(data,gaussian=altered,initial=precision.rebuild(torch,altered,kernel))
    check=precision.crossed(updated,data)
    assert check["fixed_gaussian_and_filter"]["changed"]==0
    assert check["fixed_gaussian"]["changed"]==0
    assert 0<check["change_gaussian_locally"]["changed"]<=4096


def test_platform_uses_two_distinct_recipes():
    from scripts import check_wave10_refit_inputs as verify
    record=json.loads((builder.ROOT/"results/wave10_archive/evidence/refit_precision.json").read_bytes())
    summary=verify.platform_check(record)
    assert summary["gaussian"]["changed"]==84791 and summary["initial"]["changed"]==5922329
    assert summary["fixed_gaussian"]["changed"]==0
    with pytest.raises(ValueError,match="mismatch"):
        verify.platform_check(record,{"17150033":"unrelated"})
    record["blocks"].reverse()
    with pytest.raises(ValueError,match="Different"):
        verify.platform_check(record)
