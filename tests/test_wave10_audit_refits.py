"""Only contrived data. No dependency on the evaluation directories."""
from copy import deepcopy
import pytest
import torch
from scripts import audit_wave10_exchange_refits as a


def test_file_payload_and_liveness(tmp_path):
    x={k:torch.zeros(256,193) for k in a.COMMON}
    x["action"]=torch.zeros(256,192,8)
    x["valid"]=torch.ones(256,193,dtype=torch.bool)
    x["alarm"]=torch.zeros_like(x["valid"])
    x["invalid"]=~x["valid"]
    x["invalid"][2,-3:]=True
    x["energy"][2,-3:]=float("nan")
    x["valid"][2,-3:]=False
    p=tmp_path/"t.pt"
    def save():
        header={"curls":torch.arange(4)}
        s=dict(operators=a.cm.hashes(header),invalid=1,alarm=0,valid=int(x["valid"].sum()),
               fields=a.cm.hashes(x),shard=3)
        s["stream_id"]=a.digest(s["fields"])
        torch.save(dict(header=header,stamp=s,data=x),p)
        return dict(s,sha=a.cm.sha(p),resumed=False)
    m=save()
    assert a.teacher(p,m,dict(shard=3))["omitted_frames"]==3
    with pytest.raises(ValueError,match="sampling"):
        a.teacher(p,m,dict(shard=2))
    with pytest.raises(ValueError,match="changed shard"):
        a.teacher(p,dict(m,sha="0"*64),{})
    x["valid"][2,-1]=True
    with pytest.raises(ValueError,match="mask history"):
        a.teacher(p,save(),{})


def test_input_pairing_and_repeats():
    shards=[dict(common=str(j),stream_id=f"z{j}",input_id=f"a{j//3}") for j in range(1536)]
    models=[dict(contrast=str(j),fir=str(j)) for j in range(256)]
    h=dict(rows=[dict(parts={"teacher_input":["old"]})])
    report=a.census(h,shards,models)
    assert report["teacher_input"]["unique"]==512
    with pytest.raises(ValueError,match="input repeats"):
        a.census(h,shards[:-1],models)
    twin=deepcopy(shards)
    twin[0]["common"]=twin[-1]["common"]
    with pytest.raises(ValueError,match="repeat common"):
        a.census(h,twin,models)
    h["rows"][0]["parts"]["teacher_input"].append("a18")
    with pytest.raises(ValueError,match="collision teacher_input"):
        a.census(h,shards,models)


def test_relabelled_model_or_partial_fit():
    h=dict(contrast={"w":torch.ones(2)},fir={"w":torch.ones(3)},header={"q":torch.ones(2)},map={})
    ids={k:a.cm.hashes(v) for k,v in h.items()}
    shards=[dict(valid=10,operators=ids["header"],stream_id=f"x{j}") for j in range(8)]
    key=a.digest([{},"base",[t["stream_id"] for t in shards],ids["header"]])
    info=dict(identity=key,variant="base",n_valid=80,hashes=ids,times=dict(contrast=1.,fir=.5,map=.01),resumed_at=0,
              trace=[dict(update=k) for k in list(range(1,801,50))+[800]])
    assert a.model({},"base",h,info,shards)["updates"]==800
    with pytest.raises(ValueError,match="weight bytes"):
        a.model({},"layout",h,info,shards)
    with pytest.raises(ValueError,match="incomplete optimization"):
        a.model({},"base",h,dict(info,trace=info["trace"][:-1]),shards)
