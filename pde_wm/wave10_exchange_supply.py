"""New training inputs for the four prespecified geometry contrasts."""
from pathlib import Path

from scripts import reserve_wave10_exchange as plan
from pde_wm.wave10 import common as cm
from pde_wm.wave10_risk_io import read,entries,digest

LABEL="exchange_training"
LOCK="878504f37b98d6693c38ccae01d9cc817ab0d19c1ca3078a3ef06fa23397c4ec"
REGISTRATION="d2fdfe8e8619f386f350c9a2b7fac3ad2c8d9b88"


def sealed():
    assert cm.sha(plan.RESERVATION)==LOCK
    note=read(plan.RESERVATION)
    assert note["revision"]==REGISTRATION and note["rows"]==plan.schedule() and not note["links"]
    assert note["procedure"]==cm.sha(plan.__file__)
    assert note["protocol"]==cm.sha(plan.prior.SOURCE/"docs/WAVE10_RISK_EXCHANGE.md")
    assert plan.HOME==cm.ROOT and plan.HOME/"data"==cm.DATA
    return note


def deposits():
    return [dict(**{k:q[k] for k in ("env","block","ds","seed","id")},role=LABEL,backend="cpu",
                 stage="supply",training=str(plan.HOME),precision="native CPU training.prepare and holdout generator",
                 phase="prepare",bank_size=64,registration=LOCK) for q in plan.schedule()]


def roster(name,parent):
    sealed()
    if name=="supply":
        assert parent is None
        return deposits()
    from pde_wm import wave10_exchange_fit as training
    return training.roster(name,parent)


def verify(c,stamp):
    path,raw=plan.refit.paths(c)
    assert read(path/"ready.json")==stamp and stamp["config"]==c
    assert cm.sha(raw)==stamp["dataset_sha256"] and cm.sha(path/"anchor.pt")==stamp["anchor_sha256"]
    count,_,_,_,val=cm.SPECS[c["env"]]
    assert stamp["fingerprint"]["sizes"]==dict(train_100=count,val_id=val,test_id=64,test_ood=64,test_drift=64)
    return dict(anchor=stamp["anchor"]["anchor_id"],dataset=stamp["dataset_sha256"],
                ready=cm.sha(path/"ready.json"),anchor_file=stamp["anchor_sha256"])


def execute(c,target):
    assert Path(c["training"])==plan.HOME and target.parent.parent.parent==plan.GROUP
    sealed()
    if c["stage"]=="supply":
        assert c in deposits()
        status=plan.refit.prepare(c)
        ready=read(cm.base(c["env"],c["ds"])/"ready.json")
        assert digest(status)==digest(ready)
        files=verify(c,ready)
        return dict(config=c),dict(config=c,receipts=files,fingerprint=ready["fingerprint"])
    from pde_wm import wave10_exchange_fit as training
    return training.execute(c,target)


def closed(group,revision):
    assert any(p.read_text().split()[0]=="0" for p in (plan.ROOT/"logs").glob("g30_"+group+"*.exit"))
    tasks=entries(plan.GROUP/group,revision)
    for c,f,attempts in tasks:
        last=attempts[-1]
        assert last["parent_exit"]["code"]==0 and last["parent_exit"]["pid"]==last["pid"]
        assert c["role"]==LABEL and c["registration"]==LOCK
    return tasks


def deposited(revision):
    out={}
    for want,(c,path,attempts) in zip(deposits(),closed("supply",revision),strict=True):
        assert c==want
        info=read(path/"summary.json")
        assert info["config"]==c
        ready=read(cm.base(c["env"],c["ds"])/"ready.json")
        assert info["receipts"]==verify(c,ready) and info["fingerprint"]==ready["fingerprint"]
        out[c["id"]]=dict(input=info["receipts"],digest=attempts[-1]["summary"],
                          job=path.parent.name,attempt=path.name,revision=revision)
    return out
