"""No assigned bank or experimental outcome is used here."""
from copy import deepcopy
import pytest
import torch
from pde_wm import wave10_margin as s
from scripts import run_wave10_margin as jobs


class Reader:
    def __init__(self):
        self.history=[]

    def update(self,step,y,mask,prev):
        assert step==len(self.history) and mask.eq(1).all()
        self.history.append(prev.clone())
        self.memory=torch.zeros_like(prev)[None]
        return y,y[:,:8]


@pytest.fixture(scope="module")
def data():
    before=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        b,_=s.source.inputs("jets",813027,848121,3,4)
        panel=s.subset(b,2)
        reader=Reader()
        trace=s.simulate(panel,"jets","low",reader,"cpu",False)
        yield panel,trace,reader
    finally:
        torch.set_num_threads(before)


def test_budget_and_banks():
    task=list(jobs.tasks())
    old={c["experiment_id"]:c for c in jobs.parent.tasks()}
    assert len(task)==len({c["experiment_id"] for c in task})==len(old)==192
    assert len({c["parent"] for c in task})==192
    for c in task:
        q=old[c["parent"]]
        for k in ("train_ds","seed","ds","env","evaluation","physics","scheme"):
            assert c[k]==q[k]
        assert c["subset"]==list(range(16)) and c["n"]*4==q["n"]==64
        assert c["fractions"]==[0,.25,.5,.75,1] and len(c["arms"])==9


def selection():
    e=torch.tensor([1,.9,.8,.7,.6],dtype=torch.float64).expand(8,3,5).clone()
    gap=torch.tensor([0,.02,.16,.36,.81],dtype=torch.float64).expand_as(e).clone()
    trial=torch.zeros(8,3,8)
    invalid=torch.zeros(8,3,dtype=torch.bool)
    tail=torch.tensor([.2,.05,.5,.6,.7],dtype=torch.float64).expand(4,3,5).clone()
    return (e,gap,trial,invalid,tail,torch.tensor(s.GAMMA,dtype=torch.float64),
            torch.tensor(s.SCALES,dtype=torch.float64))


def test_monotonic_feasibility_and_value_of_lookahead():
    data=selection()
    choices,flag,*_=s.evaluate(*data)
    assert not flag.any() and choices[:,0].tolist()==[4,3,2,1]*2
    data[4].zero_()
    updated=s.evaluate(*data)[0]
    assert updated[:,0].tolist()==[4,3,2,2]*2


def test_tolerance_ties_and_invalid():
    data=selection()
    e,g,_,bad,tail,_,_=data
    e[0,0]=1.
    e[0,0,4]-=1.e-10
    e[0,1]=torch.tensor([1.,.9,.8,.8,.8])
    e[0,2,3]=float("nan")
    bad[1,0]=True
    tail[0,0,1]=float("nan")
    tail[1,2,4]=float("inf")
    out=s.evaluate(*data)
    assert out[0][0].tolist()==[0,2,0]
    assert out[0][1,0]==0 and out[1][1,0]
    assert out[1][0,2] and out[1][3,2]
    assert not out[1][2,0] and out[0][2,0]==2 and out[-1][0,0]


def test_input_geometry_and_terminal(data):
    panel,trace,reader=data
    assert panel["sites"].shape==(36,2)
    assert panel["jets"].shape[0]==8 and panel["drive"].shape[:2]==(2,4)
    assert not trace["tail"][:,:,-1].any()
    previous=torch.stack(reader.history,dim=1).view(4,2,4,8)
    assert not previous[:,:,0].any()
    assert torch.equal(previous[:,:,1:],trace["executed"][:4,:,:-1].float())
    check=s.audit(trace,(2,4))
    assert check["periods"]==9*2*4
    assert check["solver_branches"]==41*2*4+20*2*3
    for name,row in check["rows"].items():
        assert row["numerical"]==[-1,-1]
        if name=="zero":
            continue
        end=row["by_horizon"]["4"]
        assert min(end["slack"])>=0 and sum(sum(end["count"+str(j)]) for j in range(5))==8
        if name.endswith(("full","continuation")):
            assert min(end["regret"])>=0 and min(end["improvement"])>=0


def test_no_future_commands(data):
    bank,trace,_=data
    changed=deepcopy(bank)
    changed["drive"][:,1]*=-2
    other=s.simulate(changed,"jets","low",Reader(),"cpu",False)
    assert torch.equal(trace["trial"][:,:,0],other["trial"][:,:,0])
    assert torch.equal(trace["energy"][:,:,0],other["energy"][:,:,0])
    assert (trace["tail"][:,:,0]-other["tail"][:,:,0]).abs().max()>0
    keep=[i for i in range(8) if i not in s.LONG]
    assert torch.equal(trace["choice"][keep,:,0],other["choice"][keep,:,0])


@pytest.mark.parametrize("target",["terminal","decision","command","distance","zero"])
def test_tamper_rejected(data,target):
    trace=deepcopy(data[1])
    if target=="terminal":
        trace["tail"][3,0,-1,0]=2
    if target=="decision":
        trace["choice"][0,0,0]=(trace["choice"][0,0,0]+1)%5
    if target=="command":
        trace["executed"][1,0,1,0]+=.001
    if target=="distance":
        trace["distance"][1,0,1,0]=.01
    if target=="zero":
        trace["zero"][0,0]+=.01
    with pytest.raises(ValueError):
        s.audit(trace,(2,4))


def test_single_path_field_replay(data):
    """Check one history and every first-step alternative outside the batched layout."""
    bank,trace,_=data
    sp=s.spectral
    op=sp.FourierFlow(64,21,100,.005)
    drive=sp.spatial_map(sp.forcing_basis(),64,"cpu")
    mapping=sp.spatial_map(bank["jets"],64,"cpu")
    def advance(x,step,u):
        f=sp.linear_combination(bank["drive"][:1,step],drive,64)
        if u is not None:
            f=f+sp.linear_combination(u.view(1,8),mapping,64)
        for _ in range(10):
            x=op.step(x,f)
        return x
    for q,policy in enumerate(s.FULL):
        x=sp.embed(bank["initial"][:1],64)
        for step in range(4):
            p=trace["trial"][policy,0,step].double()
            opts=[advance(x,step,p*r) for r in s.SCALES]
            for i,value in enumerate(opts):
                cost=.5*op.physical(value).square().mean()
                dist=.5*op.physical(value-opts[0]).square().mean()
                assert cost==pytest.approx(float(trace["energy"][policy,0,step,i]),abs=1.e-10)
                assert dist==pytest.approx(float(trace["distance"][policy,0,step,i]),abs=1.e-12)
                if step<3:
                    after=advance(value,step+1,None)
                    assert .5*op.physical(after).square().mean()==pytest.approx(
                        float(trace["tail"][q,0,step,i]),abs=1.e-10)
            x=opts[int(trace["choice"][policy,0,step])]
