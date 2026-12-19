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


def test_export_arrays_and_tamper(data):
    from scripts import export_wave10_margin as export
    trace=data[1]
    report=s.audit(trace,(2,4))
    assert export.independent(trace,report,(2,4))==dict(commands=64,fractions=320,continuations=120)
    edited=deepcopy(trace)
    edited["choice"][1,1,2]=(edited["choice"][1,1,2]+1)%5
    with pytest.raises(ValueError,match="minimum"):
        export.independent(edited,report,(2,4))
    report["rows"]["oracle_continuation"]["by_horizon"]["2"]["improvement"][1]+=.1
    with pytest.raises(ValueError,match="prefix"):
        export.independent(trace,report,(2,4))


def test_pinned_assignment_and_parent():
    from scripts import export_wave10_margin as export
    lock=export.read(jobs.PIN)
    assert [len(q) for q in export.plan(lock).values()]==[32]*6
    for name in ("config_sha256","source_sha256","protocol_sha256","parent_sha256"):
        with pytest.raises(ValueError):
            export.plan(dict(lock,**{name:"7"*64}))


def test_paired_summaries(data):
    from scripts import summarize_wave10_margin as metrics
    report=s.audit(data[1],(2,4))
    table={k:[] for k in metrics.GROUPS}
    cross={}
    for scheme in s.source.SCHEMES:
        c=dict(env="jets",ds=42,scheme=scheme)
        metrics.process(dict(configuration=c,metrics=report),table,cross,(2,4))
    metrics.across(cross,table)
    assert len(set(metrics.PAIRS))==24
    assert {k:len(v) for k,v in table.items()}==dict(policy=54,stage=48,future=24,paired=144,
                                                     agreement=16,solver=48)
    for row in table["stage"]:
        assert sum(row[f"count{j}"] for j in range(5))==pytest.approx(1.)
        assert row["slack"]>=0 and 0<=row["nonzero"]<=1
    assert all(row["gain_pp"]==0 for row in table["solver"])
    assert all(row["disagreement"]==0 for row in table["agreement"])
    assert all(0<=row["disagreement"]<=1 for row in table["future"])
    key=dict(env="jets",scheme="fine",horizon=4)
    def find(k,**labels):
        return next(r for r in table[k] if all(r[z]==v for z,v in {**key,**labels}.items()))
    a,b=("contrast_continuation","contrast_full")
    assert find("paired",left=a,right=b)["gain_pp"]==pytest.approx(
        find("policy",arm=a)["gain"]-find("policy",arm=b)["gain"])


def test_incomplete_and_finite_alerts(data):
    from scripts import summarize_wave10_margin as metrics
    rows=s.audit(data[1],(2,4))["rows"]
    trial,zero=rows["contrast_full"],rows["zero"]
    trial["physical"]=[2,-1]
    trial["next_bad"]=[2,-1]
    two=metrics.outcome(trial,zero,2)
    assert two["metrics"]["gain"] is not None
    assert two["metrics"]["failure"]==.5
    assert metrics.future(two,trial,2)["missing"]==0
    four=metrics.outcome(trial,zero,4)
    assert metrics.future(four,trial,4)["missing"]==.5
    assert metrics.future(four,trial,4)["improvement"] is None
    assert four["metrics"]["invalid"]==0
    trial["numerical"]=[3,-1]
    trial["by_horizon"]["4"]["cost"]=[0,0]
    uncertain=metrics.outcome(trial,zero,4)
    assert uncertain["metrics"]["invalid"]==uncertain["metrics"]["adverse"]==.5
    assert uncertain["metrics"]["gain"] is uncertain["metrics"]["worst10"] is None
    zero["by_horizon"]["4"]["cost"][1]=0
    bad=metrics.outcome(trial,zero,4)
    assert bad["metrics"]["invalid"]==bad["metrics"]["adverse"]==1
    assert metrics.stage(bad,trial["by_horizon"]["4"],4)["reversal"]==0


def test_accounting_and_agreement():
    import numpy as np
    from scripts import summarize_wave10_margin as m
    zero=dict(physical=[-1]*3,numerical=[-1]*3,latent=[-1]*3,by_horizon={"2":{"cost":[10,4,8]}})
    d=dict(cost=[11,3,8],instant=[2,1,0],base=[1,1,0],slack=[1,0,0],fee=[.1,.1,0],
           count0=[0,1,2],count4=[2,1,0],count1=[0]*3,count2=[0]*3,count3=[0]*3,
           nonzero=[2,1,0],amplitude=[2,1,0])
    a=m.outcome(dict(zero,by_horizon={"2":d}),zero,2)
    assert a["metrics"]["gain"]==pytest.approx(5.)
    stage=m.stage(a,d,2)
    assert stage["continuation_pp"]==-10. and stage["strict_count"]==1
    assert stage["instant_pp"]==15.
    assert m.compare(dict.fromkeys(s.source.SCHEMES,a))["strict_count"]==1
    b=dict(a,reversal=np.array([False,False,False]))
    assert m.compare(dict(low=a,wide=a,fine=b))["strict_count"]==0
    with pytest.raises(ValueError):
        m.compare(dict(low=a,wide=a))


def test_synthetic_full_inventory(monkeypatch,tmp_path):
    """Exercise all groups without loading an experimental outcome."""
    import csv
    import json
    import numpy as np
    from scripts import summarize_wave10_margin as m,plot_wave10_margin as plot
    from scripts import summarize_wave10_windows as w, wave10_report_followups as report
    def sample(folder):
        for i,c in enumerate(jobs.tasks()):
            rows={}
            for j,k in enumerate(s.LABELS):
                ok=[-1]*16
                row=rows[k]=dict(numerical=ok,physical=ok,latent=ok,by_horizon={})
                for h in s.ENDS:
                    d=row["by_horizon"][str(h)]={"cost":[h*(1+(j-4)*(.01+.001*(i%5))*(j>0))]*16}
                    if j:
                        d.update(instant=[h*.04]*16,base=[h*.02]*16,slack=[h*(.04-.02*s.GAMMA[j-1])]*16,
                                 fee=[0.]*16,amplitude=[h]*16,nonzero=[h]*16,count4=[h]*16,
                                 **{f"count{t}":[0]*16 for t in range(4)})
                    if j-1 in s.FULL:
                        row["next_bad"]=ok
                        d.update(changed=[h-1]*16,regret=[.1]*16,improvement=[.2]*16)
            pulse={}
            for name in w.pulse.ARMS:
                pulse[name]={}
                for h in s.ENDS:
                    now=rows[name]["by_horizon"][str(h)]
                    data=pulse[name][str(h)]={k:[0]*16 for k in w.pulse.FIELDS}
                    data["two"]=now["instant"]
                    data["drop"]=[h-now["cost"][0]-now["instant"][0]]*16
            yield dict(configuration=c,windows=pulse,metrics=dict(rows=rows,periods=72000,solver_branches=487680),
                       earlier_attempts=[],verified=dict(commands=64000,fractions=320000,continuations=159680))
    out=tmp_path/"wave10_archive/margin"
    out.mkdir(parents=True)
    original=m.aggregate
    monkeypatch.setattr(m,"aggregate",lambda *args:original(*args,B=31))
    monkeypatch.setattr(m.export,"records",sample)
    m.summarize(out)
    receipt=json.loads((out/"validation.json").read_bytes())
    assert receipt["periods"]==13824000 and receipt["solver_advances"]==93634560
    assert receipt["verified"]==dict(commands=12288000,fractions=61440000,continuations=30658560)
    def read(f):
        with (out/(f+".csv")).open(encoding="utf8") as stream:
            return list(csv.DictReader(stream))
    assert len(read("paired_blocks"))==192*5*24
    assert all(float(r["mean"])==1. for r in read("future") if r["metric"]=="disagreement")
    assert report.margin(out.parent)==""
    monkeypatch.setattr(w,"aggregate",m.aggregate)
    w.summarize(out)
    assert "93,634,560" in report.margin(out.parent)
    values=plot.extract(out)
    assert values["turb","contrast_full","all","reversal"][0]==0.
    assert values["jets","oracle_full","all","reversal"][0]==1.
    assert np.isfinite(values["jets","oracle_half","fine","gain"]).all()
    plot.draw(tmp_path,tmp_path)
    assert (tmp_path/"margin.png").stat().st_size>10000


def test_study_identity_and_synthetic_index(tmp_path):
    import gzip
    import hashlib
    import json
    import shutil
    from scripts import index_wave10_release as index,replay_wave10_supplements as replay
    from scripts import export_wave10_margin as export
    from pde_wm.wave10.common import ident
    old=list(jobs.parent.tasks())
    child=dict(series="margin",device="cuda",jobs=list(jobs.tasks()))
    owner=dict(series="veto",device="cuda",jobs=old)
    assert export.VERSION==replay.MARGIN
    replay.validate_margin(child,owner)
    for name,value in (("ds",123),("parent",child["jobs"][1]["parent"]),("subset",list(range(16,32)))):
        altered=deepcopy(child)
        altered["jobs"][0][name]=value
        with pytest.raises(ValueError):
            replay.validate_margin(altered,owner)
    archive=tmp_path/"wave10_archive"
    for sub in ("veto","planning","margin"):
        (archive/sub).mkdir(parents=True)
    for path in (jobs.PIN,jobs.parent.PIN):
        shutil.copyfile(path,archive/"planning"/path.name)
    lock=export.read(jobs.PIN)
    banks,parents={},{}
    for p in old:
        group=f"{p['env']}_{p['ds']}"
        source=dict(path=group,state_id=ident(group))
        parents[p["experiment_id"]]=p,group,source
        banks[group]=dict(starts=list(range(64)),projected=list(range(64)),input_id=group,
                          sources=dict(contrast=source))
    proof=dict(banks=banks)
    tag=ident(proof)
    with gzip.open(archive/"veto/preflight.json.gz","wb") as stream:
        stream.write(index.canonical(dict(proof,sha256=tag)))
    (archive/"veto/manifest.json").write_text(json.dumps(dict(input_certificate=tag)))
    doc=dict(lock=lock,parent_certificate=tag,jobs=192,shards={})
    for group,configs in export.plan(lock).items():
        buf=[]
        for c in configs:
            p,g,source=parents[c["parent"]]
            r=dict.fromkeys(index.KEYS)
            r.update(device="cuda",experiment_id=c["experiment_id"],configuration=c,artifact_path=g,node="cpu",
                     status="complete",earlier_attempts=[],exit_code=0,git_commit=lock["git_commit"],
                     source_sha256=lock["source_sha256"],hypothesis=c["hypothesis"],checkpoint=g,runtime=100,
                     starts=c["subset"],projected=c["subset"],
                     metrics=dict(parent_id=g,input_id=ident([g,16]),sources=dict(contrast=source)))
            buf.append(index.canonical(r))
        data=b"".join(buf)
        with gzip.open(archive/"margin"/(group+".jsonl.gz"),"wb") as stream:
            stream.write(data)
        doc["shards"][group]=dict(jobs=len(configs),sha256=hashlib.sha256(data).hexdigest())
    (archive/"margin/manifest.json").write_text(json.dumps(doc))
    info=index.measured(tmp_path,set(),parents)
    assert info["jobs"]==192 and info["reused_starts"]==1024 and info["primary_fits"]==64
    with pytest.raises(ValueError):
        index.measured(tmp_path,{c["experiment_id"]},parents)
    for name,value in (("starts",list(range(16,32))),("projected",list(range(15))),("checkpoint","elsewhere")):
        with pytest.raises(ValueError):
            index.check_margin_parent(dict(r,**{name:value}),parents,proof)
    parents[c["parent"]]=p,g,dict(source,state_id="changed")
    with pytest.raises(ValueError):
        index.measured(tmp_path,set(),parents)


def test_saved_field_continuations_agree_at_next_period(data):
    from pde_wm import wave10_window as pulse
    trace=data[1]
    metrics=s.audit(trace,(2,4))
    win=pulse.derive(trace,metrics,(2,4))
    for key in pulse.ARMS:
        for h in ("2","4"):
            v=win[key][h]
            assert max(v["sum_abs"])<1.e-10
            assert max(map(abs,v["residual"]))<1.e-10
            assert v["worse_one"]==[0,0]
            if key.endswith("_continuation"):
                assert v["worse_two"]==[0,0]
