"""Synthetic per-start energy and intervention tables. Does not read any held-out record."""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import pytest

from paper.wave10.review import interventions as rd
from scripts import build_wave10_intervention_packet as build
from scripts import summarize_wave10_windows as sw
from scripts import summarize_wave10_veto as sv, summarize_wave10_margin as sm


def ledger(s):
    n=rd.N[s]
    def v(x): return [x]*n
    m={"rows":{},"initial":v(1.),"sources":{"contrast":"same"},"input_id":"all","parent_id":"all"}
    checks={}
    windows={}
    fee=.0001
    for k in rd.ARMS[s]:
        a=m["rows"][k]=dict(physical=v(-1),numerical=v(-1),latent=v(-1),by_horizon={})
        active=k!="zero"
        cut=next((b for b in (50,250) if k.endswith("_"+str(b))),500)
        if s=="veto":
            if k in ("zero",*rd.VETO[:4]):
                a["work"]={q:v(99.7 if q=="external" and active else 0.) for q in rd.WORK}
            if k in rd.VETO:
                a.update(first_worse=v(-1),first_trial_invalid=v(-1),command="1"*64,proposal="1"*64)
                w=dict(valid=v(True),first=v(2),crossings=v(1),incoming=v(.1),untreated=v(1.),
                       free=v(1.25),paid=v(1.2+fee),positive=v(0.),new=v(-.25),inherited=v(-.25*498))
                if k in rd.VETO[:4]:
                    w.update(external=v(-.35),viscous=v(0.),defect=v(0.))
                checks[k]=dict(order=w,accepted=v(500),violations=v(0),invalid=v(0),minimum=v(.05-fee),
                               total=v(.1+.05*499-500*fee))
        for h in rd.HORIZONS[s]:
            fee_sum=fee*min(h,cut) if active else 0.
            d=a["by_horizon"][str(h)]=dict(cost=v(.9+1.2*(h-1)+fee_sum if active else float(h)))
            if s=="veto" or active:
                d["fee"]=v(fee_sum)
            if k in rd.VETO:
                d.update(immediate=v(.1+.05*(h-1)-fee_sum),accepted=v(h))
            if k in rd.GRID:
                gamma=rd.MARGINS[k.split("_")[-1]]
                d.update(instant=v(.04*h),base=v(.01*h),slack=v((.04-.01*gamma)*h),
                    amplitude=v(h),nonzero=v(h),count4=v(h),**{f"count{j}":v(0) for j in range(4)})
                if gamma==1.:
                    a["next_bad"]=v(-1)
                    d.update(changed=v(h-1),regret=v(.2),improvement=v(.3))
                    out=windows.setdefault(k,{})[str(h)]={f:v(0.) for f in rd.WINDOW}
                    q=.04*h+.03*(h-1)
                    out.update(next=v(.03*(h-1)),two=v(q),drop=v(h-d["cost"][0]-q),min_one=v(.04),
                               min_two=v(.04),min_next=v(.03),worse_one=v(0),worse_two=v(0),worse_next=v(0))
    return dict(metrics=m,checks=checks,windows=windows)


def sample(s):
    r=ledger(s)
    for task in rd.TASKS:
        for solver in rd.SOLVERS:
            for d,t,a,b in build.ASSIGNMENTS:
                c=dict(env=task,scheme=solver,ds=a,evaluation=b,train_ds=d,seed=t,subset=list(range(16)))
                yield dict(**r,configuration=c)


@pytest.fixture(scope="module")
def bank():
    with pytest.MonkeyPatch.context() as patch:
        for s,source in build.EXPORT.items():
            patch.setattr(source,"records",lambda _,s=s: sample(s))
        return build.collect(Path("unused"))


def test_packet_matches_both_independent_block_programs(bank):
    blocks=rd.results(bank)
    means=rd.estimates(blocks)
    for s in rd.STUDIES:
        products=defaultdict(list)
        cross={}
        windows={}
        for solver in rd.SOLVERS:
            r=ledger(s)
            r.update(configuration=dict(env="jets",ds=1,scheme=solver))
            if s=="veto":
                sv.process(r,products,Counter(),cross)
            else:
                sm.process(r,products,cross)
                sw.process(r,products,windows)
        if s=="veto":
            for (env,_,h,k),pieces in cross.items():
                products["agreement"].append(dict(env=env,horizon=h,arm=k,**sv.agreement(pieces)))
        else:
            sm.across(cross,products)
            for (env,_,h,k),parts in windows.items():
                products["window_joint"].append(dict(env=env,horizon=h,arm=k,**sw.compare(parts)))
        observed=set()
        for tag,records in products.items():
            for row in records:
                label=(s,tag,row["env"],row.get("scheme",""),str(row.get("horizon",500)),
                       row.get("arm",row.get("left","")),row.get("right",""))
                for metric,value in row.items():
                    key=(*label,metric)
                    if key in means:
                        observed.add(key)
                        assert means[key]==pytest.approx((value,value,value),abs=1.e-10)
        assert observed=={k for k in means if k[0]==s and k[2]=="jets"}


def test_interval_and_incomplete_block():
    b=np.random.default_rng(42).normal(size=32)
    actual=rd.estimates({"a":b,"b":np.where(b>b.mean(),np.nan,b)})
    idx=np.random.default_rng(20261217).integers(32,size=(20000,32))
    assert actual["a"]==pytest.approx((b.mean(),*np.quantile(b[idx].mean(1),[.025,.975])))
    assert actual["b"]==(None,)*3


@pytest.mark.parametrize(("key","pos","new"),[
    ("veto_jets_contrast_veto_order",(0,0,0,1),1),
    ("veto_jets_contrast_veto_order",(0,0,0,3),-.01),
    ("veto_jets_contrast_veto_order",(0,0,0,10),-.1),
    ("veto_jets_contrast_veto_50_path",(1,0,0,0,0),20.),
    ("veto_jets_contrast_veto_work",(1,0,0,1),.5),
    ("veto_jets_contrast_veto_time",(1,0,0,3),25),
    ("margin_jets_zero_time",(0,0,0,3),.1),
    ("margin_jets_oracle_full_path",(2,0,0,1,4),0.),
    ("margin_jets_oracle_local_path",(0,0,0,0,7),1.),
    ("margin_jets_contrast_continuation_path",(0,0,0,0,-1),-1.),
    ("margin_jets_contrast_continuation_window",(0,0,0,0,1),.21),
    ("margin_jets_contrast_continuation_window",(0,0,0,1,5),-.01),
    ("margin_jets_oracle_full_window",(0,1,1,0,6),1),
    ("margin_jets_oracle_full_window",(0,1,1,0,13),.1),
])
def test_illegal_change(bank,key,pos,new):
    trial={**bank,key:bank[key].copy()}
    trial[key][pos]=new
    with pytest.raises(ValueError):
        rd.results(trial)


def test_failure_and_solver_intersection(bank):
    key="margin_jets_contrast_full_time"
    trial={**bank,key:bank[key].copy()}
    trial[key][0,0,0,0]=21
    trial[key][0,1,1,0]=30
    w="margin_jets_contrast_full_window"
    trial[w]=bank[w].copy()
    trial[w][0,0,1:,0,:]=np.nan
    trial[w][0,1,1:,1,:]=np.nan
    table=rd.results(trial)
    def first(h,m):
        return table["margin","agreement","jets","",str(h),"contrast_full","",m][0]
    assert first(20,"strict_count")==16 and first(50,"strict_count")==14
    assert first(500,"missing")==2 and first(500,"majority")==0
    assert table["margin","window_joint","jets","","500","contrast_full","","joint_count"][0]==14
    assert table["margin","window_joint","jets","","500","contrast_full","","joint_majority"][0]==0
    k=("margin","policy","jets","wide","500","contrast_full","")
    assert np.isnan(table[*k,"gain"][0]) and table[*k,"failure"][0]==1./16


def test_duplicate_source(monkeypatch,tmp_path):
    r=next(sample("veto"))
    monkeypatch.setattr(build.veto,"records",lambda _:[r,r])
    with pytest.raises(ValueError,match="twice"):
        build.collect(tmp_path)


def test_reject_wrong_reference(tmp_path):
    path=tmp_path/"ref.csv"
    key=("veto","policy","jets","fine","20","contrast","","gain")
    ref={key:(1.,.5,1.5)}
    rd.dump(path,ref)
    rd.check(path,ref)
    with pytest.raises(ValueError,match="Check"):
        rd.check(path,{key:(1.,.5,2.)})


def test_archive_recomputes_without_repo_or_torch(tmp_path,bank):
    import subprocess,sys
    estimates=rd.estimates(rd.results(bank))
    build.prepare(tmp_path,bank,estimates)
    result=subprocess.run([sys.executable,"-I","interventions.py","--out","check"],
                          cwd=tmp_path,capture_output=True,text=True,check=True)
    assert "4096" not in result.stdout.split("strict reversals across all solvers")[-1]
    assert "2048 / 2048" in result.stdout and "512 / 512" in result.stdout
    rd.check(tmp_path/"check/recomputed.csv",estimates)
    with (tmp_path/"starts.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError,match="Changed"):
        rd.main(tmp_path,None)


def test_full_window_products_on_artificial_ledger(tmp_path,monkeypatch,bank):
    import json
    monkeypatch.setattr(sw.export,"records",lambda folder:sample("margin"))
    dest=tmp_path/"margin"
    dest.mkdir()
    sw.summarize(dest)
    note=json.loads((dest/"window_validation.json").read_bytes())
    assert note["missing_prefixes"]==note["largest_sum_abs"]==0
    assert note["jobs"]==192 and note["new_tests"]==0
    table={k:v for k,v in rd.results(bank).items() if k[1] in sw.GROUPS}
    expected=build.reference(tmp_path,table.keys())
    estimates=rd.estimates(table)
    assert len(table)>5000
    for k,row in expected.items():
        assert estimates[k]==pytest.approx(tuple(map(float,row)),abs=1.e-10)
