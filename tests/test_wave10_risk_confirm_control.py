import numpy as np
import pytest
from paper.wave10.review import risk_confirm_control as confirm
from paper.wave10.review import risk_inference as locked


def sample(gain):
    g=np.broadcast_to(np.asarray(gain,float),(5,len(gain))).copy()
    zero=np.full_like(g,100.)
    paid=zero-g
    v=np.isfinite(g)
    flag=np.zeros_like(g,bool)
    return dict(gain=g,valid=v,cost=paid,zero=zero,invalid_numerator=~v,invalid_reference=flag,
                effort=np.ones_like(g)*.001,nonzero=np.ones_like(g),negative=v&(g<0),adverse=(g<0)|~v,
                alarm=~v,latent_alarm=flag,physical_alarm=~v,reference_alarm=flag)


def test_common_draws():
    for j,e in enumerate(("turb","jets")):
        w=confirm.weights(e)
        np.testing.assert_array_equal(w,locked.sample_weights(seed=7401221+j))
        points=np.random.default_rng(78).normal(size=(32,3))
        x=confirm.pool([dict(a=a,b=b,c=c) for a,b,c in points],("a","b","c"),w)
        for name,vals in zip("abc",points.T):
            q=locked.interval(vals,w)
            np.testing.assert_allclose([q[z] for z in ("mean","lo","hi")],
                                        [x[name+s] for s in ("","_lo","_hi")],atol=1.e-12)


def test_tail_of_differences():
    a=sample([-1,10]+[1]*8)
    b=sample([10,-1]+[1]*8)
    z=confirm.paired(a,b,4)
    assert z["tail"]==0 and z["mean_individual_tail"]==-11
    assert z["absolute_wins"]==z["higher"]==z["lower"]==z["loss_to_gain"]==z["gain_to_loss"]==1
    assert z["tied"]==8 and z["invalid"]==0


def test_empty_numerator_keeps_reference():
    a=sample([1,np.nan]+[10]*10)
    b=sample([1,0]+[11]*10)
    u=confirm.paired(a,b,4)
    assert u["invalid"]==1 and u["lower"]==10 and u["tied"]==1 and np.isnan(u["gain"])
    z,_=confirm.take(a,{"n":12},None,10)
    assert np.isfinite(z["gain"]).all() and not z["alarm"].any()
    a["zero"][-1,3]=0.
    z,_=confirm.take(a,{"n":12},None,10)
    v=confirm.block(z,4)
    assert v["gain"] is None and v["invalid"]==v["invalid_zero"]==1 and v["invalid_num"]==0
    b["zero"][-1,3]=np.nan
    z,_=confirm.take(b,{"n":12},None,10)
    v=confirm.block(z,4)
    assert v["gain"] is None and v["invalid"]==v["invalid_zero"]==v["invalid_num"]==1


def test_assignments(monkeypatch):
    # Synthetic start rows, with different widths and with arms stored in reversed order.
    monkeypatch.setattr(confirm.blocks,"N",2)
    rows=[]
    plan=[]
    numerical={}
    arms={}
    for name,kind,arm,*_ in confirm.SPECS:
        if arm is not None:
            arms.setdefault(kind,[]).insert(0,arm)
    for e in ("turb","jets"):
        for j in (0,1):
            for kind,labels in arms.items():
                big=kind in ("raw","checked")
                for axis in (confirm.blocks.KNOWN+confirm.blocks.NOVEL if big else ("base",)):
                    n=256 if big else 64
                    c=dict(n=n,arms=labels)
                    a=[sample([j+q]*64+[.7]*(n-64)) for q in range(len(labels))]
                    x={k:np.stack([v[k] for v in a],axis=1) for k in a[0]}
                    if kind=="checked":
                        x=a[0]
                    z=np.zeros((len(labels),n))
                    for k in ("peak_action","cap_steps","residual_mean","gap_mean","gap_max"):
                        x[k]=z.copy()
                    x.update(choose_ms=np.zeros((len(labels),500)),observe_ms=np.zeros(500),advance_ms=np.zeros(500))
                    r=dict(env=e,block=j,kind=kind,condition=axis,job=str(len(rows)))
                    r["arms"]={}
                    for q,arm in enumerate(labels):
                        vals=confirm.block(a[q],0)
                        summary=dict(gain=vals["gain"],cost=vals["paid"],gap=vals["gap"],tail=vals["tail"])
                        r["arms"][arm]={str(h):summary for h in confirm.rt.ENDS}
                    rows.append(r)
                    plan.append(c)
                    numerical[r["job"]]=x
    monkeypatch.setattr(confirm.audit,"archive",lambda folder,r:numerical[r["job"]])
    monkeypatch.setattr(confirm,"weights",lambda e:np.array([[0.,1.],[1.,0.],[.5,.5]]))
    out=confirm.build(rows,plan,None)
    assert len(out["methods"])==290 and len(out["pairs"])==390
    raw=next(q for q in out["methods"] if q["method"]=="C")
    assert raw["gain"]==.5 and raw["n"]==128 and raw["gain_lo"]<raw["gain_hi"]
    assert len(out["costs"])==28
    assert not next(v for v in out["costs"] if v["method"]=="C_checked")["measured"]
    assert next(v for v in out["costs"] if v["method"]=="field_joint")["variables"]==32
