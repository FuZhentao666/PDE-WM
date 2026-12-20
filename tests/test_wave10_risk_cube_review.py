from fractions import Fraction as F
import numpy as np

from paper.wave10.review import risk_cube_review as t, risk_cube_grid as g


def test_directional_display():
    for j in range(-20,20):
        a=F(j,13)
        assert F(t.fmt(a*t.Z))<=a<=F(t.fmt(a*t.Z,True))
    assert t.fmt(None) is None


def test_restricted_game_and_monotonicity():
    values=[[1,3],[-50,51],[70,-70],[801,1299]]
    intervals=[(-1,2) if y else ((-10,-7) if u else (3,5)) for u,y,x,z in t.c.BITS]
    d=dict(values=values,labels=list(range(16)))
    result=t.process({},d,intervals)
    assert result[()]["mix_lo"]==F(21,10)
    assert result[0,1,2,3]["mix_hi"]==0
    assert result[0,1,2]["mix_hi"]>0
    for m in t.SUBSETS:
        assert result[m]["conflict"]>0 if 0 not in m else result[m]["conflict"]==0


def test_grid_scalar_values(monkeypatch):
    keys=dict(fit=0,start=0,t=498)
    values=[[1,3],[-50,51],[70,-70],[801,1299]]
    probes=[dict(trial=[a,b,d],r=1) for a in values[1] for b in values[2] for d in values[3]]
    data=dict(values=values,labels=list(range(8))+[8]*8,menu=probes+[dict(trial=[],r=3)])
    row=np.array([-.25,.25]*4+[0.])
    monkeypatch.setattr(g.grid,"simulate",lambda *args:row.copy())
    price=[(int(v*t.Z),int(v*t.Z)) for v in row]
    cases,cost,_=g.replay((keys,{},data,price,None,None,None,np.array([1.,0.,0.,1.]),None))
    assert all(not q["nominal_miss"] and not q["flip_full"] for q in cases)
    assert cost[0]["full"]==.125 and cost[-1]["time"]==0.
