"""Terminal pulse cost tests. Includes direct RK4 replay of multiple nonidentical unknown periods."""
import numpy as np
import pytest
from paper.wave10.review import risk_tailbound as b


def wave(age=12, periods=5):
    spec = dict(grid=16, cutoff=4, reynolds=100., dt=.004, substeps=2)
    op = b.cert.rr.operator(spec)
    rng = np.random.default_rng(13)
    w = op.modes(rng.normal(size=(9,16,16))) * (op.multiplicity>0)
    u = np.linspace(-.2,.2,8)
    drive = np.array([1.,0.,0.,1.])
    path = b.constant(op,2,w[0],w[1:],u,drive,periods)
    return spec, op, u, path, b.envelope(spec,path,age)


def test_censored_and_terminal():
    assert b.options(1,8)==[8]
    assert b.options(3,8)==[7,8]
    assert b.options(9,8)==list(range(1,7))
    assert b.options(14,8)==[1]
    assert b.options(10,3)==[1,2,3]
    for k in range(1,15):
        assert b.options(k,1)==[1]
    for k,L in ((0,2),(15,2),(1,0),(13,9)):
        with pytest.raises(ValueError):
            b.options(k,L)
    for age,t in ((1,8),(13,1)):
        _,_,_,x,(bds,trace)=wave(age,t)
        assert len(trace)==1 and trace[0]["status"]==0
        assert bds[0]==bds[1]==x["cost"][-1]


def test_angular_quadratic_support():
    rng = np.random.default_rng(512)
    unit = np.array([1.,0.,0.,1.])
    phi = rng.uniform(.6*np.pi,1.4*np.pi,(2000,2))
    p = np.stack([np.cos(phi[:,0]),np.sin(phi[:,0]),-np.sin(phi[:,1]),np.cos(phi[:,1])],1)
    v = np.column_stack([np.ones(len(p)),p*rng.uniform(.8,1.3,(len(p),1))])
    for _ in range(50):
        m = rng.normal(size=(5,5))
        l,h = b.support(m,unit,.01,.002)
        y = ((v@m)*v).sum(1)+.01
        assert min(y)-.002>=l and max(y)+.002<=h
    assert b.extrema(1.,-2.,1.)[0]==0
    assert b.extrema(-1.,2.,-1.)[1]==0
    with pytest.raises(ValueError):
        b.support(m,np.zeros(4),0.,0.)


def test_true_unknown_cost_all_switch_dates():
    spec,op,u,path,(bds,trace) = wave()
    assert [r["r"] for r in trace]==[1,2,3]
    np.testing.assert_allclose(path["cost"],np.diff(path["energies"],axis=1).ravel().cumsum()+.01*np.mean(u**2))
    for row in trace:
        r = row["r"]
        assert row["status"]==1 and row["substeps"]==2*(5-r)
        for phase in (.6,.83,1.1,1.4):
            for amp in (.8,1.,1.3):
                v = amp*np.array([np.cos(phase*np.pi),np.sin(phase*np.pi),0.,-1.])
                state = path["states"][r-1].copy()
                y = path["cost"][r-1]
                for _ in range(5-r):
                    state = b.advance(op,state,b.cpu.forcing(v,op.n),spec["substeps"])
                    x0,x1 = .5*op.inner(state,state)
                    y += x1-x0
                assert bds[0]<=row["interval"][0]<=y<=row["interval"][1]<=bds[1]
                assert abs(b.evaluate(row,v)-y) <= row["residual"]+b.PAD


def test_invalid_radius(monkeypatch):
    def fail(*a):
        raise ValueError("Outside checked update range")
    monkeypatch.setattr(b.cert,"rk4",fail)
    _,_,_,_,(region,trace) = wave()
    assert all(q["status"]==3 for q in trace)
    assert np.isneginf(region[0]) and np.isposinf(region[1])
