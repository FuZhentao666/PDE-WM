"""Independent forced tests, including separate violations of each condition."""
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from pde_wm import wave10_forced as m


def test_orbit_and_repeated_prefix():
    rpt=m.orbit()
    assert -20.51<rpt["gain_limit"]<-20.49
    x=m.run("greedy",100)
    assert [s["period"] for s in x if s["sign"]<0]==[69,72,73,*range(75,101)]
    assert all(s["saturated"] and s["local"]>0 for s in x)
    assert x[19]["gain"]==pytest.approx(29.489,abs=.001)
    for name in ("guard","unbounded"):
        assert all(y["sign"]>0 for y in m.run(name,40))


@pytest.mark.parametrize("q,h,ok",[(F(1,2),70,True),(F(5001,10000),25,False),
                                   (F(9,10),2,True),(F(-9,10),3,False),(F(1),2,True)])
def test_geometric_radius(q,h,ok):
    r=m.box_radius(q,h)
    assert r==sum(abs(q)**j for j in range(1,h))
    assert (r<=1)==ok
    data=m.box_diagnostics([[q]],[[1]],[[0]],[1],h)
    assert data["box_margin"][0]==pytest.approx(float(1-r))


def test_support_function_not_power_of_absolute_values():
    A=np.array([[.46,.29],[-.29,.46]])
    limits=np.array([.4,.2])
    d=m.box_diagnostics(A,np.eye(2),.1*np.eye(2),limits,5)
    corners=np.array(list(product([-1.,1.],repeat=8))).reshape(-1,4,2)*limits
    v=sum(corners[:,j-1]@np.linalg.matrix_power(A,j).T for j in range(1,5))
    assert d["box_margin"]==pytest.approx(limits-np.max(abs(v),axis=0))
    assert d["quadratic_margin"]>0 and d["residual"]<1.e-12


def test_without_invariant_image():
    # b=e1, A moves that input partly into e2. The second greedy
    # state can have a large second component at no optimality cost.
    A=np.array([[.4,0],[.2,.3]])
    B=np.array([[1.],[0.]])
    d=m.box_diagnostics(A,B,[[.01]],[1],2)
    assert d["residual"]>.19 and d["box_margin"][0]>0 and d["quadratic_margin"]>0
    x=np.zeros(2)
    z=x.copy()
    diff=0.
    for f in (np.array([1.02,0]),np.array([-.008,-10.004])):
        y=A@x+f
        u=-y[0]/1.02
        assert abs(u)<=1.
        x=y+B[:,0]*u
        z=A@z+f
        diff+=.5*(z@z-x@x)-.01*u*u
    assert diff<0


def test_quadratic_margin_cannot_be_omitted():
    # Stable, invariant, and the H2 lift maps the box into itself.
    # An anisotropic fee makes the transfer of the state gap expensive.
    A=np.array([[0.,0.],[.5,0.]])
    R=np.diag([.01,4.])
    d=m.box_diagnostics(A,np.eye(2),R,[1,1],2)
    assert d["residual"]<1.e-12 and np.min(d["box_margin"])>0 and d["quadratic_margin"]<0
    x=np.zeros(2)
    z=x.copy()
    gains=[]
    for f in (np.array([1.02,0.]),np.array([0.,-4.51])):
        y=A@x+f
        u=-np.linalg.solve(np.eye(2)+2*R,y)
        x=y+u
        z=A@z+f
        gains.append(.5*(z@z-x@x)-u@R@u)
    assert np.allclose(z,x) and sum(gains)==pytest.approx(-.49)


def test_quadratic_certificate_via_full_response_matrix():
    # Independent calculation by impulse responses of the unrestricted plant.
    for A in (np.array([[.4,0.],[0.,.3]]),np.array([[.4,.1],[0.,.3]])):
        B=np.array([[0.],[1.]])
        T=5
        H=np.eye(2)+B@B.T/.2
        P=np.linalg.inv(H)
        S=np.eye(T,k=-1)
        inv0=np.eye(2*T)-np.kron(S,A)
        invg=np.kron(np.eye(T),H)-np.kron(S,A)
        h0=np.linalg.inv(inv0)
        hg=np.linalg.inv(invg)
        cost0=h0.T@h0
        costg=hg.T@np.kron(np.eye(T),H)@hg
        val=np.linalg.eigvalsh(cost0-costg)[0]
        test=H-np.eye(2)-A@(np.eye(2)-P)@A.T
        assert (val< -1.e-8)==(np.linalg.eigvalsh(test)[0]<-1.e-8)
        assert np.allclose(np.linalg.inv(costg)-np.linalg.inv(cost0),
                           np.kron(np.eye(T),H-np.eye(2))-np.kron(S@S.T,A@(np.eye(2)-P)@A.T))


@pytest.mark.parametrize("q",[F(0),F(1,2),F(-9,10),F(99,100)])
def test_estimate_bound_every_prefix(q):
    rng=np.random.default_rng(39)
    x=z=d=delta=budget=F(0)
    r=F(1,20)
    lam=F(1,2)+r*(1-q*q)
    for f,eps in rng.integers(-100,101,size=(80,2)):
        f,eps=F(int(f),5),F(int(eps),40)
        y=q*x+f
        v=q*d
        u=m.decision(y+eps,v,q,r,F(1),True)
        z=q*z+f
        x=y+u
        d=v-u
        delta+=(z*z-x*x)/2-r*u*u
        budget+=eps*eps/(4*lam)
        assert abs(q*d)<=1 and d==z-x and delta>=-budget


def test_invalid_conditions():
    with pytest.raises(ValueError):
        m.box_diagnostics([[1]],[[1,1]],np.eye(2),[1,1],2)
    with pytest.raises(ValueError):
        m.decision(1,2,.9,.01,1,True)
    with pytest.raises(ValueError):
        m.box_radius(F(1,2),0)


@pytest.mark.parametrize("p",m.LAGGED)
def test_causal_history_and_outer_bounds(p):
    q=m.Q
    limits=m.enclose(p,horizon=56)
    rng=np.random.default_rng(70)
    for noise in [np.zeros(57,dtype=int),rng.choice([-1,1],57),np.ones(57,dtype=int)]:
        z=x=cost=F(0)
        obs=[x+int(noise[0])*m.NOISE]
        acts=[]
        for t in range(56):
            u=m.lag_action(p,obs,acts)
            y=q*x+m.LOAD[t%3]
            if t<3:
                assert u==0
            else:
                est=q*obs[t]+obs[t-2]-q*obs[t-3]-acts[t-3]
                assert abs(est-y)<=(1+2*q)*m.NOISE
                if p=="clip":
                    assert u==min(m.BOX,max(-m.BOX,-est/(1+2*m.R)))
            x=y+u
            z=q*z+m.LOAD[t%3]
            cost+=x*x/2+m.R*u*u
            obs.append(x+int(noise[t+1])*m.NOISE)
            acts.append(u)
            w=limits[t]
            gain=100*(w["zero"]-cost)/w["zero"]
            assert w["gap_low"]<=z-x<=w["gap_high"]
            assert w["gain_low"]<=gain<=w["gain_high"]


def test_all_noises_same_guard():
    v=m.enclose("robust",horizon=70)
    assert all(r["gap_low"]==r["gap_high"] for r in v)
    assert all(r["gain_low"]==r["gain_high"]>0 for r in v[3:])
    assert all(r["gain_low"]==s["gain_low"] for r,s in zip(v,m.enclose("reset",horizon=70)))


def test_unclipped_minimum_moves_toward_feasible_reset():
    # A noise radius penalizes distance to the action cancelling
    # accumulated displacement, not the norm of the action itself.
    assert m.soft(F(3,100),F(1,20))==0
    assert m.soft(F(-27,100),F(1,20))==F(-22,100)
    assert m.soft(F(9,10),F(1,20))==F(17,20)


@pytest.mark.parametrize("warmup",[0,3])
def test_directed_box_extremes(warmup):
    # Direct fractions include every corner, boundary and center.
    ref=m.free_intervals(25)
    for cell in (*m.split((0,1,0,1,1)),(30,31,246,247,256),(64,65,506,507,512)):
        a,b,c,d,n=cell
        upper,base=m.clipped_upper(ref,cell,warmup)
        for k,h in product([F(a,n),F(b,n),F(a+b,2*n)],[F(c,10*n),F(d,10*n),F(c+d,20*n)]):
            x=z=cost=zero=F(0)
            for i,(lo,hi) in enumerate(ref):
                z=m.Q*z+m.LOAD[i%3]
                assert lo<=z*m.SCALE<=hi
                y=m.Q*x+m.LOAD[i%3]
                u=F(0) if i<warmup else max(-h,min(h,-k*y))
                x=y+u
                cost+=x*x
                zero+=z*z
            assert base<=zero*m.SCALE**2
            assert (zero-cost)*m.SCALE**2<=upper


def test_all_caps_and_gains():
    proof=m.certify_caps()
    assert proof["area"]=="1" and proof["boxes"]==1333
    assert F(proof["upper_percent"])<15


def test_box_fail_closed():
    with pytest.raises(ValueError):
        m.clipped_upper(m.free_intervals(10),(0,2,0,1,1))
    with pytest.raises(ValueError):
        m.certify_caps(14)
    with pytest.raises(ValueError):
        m.lag_action("robust",[F(0)],[],F(-1,10))
