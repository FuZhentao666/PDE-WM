"""Independent full-matrix and Fourier checks of the sharp worst-case bound."""
from decimal import Decimal,localcontext
from fractions import Fraction as F

import numpy as np
import pytest

from paper.wave10.review import ratio
from scripts.check_wave10_ratio import spatial,plant


def test_taylor_enclosures_and_critical_root():
    lo,hi=ratio.bracket()
    with localcontext() as ctx:
        ctx.prec=80
        f=lambda x:Decimal(x.numerator)/Decimal(x.denominator)
        for z in [lo,hi,F(1,20),F(3,8)]:
            a,b=map(f,ratio.exp_pos(z,29))
            assert a<f(z).exp()<b
            if z<1:
                a,b=map(f,ratio.exp_minus(z))
                assert a<(-f(z)).exp()<b
        assert f(lo).exp()<1+f(lo)+f(lo)**2
        assert f(hi).exp()>1+f(hi)+f(hi)**2


@pytest.mark.parametrize("h",[1,2,3,7,20,50,100,500])
def test_multiple_actuators_symmetric_indefinite(h):
    rng=np.random.default_rng(703+h)
    orth,_=np.linalg.qr(rng.normal(size=(8,8)))
    a=(orth*np.array([-1.,-.99,-.7,-.2,.2,.7,.92,1.]))@orth.T
    b=rng.normal(size=(8,3))
    r=np.diag([.005,.5,2.])
    k=np.linalg.solve(b.T@b+2*r,b.T@a)
    f=a-b@k
    stage=f.T@f+2*k.T@r@k
    beta=1-1/h
    m,n=np.zeros((8,8)),np.zeros((8,8))
    for _ in range(h):
        m=a.T@(np.eye(8)+m)@a
        n=stage+f.T@n@f
    bound=1+float(ratio.excess()[1])
    assert np.linalg.eigvalsh(bound*m-n).min()>-1.e-11
    table=np.linspace(0,1,2001)
    weights=np.polynomial.polynomial.polyval(table,np.ones(h))
    z=(1-beta*table)*weights
    assert z.min()>=1-1.e-12 and z.max()<=bound


def test_ratio_reached_analytically_and_physical_solution():
    certificate=ratio.verify()
    assert certificate["supremum_excess_pct"][0]=="29.84256075256391"
    assert float(certificate["heat"][-1]["excess_pct_above"])>29.84256075
    assert certificate["certified_horizons"]==[1,2000]
    assert certificate["excess_interval"]==[208,1202] and certificate["all_strict_local"]
    grid=spatial(256,2000)
    assert np.all(grid[:,3]!=0)
    assert np.array_equal(np.flatnonzero(grid[:,-1]>0)+1,np.arange(208,1203))
    _,nu,b,x=plant()
    rates=np.exp(-nu*np.array([1,106**2]))
    z=x.copy()
    j0=j=0.
    for i in range(500):
        z=rates*z
        v=rates*x
        u=-b@v/1.02
        x=v+b*u
        j0+=z@z/2
        j+=x@x/2+.01*u*u
        assert max(abs(grid[i,1]-j0),abs(grid[i,2]-j),abs(grid[i,3]-u))<1.e-10
    assert 100*(j/j0-1)==pytest.approx(float(certificate["h500_excess_pct"][1]),abs=2.e-10)
    with pytest.raises(ValueError):
        spatial(212)
