import numpy as np
from math import pi,sin
from paper.wave10.review import risk_last_law as h

S,Z=h.S,h.Z


def test_positive_integral():
    for a,b,p,m in [(2,5,1.,3.5),(1,-3,.25,.125),(0,0,0.,0.),(-1,-2,0.,0.),
                    (0,4,1.,2.),(5,5,1.,5.),(-2,2,.5,.5)]:
        i,j,k,l=h.positive(a,b,1)
        assert i/S<=p<=j/S and k/S<=m<=l/S


def example(x,y):
    p=[0]*len(h.z.LABELS)
    p[0],p[1]=x*Z,y*Z
    return dict(t=499,interval=h.z.bound(p,0),series=[dict(poly=p,error=0)],witness=[])


def test_analytic_renewal():
    values=h.condition(example(0,1),np.array([1.,0.,1.,0.]),12,n=32)
    assert values["denominator"]==3
    exact=1.05/1.31*sin(.4*pi)/(.4*pi)
    for key,target in (("renew_mean",-exact),("renew_positive",0.),("renew_negative",1.),
                       ("mix_mean",(2/1.31-exact)/3),("mix_positive",2/3),
                       ("mix_regret",exact/3),("mix_negative",1/3)):
        assert values[key+"_lo"]/S<=target<=values[key+"_hi"]/S
    assert values["mix_regret_lo"]>0


def test_atom_or_known_tie():
    for k in (-1,0,1):
        for age in (9,11,14):
            data=h.condition(example(k,0),np.array([.8,0.,.8,0.]),age,n=4)
            for key,outcome in (("mix_positive",k>0),("mix_negative",k<0),("mix_regret",0),
                                ("renew_mean",k)):
                assert data[key+"_lo"]==data[key+"_hi"]==S*outcome
