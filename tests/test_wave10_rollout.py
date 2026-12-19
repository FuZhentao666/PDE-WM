"""Compare pulse logic with direct costs, horizon conservation and charged field rollouts."""
from fractions import Fraction as F
import math
import numpy as np
import pytest

from paper.wave10.review import rollout as r
from scripts import check_wave10_rollout as demo


def free(state,N,c):
    n=N-2
    a,b=state
    return 1+(n*(a-1)-2*(b-c))/N,c+(2*n*(a-1)+n*(b-c))/N


def energy(state,N):
    return (state[0]**2+state[1]**2/(N-2))/18


@pytest.mark.parametrize(("N","H","c"),[(4,4,2),(9,15,-1),(33,20,7),(500,11,23)])
def test_direct_rational_actions(N,H,c):
    rows=list(r.path(N,H,c))
    tests=r.sign_table(N,H,c,rows)
    z=(F(1),F(c))
    base=energy(z,N)
    x=z
    actual=[]
    sums=[[] for _ in range(H)]
    single=[[] for _ in range(H)]
    for t,a,b,u,d,stage,total,ref in rows:
        y=free(x,N,c)
        act=-F(50,51)*y[0]
        x=(y[0]+act,y[1])
        now=energy(x,N)+act**2/900
        assert F(u,d)==act and x==(F(a,d),F(b,d))
        assert now==F(stage,18*(N-2)*d*d)
        actual.append(now)
        assert sum(actual)==F(total,18*(N-2)*d*d)
        empty,chosen=y,x
        delta=F(0)
        for j in range(H-t+1):
            gain=energy(empty,N)-energy(chosen,N)-(act**2/900 if j==0 else 0)
            single[j].append(gain)
            delta+=gain
            sums[j].append(delta)
            empty,chosen=free(empty,N,c),free(chosen,N,c)
    for j,row in enumerate(tests):
        for i,vector in ((2,single[j]),(4,sums[j])):
            assert sum(x>0 for x in vector)==row[i]
            assert next((t for t,x in enumerate(vector,1) if x<=0),None)==row[i+4]
        assert sum(single[k][j-k] for k in range(j+1))==base-actual[j]


@pytest.mark.parametrize("m,H",[(1,8),(5,70),(20,40),(32,257),(65,258)])
def test_individual_steps_in_the_constructed_family(m,H):
    N=max(4,H,2+4*m*m)
    for c in (math.ceil(math.sqrt(N-2)),math.floor(2*math.sqrt(N-2))):
        _,Y,U,_,_,D,L=demo.advance(N,H,c)
        assert np.all(abs(U)<=2/3)
        assert np.all(Y[:,0]>0)
        for j in range(m):
            assert D[:H-j,j].min()>0
            assert L[:H-j,j].min()>=0


def test_full_margin_equivalence():
    y=np.array([.1,-.3])
    for beta in (-.2,0.,.1,.5,.9,1.,1.5):
        u=-beta*y[0]
        x=y+np.array([u,0.])
        ok=demo.cost(y)-demo.cost(x)-.01*u*u>=.51*u*u
        assert ok==(0.<=beta<=50/51.)


def test_first_local_and_path_violations():
    q,rows,tests=r.verify()
    assert q["always_pointwise"]==18 and q["always_summed"]==28
    assert q["min_index"]==3 and q["first_prefix_loss"]==48
    assert tests[18][6]==3 and tests[28][8]==2
    assert 76.35<float(q["ratio"][0])<float(q["ratio"][1])+1.e-12<76.36
    earlier,second,_=r.verify(c=-1)
    assert [x[3] for x in rows]==[x[3] for x in second]
    assert earlier["always_pointwise"]==1 and earlier["always_summed"]==2
    assert float(earlier["ratio"][0])>180


@pytest.mark.parametrize("c",(-1,23))
def test_standalone_field_discretization(c):
    X,Y,U,paid,z,delta,slope=demo.advance(500,40,c)
    trace,benefit=demo.physical(500,40,c,16,8,follow=30)
    assert np.max(abs(trace[:,0]-U))<1.e-9
    assert np.max(abs(trace[:,2]-paid))<1.e-8
    assert np.max(abs(benefit-delta[:,:30]))<1.e-8
    assert np.array_equal(benefit>0,delta[:,:30]>0)
    assert np.allclose(slope[:,0],0.)
