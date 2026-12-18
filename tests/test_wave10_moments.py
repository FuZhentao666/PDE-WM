"""Separating empirical calibration, phase labels, and action amplitudes."""
import torch
import pytest

from pde_wm import wave10_moments as m
from pde_wm.wave10_decoder import weights
from scripts import run_wave10_parity as runner


def toy():
    torch.manual_seed(7129)
    env="jets"
    meta=m.ph.metadata(env)
    p,ops,_=m.ph.operators(env,0)
    response=ops["arrays"][0]["response"].double()
    z,_=m.ph.harmonic_decoder(p,meta)
    y=torch.randn(31,18,len(z))
    a=.2*torch.randn(31,17,8)
    take=torch.ones(y.shape[:2],dtype=torch.bool)
    take[:,-1]=False
    y[-1,10:]=float("nan")
    take[-1,10:]=False
    return env,p,ops,response,z,y,a,take


def test_same_wiener_operator_without_exposure_to_labels():
    env,p,ops,r,z,y,a,take=toy()
    xx,n=m.covariance(y,a,take,r)
    assert n==30*11+4
    unchanged=y.clone()
    unchanged[-1,10:]=1.e8
    torch.testing.assert_close(m.covariance(unchanged,a,take,r)[0],xx,atol=0,rtol=0)
    w,S,info=m.nominal_filters(xx,z,ops["native"],.02)
    ref,_=weights(dict(clean=y,action=a,valid=take,work=torch.randn(31,18,8)),r,z,ops["native"].double(),.02)
    torch.testing.assert_close(w["nominal"].float(),ref["wiener6"],atol=0,rtol=0)
    assert torch.linalg.eigvalsh(S).min()>0
    assert info["correction"]>=0.
    with pytest.raises(ValueError):
        m.covariance(y,a,take[:,1:],r)


def test_equal_effort_twins_and_norm_controls():
    torch.manual_seed(4810)
    a,b=torch.randn(128,8).clamp(-1.2,1.2),torch.randn(128,8).clamp(-1.2,1.2)
    a[1]=0.
    b[2]=0.
    u,v=m.yoke(a,b)
    r=torch.minimum(a.norm(dim=1),b.norm(dim=1))
    for z,x in ((u,a),(v,b)):
        torch.testing.assert_close(z.norm(dim=1),r)
        assert z.abs().max()<=1.20001 and torch.all((z*x).sum(1)>=0)
    assert torch.equal(v[1],torch.zeros(8))
    assert torch.equal(u[2],torch.zeros(8))
    y=m.direction(a,b)
    assert y.abs().max()<=1.20001
    assert torch.all(y.norm(dim=1)<=b.norm(dim=1)+1.e-6)


def test_paired_simulation_and_causal_information():
    env,p,ops,r,z,y,a,take=toy()
    xx,_=m.covariance(y,a,take,r)
    w,_,_=m.nominal_filters(xx,z,ops["native"],.02)
    w.update(supervised=w["isotropic"],match_nominal=w["nominal"]*.8,
             match_supervised=w["isotropic"]*1.25,threehalf_supervised=w["isotropic"]*1.5)
    w={k:v.float() for k,v in w.items()}
    n,h=2,4
    fields=p.sample_initial_state(n,torch.device("cpu"))
    fp=torch.randn(n,h,3)
    noise=torch.randn(n,h+1,len(z))*.02
    def sim(seq):
        data,_,arms,proof=m.simulate(env,2,fields,seq,noise,w,full=False)
        assert len(arms)==11
        assert proof["pairs"]==n*h and proof["unevaluable"]==0
        assert proof["unevaluable_by_start"]==[0]*n
        assert len(proof["max_excess_by_start"])==n and max(proof["max_excess_by_start"])<=0
        return data["action"]
    changed=fp.clone()
    changed[:,2:]+=1.
    base=sim(fp)
    torch.testing.assert_close(base[:,:3],sim(changed)[:,:3],atol=0.,rtol=0.)
    assert not base[:,0].any()
    assert not base[:n].any()
    assert base[n:,1].abs().max()>0.
    assert len(list(runner.recipe("development","moments")))==4
