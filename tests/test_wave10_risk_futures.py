import math
import pytest
import torch
from pde_wm import wave10_risk_futures as f
from pde_wm.wave10 import observer


def sample(*jumps):
    history=torch.ones(f.CUT,3)
    for j in jumps:
        history[j:,:2]=torch.remainder(history[j:,:2]+torch.tensor([2.8,-3.]),2.*math.pi)
    return history


def test_old_roster():
    rows=f.roster("suffix")
    pilots=f.roster("probe")
    assert len(rows)==2*3*32 and len(pilots)==2
    assert len({r["future_seed"] for r in rows+pilots})==len(rows+pilots)
    for c in rows:
        assert c["horizon"]==500 and c["n"]==64 and c["origin"]<32
        assert any(all(c[k]==p[k] for k in ("env","fit","initial","noise","policy","variant"))
                   for p in f.panel.config("factors"))
    with pytest.raises(AssertionError):
        f.roster("examine")


@pytest.mark.parametrize("last,low",[(36,14),(39,11),(42,9)])
def test_residual_life(last,low):
    a=sample(10,23,last) if last<=37 else sample(9,19,29,last)
    before=torch.random.get_rng_state()
    b=f.renew(a,5000,71,73)
    assert torch.equal(before,torch.random.get_rng_state())
    assert torch.equal(b,f.renew(a,5000,71,73))
    changed=(b[...,0]!=a[-1,0])
    assert changed.any(1).all()
    i=changed.int().argmax(1)
    dates=i+f.CUT-last
    assert set(dates.tolist())==set(range(low,15))
    for cat in range(low,15):
        assert abs(float((dates==cat).float().mean())-1./(15-low))<.03
    draw=b[torch.arange(len(b)),i]
    d=torch.remainder(draw[:,:2]-a[-1,:2],2*math.pi)/math.pi
    assert d.min()>.6-1.e-5 and d.max()<1.4+1.e-5
    assert (d.mean(0)-1.).abs().max()<.018
    assert draw[:,2].min()>=.8 and draw[:,2].max()<1.30001


def test_consistency():
    with pytest.raises(AssertionError):
        f.cuts(sample(8,20,35))
    with pytest.raises(AssertionError):
        f.cuts(sample(7,21,35))
    a=sample(8,21,35,48)
    a[3,0]=0
    with pytest.raises(AssertionError):
        f.cuts(a)


def test_existing_panel_agreement(monkeypatch):
    def controllers(*args):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            net=observer.Observer(36,4,8,hidden=16)
            net.direction.copy_(.3*torch.randn(4,8))
        return {"contrast":observer.Causal(net)},{"contrast":{"state_id":"mock"}}
    monkeypatch.setattr(f.V,"controllers",controllers)
    monkeypatch.setattr(f.panel,"load",lambda _:{"anchor":{"pod_basis":torch.ones(4096,4)}})
    c=dict(f.roster("probe")[1],origin=0,stop=53,draws=2)
    # Keep the original draw dimensions when emulating the historical labels.
    x,r=f.execute(c,None)
    assert r["period_steps"]==150+3*3*5 and not r["pulse_invalid"]
    trial=dict(c,n=1,bank_n=64,horizon=53,bank_horizon=500)
    y,_=f.panel.execute(trial,"cpu")
    for key in ("y","cost","zero","initial_free","proposed","accepted","action","executed"):
        torch.testing.assert_close(x[key][:,0],y[key][:len(x[key]),0],atol=1.e-6,rtol=1.e-6)
    torch.testing.assert_close(x["candidate"][:,0],y["branch"][0,49:,-1,0,-1],atol=1.e-9,rtol=1.e-8)
    torch.testing.assert_close(x["baseline"][:,0],y["branch"][0,49:,0,0,-1],atol=1.e-9,rtol=1.e-8)
    saved=x["square"].clone()
    x["square"][1,1]+=1.
    with pytest.raises(AssertionError):
        f.audit(c,x)
    x["square"]=saved
    x["cost"][20,1]+=1.
    with pytest.raises(AssertionError):
        f.audit(c,x)
