import numpy as np
import pytest
from paper.wave10.review import risk_future_flux as fx


def shear():
    z=np.zeros((1,43,22),complex)
    w=np.zeros((8,43,22),complex)
    z[0,[1,-1],0]=1.
    w[0,[1,-1],0]=1.
    ctl=np.zeros((49,8))
    ctl[0,0]=.2
    action=np.zeros(8)
    action[0]=-.12
    return dict(control=ctl,action=action,initial=z,jets=w,
                before=np.zeros((50,3),np.float32),after=np.zeros((5,50,3),np.float32))


def test_flux_shear(monkeypatch):
    # A single mode with no advection. Compare against exact diffusion with two forced periods.
    monkeypatch.setitem(fx.SPECS,"low",(16,5,1))
    monkeypatch.setitem(fx.ENV,"jets",(100.,.05,1))
    data=shear()
    data["initial"]=fx.flow.unpack(data["initial"],64,21)
    data["initial"]=np.concatenate([data["initial"][:,:6,:6],data["initial"][:,-5:,:6]],axis=1)
    data["jets"]=np.concatenate([data["jets"][:,:6,:6],data["jets"][:,-5:,:6]],axis=1)
    monkeypatch.setattr(fx,"input_checks",lambda a:None)
    result=fx.trial(data,"jets","low")
    d,ok=fx.audit(result)
    assert ok.all()
    r=np.exp(-.05/100.)
    a=r**50+.2*100*(1-r)*r**49
    b=a-.12*100*(1-r)
    ref=(b*b-a*a)*np.cumsum(r**(2*np.arange(51)))+.01*.12**2/8
    np.testing.assert_allclose(d,np.tile(ref[:,None],(1,5)),atol=1.e-10,rtol=1.e-10)
    assert result["steps"]==551
    result["trace"][10,1,3]+=.001
    with pytest.raises(AssertionError):
        fx.audit(result)


def test_shifted_input():
    x=shear()
    fx.input_checks(x)
    for k in ("control","before","after","initial","jets"):
        with pytest.raises(ValueError):
            fx.input_checks(dict(x,**{k:x[k][1:]}))
    x["action"][0]=.4
    with pytest.raises(ValueError):
        fx.input_checks(x)


def test_zero_history_embedding():
    x=shear()
    low,_=fx.reached(x,"jets","low")
    fine,_=fx.reached(x,"jets","fine")
    assert fine.shape==(1,128,65)
    np.testing.assert_allclose(low[0,[1,-1],0],fine[0,[1,-1],0],atol=1.e-14)
    assert abs(fine[0,1,0]-1.)>.01
