import torch
from pde_wm import wave10_risk_modes as modes, wave10_risk_refit as refit
from pde_wm.wave10_veto import inputs


def test_frequency_and_price():
    b,_ = inputs("turb",99,102,2,4)
    coeff = b["jets"]
    a = torch.arange(64)
    r = torch.minimum(a,64-a)**2
    shell = r[:,None]+r[None,:33]
    x = torch.fft.irfft2(modes.s.embed(coeff,64),norm="forward").flatten(1)
    for kind in ("single","mixed"):
        f,p,g = modes.replacement(coeff,.1,kind)
        y = modes.s.embed(f,64)
        ok = (shell==5) | ((shell==65) & (kind=="mixed"))
        assert y[:,~ok].abs().max() < 1.e-12
        forces = torch.fft.irfft2(y,norm="forward").flatten(1)
        torch.testing.assert_close(g,x@x.T/4096)
        torch.testing.assert_close(forces@forces.T/4096,g)
        # Verify box-free static normal equations for a fresh field.
        u = torch.linspace(-.3,.3,8,dtype=torch.double)
        torch.testing.assert_close((u@x).square().mean(),(u@forces).square().mean())
        z = x[2]+forces[4]
        command = -(z@p.double())
        grad = ((z+.1*command@forces)@forces.T)*(.1/4096)+(.02/8)*command
        assert grad.abs().max() < 1.e-7


def test_pairs():
    jobs=modes.config("modes")
    assert len(jobs)==12
    for c,d in zip(jobs[::2],jobs[1::2]):
        assert dict(c,variant="mixed")==d
    fit = refit.config("fittrial")
    assert refit.config("preparetrial")==[dict(c,backend="cpu",phase="prepare") for c in fit]
