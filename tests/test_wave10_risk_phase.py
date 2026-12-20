import torch
from pde_wm.wave10_risk_phase import config,drive_transfer
from pde_wm.wave10_veto import inputs


def test_energy_matched_history():
    b,_=inputs("jets",9375,17835,4,50)
    original=b["drive"].transpose(0,1)
    amplitude=original[...,:2].norm(dim=-1)
    assert (amplitude[-1]!=amplitude[0]).any()
    for v in ("phase_hold","amp_hold","phase_slow","mix_hidden"):
        altered=drive_transfer(original,v)
        actual=altered[...,:2].norm(dim=-1)
        target=amplitude[0].expand_as(amplitude) if v=="amp_hold" else amplitude
        torch.testing.assert_close(actual,target*(.75 if v=="mix_hidden" else 1.))
        unit=altered/actual[...,None]
        theta=original/amplitude[...,None]
        if v=="phase_hold":
            torch.testing.assert_close(unit,theta[:1].expand_as(theta))
        elif v=="amp_hold":
            torch.testing.assert_close(unit,theta)
        else:
            torch.testing.assert_close(unit,theta[torch.arange(50)//3])
        diff=original.clone()
        diff[15:]*=.7
        torch.testing.assert_close(drive_transfer(diff,v)[:15],altered[:15])
    assert torch.equal(drive_transfer(original,"base"),original)


def test_design():
    assert [len(config(k)) for k in ("phasetrial","phase","phasefine","transportfit")]==[4,12,18,10]
    assert len({c["initial"] for c in config("phase")})==6
