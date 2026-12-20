"""Intervene separately on the phase and amplitude of external forcing."""
import torch

INTERVENTIONS = ("phase_hold","amp_hold")
VALID = (*INTERVENTIONS,"phase_slow","mix_shift","mix_hidden","threequarter")


def drive_transfer(source, variant):
    """Keep both channel pairs, with the original common magnitude at each time unless specified."""
    assert source.dtype==torch.float64 and source.ndim==3 and source.shape[-1]==4
    if variant=="hold":
        return source[:1].expand_as(source)
    if variant=="weaker":
        return source*.5
    if variant not in VALID:
        return source
    if variant in ("mix_shift","threequarter"):
        return source*.75
    magnitude=source[...,:2].norm(dim=-1,keepdim=True)
    assert (magnitude>0).all()
    torch.testing.assert_close(magnitude,source[...,2:].norm(dim=-1,keepdim=True),
                               rtol=1.e-12,atol=1.e-12)
    direction=source/magnitude
    if variant=="phase_hold":
        drive=magnitude*direction[:1]
    elif variant=="amp_hold":
        drive=magnitude[:1]*direction
    else:
        drive=magnitude*direction[torch.arange(len(source))//3]
        if variant=="mix_hidden":
            drive=drive*.75
    target=magnitude if variant!="amp_hold" else magnitude[:1].expand_as(magnitude)
    scale=.75 if variant=="mix_hidden" else 1.
    torch.testing.assert_close(drive.norm(dim=-1,keepdim=True),target*(2.**.5)*scale,rtol=2.e-12,atol=1.e-12)
    return drive


def config(group):
    from pde_wm.wave10_risk_panels import config as panels
    assert group in ("phasetrial","phase","phasefine","transportfit")
    jobs=[]
    for c in panels("factors"):
        if c["variant"]!="base":
            continue
        if group=="phasetrial" and c["fit"]>0:
            continue
        env=c["env"]
        if group=="phasefine":
            # Matched refinement subset. Reuse the pre-existing base jobs on their original inputs.
            if c["fit"]!=0:
                continue
            for b in panels("refine"):
                if b["env"]==env:
                    for var in ("phase_hold","hold","weaker"):
                        jobs.append(dict(b,variant=var))
        elif group=="transportfit":
            # A new, separate development panel to assess transfer across refitted policies.
            if c["fit"]!=0:
                continue
            j=int(env=="jets")
            for var in ("base","phase_hold","weaker","layout","phase_slow"):
                jobs.append(dict(c,training="outputs/wave10_risk/data128",refit=[61117201+100019*j,271123+17*j],
                    initial=446290813+1000003*j,noise=466291601+1000003*j,variant=var))
        else:
            for var in INTERVENTIONS:
                entry=dict(c,variant=var)
                if group=="phasetrial":
                    entry.update(horizon=50,n=16,periods=(1,20,50),initial=c["initial"]+109,noise=c["noise"]+109)
                jobs.append(entry)
    return jobs
