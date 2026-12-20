"""Change frequency support without changing the physical Gram matrix of inputs."""
from __future__ import annotations
import math
import torch
from pde_wm import wave10_galerkin as s


def modes(k):
    a = torch.arange(64,dtype=torch.float64)*(2*math.pi/64)
    y,x = torch.meshgrid(a,a,indexing="ij")
    fields = []
    for i,j in ((1,k),(-1,k),(k,1),(-k,1)):
        phase = i*y+j*x
        fields.extend([math.sqrt(2)*torch.sin(phase),math.sqrt(2)*torch.cos(phase)])
    return torch.stack(fields).flatten(1)


def replacement(original, period, variant):
    assert variant in ("single","mixed")
    matrix = torch.fft.irfft2(s.embed(original,64),norm="forward").flatten(1)
    assert matrix.shape==(8,4096)
    gram = matrix@matrix.T/4096
    eig,p = torch.linalg.eigh(gram)
    assert eig.min()>1.e-9
    root = (p*eig.sqrt())@p.T
    # Identical channel ordering and Gram root for the two interventions.
    space = modes(2) if variant=="single" else (modes(2)+modes(8))/math.sqrt(2)
    curls = root@space
    torch.testing.assert_close(curls@curls.T/4096,gram,rtol=1.e-12,atol=1.e-12)
    field = s.project(curls.view(8,64,64))
    direct = curls*period
    cost = .5/4096
    hess = cost*direct@direct.T+(.01/8)*torch.eye(8,dtype=torch.float64)
    readout = (cost*torch.linalg.solve(hess,direct)).T.float().contiguous()
    return field,readout,gram


def config(group):
    assert group in ("modepilot","modes","fieldmodes")
    from pde_wm.wave10_risk_panels import config as panels
    jobs=[]
    for c in panels("factors"):
        if c["variant"]!="base":
            continue
        if group=="modepilot" and c["fit"]:
            continue
        for variant in ("single","mixed"):
            new=dict(c,variant=variant)
            if group=="modepilot":
                new.update(horizon=50,n=16,periods=(1,20,50),initial=c["initial"]+101,noise=c["noise"]+101)
            if group=="fieldmodes":
                new.update(proposal="oracle")
            jobs.append(new)
    return jobs
