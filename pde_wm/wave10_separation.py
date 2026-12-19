"""Distance between the paired free advances on recorded margin histories."""
from __future__ import annotations

import time
import torch

from pde_wm import wave10_galerkin as spectral, wave10_margin as parent
from pde_wm.wave10_galerkin import require
from pde_wm.wave10_veto import inner

ARMS = parent.ARMS
FIELDS = ("zero", "free", "paid_field", "pulse", "before", "after", "alignment",
          "transport", "viscous", "effort")


class ReplayMismatch(ValueError):
    """The attempted batch shape did not match recorded fields."""


def identical(x, y, label):
    if x.dtype != y.dtype or x.shape != y.shape:
        raise ValueError("Different array format for "+label)
    same = (x == y) | (x.isnan() & y.isnan())
    if not same.all():
        first = tuple(int(i) for i in (~same).nonzero()[0])
        raise ReplayMismatch(f"{label}: {int((~same).sum())} mismatches, first index {first}")


def free_pair(w, n, expanded):
    """Subtract the untreated branch from the first candidate of each arm."""
    k = len(ARMS)
    if expanded:
        free = w[n:].reshape(k, len(parent.SCALES), n, *w.shape[1:])[:, 0]
    else:
        free = w[n:(1+k)*n].view(k, n, *w.shape[1:])
    return free-w[:n]


def terms(op, w, adv, n, expanded):
    """The same external drive cancels from both free branches."""
    delta = free_pair(w, n, expanded)
    transfer = inner(op, delta, free_pair(adv, n, expanded))
    viscosity = inner(op, delta, delta * op.visc)
    return transfer, viscosity


def integrate(op, state, force, steps, n, expanded=False):
    """RK4 with work quadrature observed at the very same internal stages."""
    def evaluate(w):
        adv = op.nonlinear(w)
        t, v = terms(op, w, adv, n, expanded)
        return adv + w*op.visc + force, t, v

    h = op.dt
    t = state.real.new_zeros((len(ARMS),n))
    v = torch.zeros_like(t)
    for _ in range(steps):
        a, t1, v1 = evaluate(state)
        b, t2, v2 = evaluate(state+(h/2)*a)
        c, t3, v3 = evaluate(state+(h/2)*b)
        d, t4, v4 = evaluate(state+h*c)
        t.add_(t1+t4+2*(t2+t3))
        v.add_(v1+v4+2*(v2+v3))
        state = state+(h/6)*(a+d+2*(b+c))
    return state, t*(h/6), v*(h/6)


def verify(trace, rows):
    """All 25 (1+8*3) scalar energies must match at every start and time."""
    i = trace["choice"]
    require(set(rows)==set(FIELDS), "Missing distance measurement")
    identical(rows["zero"],trace["zero"],"zero")
    identical(rows["free"],trace["energy"][...,0],"free")
    identical(rows["paid_field"],parent.chosen(trace["energy"],i),"selected")
    identical(rows["pulse"],parent.chosen(trace["distance"],i),"displacement")
    require(rows["before"].shape == rows["after"].shape == rows["effort"].shape == i.shape,
            "Wrong separation coverage")


@torch.no_grad()
def replay(bank, trace, env, scheme, device="cuda", expanded=False, verbose=True):
    """Replay the logged actions. Expanded mode retains every original trial in the FFT."""
    spec=parent.source.settings(env,scheme)
    g, steps = spec["grid"], spec["substeps"]
    op=spectral.FourierFlow(g,spec["cutoff"],spec["reynolds"],spec["dt"],device)
    k, n, l=len(ARMS), len(bank["initial"]), len(parent.SCALES)
    zero=spectral.embed(bank["initial"],g).to(device)
    identical(op.energy(zero)[0].cpu(),trace["initial"],"initial")
    active=zero.expand(k,-1,-1,-1).contiguous()
    antennas=spectral.spatial_map(bank["jets"],g,device)
    basis=spectral.spatial_map(spectral.forcing_basis(),g,device)
    drive=bank["drive"].transpose(0,1).contiguous().to(device)
    horizon=len(drive)
    require((k,n,horizon)==trace["choice"].shape and trace["executed"].shape==(k,n,horizon,8),
            "Input or action coverage changed")
    choice=trace["choice"].to(device)
    require(trace["executed"].dtype==torch.float64, "Expected double commands")
    trials=trace["trial"].to(device)
    invalid=trace["invalid"].to(device)
    scales=torch.tensor(parent.SCALES,dtype=torch.float64,device=device)
    cols={key:[] for key in FIELDS}
    begin=time.monotonic()
    for j in range(horizon):
        f=spectral.linear_combination(drive[j],basis,g)
        idx=choice[...,j]
        safe=torch.where(invalid[:,:,j,None],0.,trials[:,:,j])
        u=(safe[:,None].double()*scales[None,:,None,None]).reshape(k*l*n,8)
        # Keep the GEMM shape even when integrating only two of the five candidates.
        control=spectral.linear_combination(u,antennas,g)
        index=idx[:,None,:,None,None].expand(-1,1,-1,g,g//2+1)
        if expanded:
            rhs=f.repeat(1+k*l,1,1)
            rhs[n:]+=control
            first=active[:,None].expand(k,l,n,g,g//2+1).reshape(k*l*n,g,g//2+1)
            batch=torch.cat([zero,first])
        else:
            rhs=f.repeat(1+2*k,1,1)
            cmds=control.reshape(k,l,n,g,-1)
            rhs[n:(k+1)*n]+=cmds[:,0].flatten(0,1)
            rhs[(k+1)*n:]+=cmds.gather(1,index).reshape(k*n,g,-1)
            batch=torch.cat([zero,active.flatten(0,1),active.flatten(0,1)])
        final,t,v=integrate(op,batch,rhs,steps,n,expanded)
        zero=final[:n]
        if expanded:
            branches=final[n:].reshape(k,l,n,g,-1)
            free=branches[:,0]
            active=branches.gather(1,index).squeeze(1)
            # Repeat the reductions on the original contiguous batch too.
            energies=op.energy(branches)[0]
            distance=op.energy(branches-branches[:,:1])[0]
            selected=energies.gather(1,idx[:,None]).squeeze(1)
            pulse=distance.gather(1,idx[:,None]).squeeze(1)
            free_energy=energies[:,0]
        else:
            free,active=final[n:].reshape(2,k,n,g,-1).unbind(0)
            selected=op.energy(active)[0]
            free_energy=op.energy(free)[0]
            pulse=op.energy(active-free)[0]
        diff=free-zero
        row=(op.energy(zero)[0],free_energy,selected,pulse,op.energy(diff)[0],
             op.energy(active-zero)[0],inner(op,zero,diff),t,v,
             (.01*safe.double().square().mean(-1))*scales[idx].square())
        for key,value in zip(FIELDS,row,strict=True):
            cols[key].append(value)
        if verbose and (j+1)%25==0:
            if device=="cuda":
                torch.cuda.synchronize()
            print("Decisions",j+1,"seconds",round(time.monotonic()-begin,2),flush=True)
    data={name:torch.stack(seq,-1).cpu() for name,seq in cols.items()}
    verify(trace,data)
    return data
