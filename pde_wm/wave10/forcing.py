"""Control-space geometry for phase-forced Navier–Stokes diagnostics.

Only the simulator teacher and the explicitly privileged reference have
access to forcing parameters. Ordinary deployment uses fixed matrices.
"""
from __future__ import annotations

import torch

from .physical import maps

NULLS = ("random_span", "random2", "random3", "random4", "random5")
PROJECTIONS = ("forcing_span", "orthogonal", "matched_norm", *NULLS)


def coefficients(fp):
    y,x,a = fp.unbind(-1)
    return torch.stack((y.cos(), y.sin(), x.cos(), x.sin()), dim=-1)*a[...,None]


def load_map(pde):
    """Map phase coefficients to the actuator readout of one period of nominal forcing."""
    k = float(pde.kf)
    y, x = torch.broadcast_tensors(pde.y_grid, pde.x_grid)
    modes = k*torch.stack((-(k*y).cos(),(k*y).sin(),-.5*(k*x).cos(),.5*(k*x).sin()))
    return pde.dt*pde.substeps*modes.reshape(4,-1) @ maps(pde)[0]


def geometry(pde,device):
    response = load_map(pde)
    _, sing, q = torch.linalg.svd(response.double(),full_matrices=False)
    rank = int((sing>sing.max()*1.e-5).sum())
    if rank < 1 or rank>=q.shape[1]:
        raise ValueError("Degenerate input geometry")
    proj = q[:rank].T @ q[:rank]
    g = torch.Generator().manual_seed(960010)
    nulls = {}
    for key in NULLS:
        u = torch.randn(q.shape[1],rank,generator=g,dtype=torch.double)
        rnd = torch.linalg.qr(u,mode="reduced").Q
        nulls[key] = (rnd @ rnd.T).float().to(device)
    info = dict(singular=sing.tolist(),rank=rank,random_seed=960010,relative_cutoff=1.e-5,
                projection=proj.tolist(),nulls=list(NULLS))
    return {"forcing_span":proj.float().to(device),
            "orthogonal":(torch.eye(len(proj))-proj).float().to(device),
            **nulls,
            "map":response.to(device)}, info


def feedback(readout, mode, operators):
    """Project a clipped proposal and preserve its subspace by a radial box constraint."""
    z = readout.clamp(-1.2,1.2)
    if mode not in PROJECTIONS:
        raise ValueError(mode)
    basis = "forcing_span" if mode == "matched_norm" else mode
    v = z @ operators[basis]
    v = v / (v.abs().amax(-1,keepdim=True)/1.2).clamp_min(1.)
    if mode=="matched_norm":
        return z * (v.norm(dim=-1,keepdim=True)/z.norm(dim=-1,keepdim=True).clamp_min(1.e-10))
    return v


def targets(env, ds, streams, data):
    """Rebuild the training-only forcing and verify the complete stream inputs."""
    from .common import base,dataset,environment,hashes,ident,load
    from .teaching import _streams, file_for
    if env not in ("jets","turb"):
        raise ValueError("Training labels require a phase-forced system")
    cache = load(base(env,ds)/"anchor.pt")
    tr = load(dataset(env,ds))["train_100"]
    if hashes(tr) != cache["info"]["train"]:
        raise ValueError("Training split mismatch")
    pde = environment(cache["info"]["meta"])
    mapping = load_map(pde)
    records = []
    for shard,stream in enumerate(streams):
        info = load(file_for(env,ds,shard))["meta"]
        idx, _, fp, _, gain, action = _streams(env,ds,tr,pde,info["training_seed"],info["n"],info["horizon"])
        signature = ident(hashes(dict(indices=idx,forcing=fp,feedback=gain,exploration=action)))
        if stream != info["stream_id"] or signature != info["input_id"]:
            raise ValueError("Training forcing unavailable for these trajectories")
        records.append(coefficients(fp) @ mapping)
    force = torch.cat(records)
    # No next exogenous input is defined on the terminal frame.
    data["work"] = torch.cat((force,torch.zeros_like(force[:,:1])),dim=1)
    data["valid"][:, -1] = False
