"""An equal-budget sensor intervention for the periodic switched-flow tasks.

Under the translation (16,-16) each actuator maps to actuator j+2 and the
four load harmonics are unchanged. Translating both coordinates by four
preserves sensor spacings but swaps the directly measured quadratures.
"""
from __future__ import annotations

import torch

from .common import base, hashes, ident, load, tensor_id

NAMES = ("cosine_grid", "sine_grid", "sufficient_grid")


def coordinates(meta, name):
    if meta["spatial_dim"]!=2 or tuple(meta["spatial_shape"])!=(64,64) or name not in NAMES:
        raise ValueError("Phase layouts require a registered 64 by 64 periodic flow")
    count = meta["num_sensors"]
    if count not in (16,36):
        raise ValueError("Unregistered measurement count")
    # Each consecutive four orbits give the same number of each sign pair.
    # For 36 sensors add a distinct (+,+) orbit, identical in both designs.
    starts = [(0,0),(0,8),(8,32),(8,24), (0,16),(0,56),(8,16),(8,40),(0,48)]
    if name=="sufficient_grid":
        # Preserve cos(y), sin(y) and cos(x). On the ideal symmetric lattice
        # the discarded sin(x) is orthogonal to every one-period jet shape.
        starts = [(4 if y else 0,x) for y,x in starts]
    p = torch.tensor(starts[:count//4],dtype=torch.long)
    shift = torch.arange(4)[:,None]*torch.tensor([16,-16])[None,:]
    points = (p[:,None]+shift[None,:,:]).view(-1,2)
    points = (points+(4 if name=="sine_grid" else 0)) % 64
    if len(points.unique(dim=0))!=count:
        raise ValueError("Phase orbits overlap")
    return points


def sidecar(env,ds,shard):
    return base(env,ds)/"harmonic_v1"/f"measurements_{shard:03d}.pt"


def signature(meta):
    return ident(hashes({j:coordinates(meta,j) for j in NAMES}))


def attached(env,ds,shard,name,stream):
    ext=load(sidecar(env,ds,shard))
    meta=load(base(env,ds)/"anchor.pt")["info"]["meta"]
    info=ext["meta"]
    table=ext["clean"]
    if info["stream"]!=stream or info["coord_id"]!=signature(meta) or tensor_id(table[name])!=info["hashes"][name]:
        raise ValueError("Harmonic measurements are not aligned to the teacher")
    return table[name]
