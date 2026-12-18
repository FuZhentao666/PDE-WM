"""Sensor-side recalibration. Dynamics, prior, decoder and process model stay frozen."""
from __future__ import annotations

import torch

from .common import base, dataset, environment, hashes, ident, load, tensor_id
from .design import positions


@torch.no_grad()
def sensor_moments(states, basis, coords, pde, noise_std):
    if noise_std < 0 or not len(coords):
        raise ValueError("Invalid sensor model")
    def observe(x):
        return pde.observe_sparse(x, len(coords), noise_std=0., sensor_coords=coords)[0].double()
    c = observe(basis.T.float().reshape(basis.shape[1], *states.shape[2:])).T.contiguous()
    # Use the same projection as deployment (with double-precision accumulation).
    flat = states.flatten(0, 1)
    v = basis.double()/len(basis)
    residuals = []
    for chunk in flat.split(256):
        z = chunk.flatten(1).double() @ v
        residuals.append(observe(chunk) - z @ c.T)
    eps = torch.cat(residuals)
    R = torch.cov(eps.T) + (noise_std**2+1e-5)*torch.eye(len(coords), dtype=c.dtype)
    return c, .5*(R + R.T), eps.square().mean(0)+noise_std**2


@torch.no_grad()
def configure(bank, fit_ds, model, dmdc, sensors, noise_std):
    env, meta = bank["env"], bank["meta"]
    loc = positions(meta, sensors, env, fit_ds)
    if sensors != "default":
        bank["sensor_coords"] = loc
        bank["pair_id"] = ident(dict(parent=bank["pair_id"], coordinates=tensor_id(loc)))
    noise = float(meta["noise_std"] if noise_std is None else noise_std)
    prev = float(meta["noise_std"])
    info = dict(sensors=sensors, coordinates=tensor_id(loc), measurement_std=noise,
                training_ds=fit_ds, noise_id=tensor_id(bank["noise"]), mask_id=tensor_id(bank["mask"]))
    if sensors != "default":
        data = load(dataset(env, fit_ds))
        if hashes(data["train_100"]) != load(base(env, fit_ds)/"anchor.pt")["info"]["train"]:
            raise ValueError("Bad sensor calibration split")
        train = data["train_100"]["u"]
        pde = environment(meta)
    if model is not None:
        f = model.belief_filter
        if sensors == "default":
            c = f.c_site.clone()
            r = f.r_obs_cov + (noise**2-prev**2)*torch.eye(len(loc))
        else:
            c, r, _ = sensor_moments(train, model.pod_basis, loc, pde, noise)
        f.set_linear_anchor(dict(c_site=c.float(), r_obs_cov=r.float(), r_obs_var=r.diag().float()))
        info.update(hashes(dict(C=f.c_site, R=f.r_obs_cov, K=f.k_fixed)))
    if dmdc is not None:
        if sensors == "default":
            dmdc["var"] = dmdc["var"] + (noise**2-prev**2)
        else:
            c, _, var = sensor_moments(train, dmdc["D_pod"], loc, pde, noise)
            dmdc["C"] = torch.cat((c, torch.zeros_like(dmdc["C"][:, c.shape[1]:])), dim=1)
            dmdc["var"] = var
        info.update(hashes(dict(classical_C=dmdc["C"], classical_R=dmdc["var"])))
    return info
