"""Cache exogenous inputs and zero controls. Controllers never see future forcing."""
from __future__ import annotations

import math
import time

import torch

from scripts.run_wave9_long_closed_loop import _sample_forcing_and_noise
from .common import ROOT, atomic, dataset, environment, hashes, ident, load, tensor_id


def path_for(env, ds, schedule, cohort="dev", refine=1, intensity=1., **kw):
    return ROOT / "banks" / f"{env}_{ds}_{schedule}_{cohort}_r{refine}_x{float(intensity):g}.pt"


def finite(x):
    return torch.isfinite(x.reshape(len(x), -1)).all(-1)


def energy(x):
    return x.square().flatten(1).mean(-1) * (1. if x.ndim == 3 else .5)


def effort(action):
    return .01 * action.square().mean(-1)


def f_at(fp, k):
    return fp[:, k] if fp is not None and fp.ndim == 3 else fp


def step(pde, u, a, fp, param=None):
    return pde.step(u, a, param_override=param, forcing_params=fp)


def forcing_id(bank):
    return ident(hashes({k: bank[k] for k in ("initial", "forcing", "noise", "mask")}))


def materialize(env, ds, schedule, cohort="dev", refine=1, intensity=1.):
    data = load(dataset(env, ds))
    meta = data["meta"]
    pde = environment(meta, refine)
    param = None
    if cohort == "short":
        split = data["test_" + schedule]
        init = split["u"][:, 0].clone()
        fp = split.get("forcing_params")
        noise = split["eval_noise"]
        if schedule == "ood":
            param = float(meta["ood_param"])
        n, horizon, eval_seed = len(init), meta["horizon"], ds
    else:
        if cohort not in ("e4", "dev", "confirm", "val"):
            raise ValueError(cohort)
        split = data["val_id" if cohort == "val" else "test_id"]
        n = {"e4": 32, "dev": 64, "confirm": 256, "val": 32}[cohort]
        if len(split["u"]) < n:
            raise ValueError(f"{cohort} needs {n} samples")
        init = split["u"][:n, 0].clone()
        horizon = 500
        eval_seed = 9600 if cohort == "e4" else (530000 if cohort == "val" else 740000) + ds
        fp, noise = _sample_forcing_and_noise(pde, meta["env"], n, horizon, meta["noise_std"],
                                              meta["num_sensors"], schedule, torch.device("cpu"), eval_seed)
        if fp is None and split.get("forcing_params") is not None:
            fp = split["forcing_params"][:n].clone()
        if intensity != 1.:
            if schedule != "drift":
                raise ValueError("Intensity scales drift velocity only")
            grid = torch.arange(horizon, dtype=fp.dtype)
            fp[:, :, 0] = (fp[:, :1, 0].clone() + .25 * intensity * grid) % (2 * math.pi)
            fp[:, :, 1] = (fp[:, :1, 1].clone() - .20 * intensity * grid) % (2 * math.pi)
    assert noise.shape[1] >= horizon
    if fp is not None and fp.ndim == 3:
        assert fp.shape[1] >= horizon
    result = dict(env=env, ds=ds, schedule=schedule, cohort=cohort, refine=refine, intensity=float(intensity),
                  eval_seed=eval_seed, n=n, horizon=horizon, meta=meta, period=pde.dt * pde.substeps,
                  dt=pde.dt, substeps=pde.substeps, initial=init, noise=noise, mask=torch.ones_like(noise),
                  forcing=fp, param=param)
    result["input_id"] = forcing_id(result)
    return result


@torch.no_grad()
def generate(**cfg):
    out = path_for(**cfg)
    bank = materialize(**cfg)
    if out.exists():
        old = load(out)
        if old["input_id"] != bank["input_id"] or old["dt"] != bank["dt"]:
            raise ValueError("Inconsistent exogenous cache. Keep previous files isolated.")
        return old["summary"]
    pde = environment(bank["meta"], bank["refine"])
    u0 = bank["initial"]
    start = time.monotonic()
    # Small chunks keep long turbulent rollouts within the processor cache.
    bsize = 32 if bank["cohort"] == "e4" else min(32, len(u0))
    all_values = []
    for lo in range(0, len(u0), bsize):
        u = u0[lo:lo+bsize]
        fp = None if bank["forcing"] is None else bank["forcing"][lo:lo+bsize]
        act = u.new_zeros((len(u), pde.action_dim))
        values = []
        for k in range(bank["horizon"]):
            u = step(pde, u, act, f_at(fp, k), bank["param"])
            values.append(energy(u))
            if (k + 1) % 100 == 0:
                print("zero", lo, k+1, round(time.monotonic()-start, 2), flush=True)
        all_values.append(torch.stack(values, 1))
    cost = torch.cat(all_values)
    bank["zero"] = cost
    bank["zero_id"] = tensor_id(cost)
    bad = (~torch.isfinite(cost)).any(1)
    crossed = (cost > 100 * energy(u0).clamp(min=1.)[:, None]).any(1)
    summary = {k: bank[k] for k in ("input_id", "zero_id", "eval_seed", "n", "period", "dt", "substeps", "horizon")}
    summary.update(hashes=hashes({k: bank[k] for k in ("initial", "forcing", "noise", "mask")}),
                   zero_nonfinite=int(bad.sum()), zero_physical=int((bad | crossed).sum()),
                   mean_cost=None if bad.any() else float(cost.sum(1).mean()), path=str(out))
    bank["summary"] = summary
    atomic(out, bank)
    return summary


def case(env, ds, schedule, cohort="dev", refine=1, intensity=1., n=None, horizon=None,
         mask="all", noise_std=None, offset=0):
    bank = load(path_for(env, ds, schedule, cohort, refine, intensity))
    if forcing_id(bank) != bank["input_id"] or tensor_id(bank["zero"]) != bank["zero_id"]:
        raise ValueError("Invalid scenario cache hash")
    n = bank["n"] if n is None else n
    horizon = bank["horizon"] if horizon is None else horizon
    if not 0 < n <= bank["n"] - offset or not 0 < horizon <= bank["horizon"] or offset < 0:
        raise ValueError("Requested sample outside precomputed bank")
    for key in ("initial", "noise", "forcing", "mask", "zero"):
        if bank[key] is not None:
            bank[key] = bank[key][offset:offset+n]
    if noise_std is not None:
        bank["noise"] = bank["noise"] * (float(noise_std) / bank["meta"]["noise_std"])
    if mask == "blackout":
        # Same mask timing across all models and diagnostic oracles.
        bank["mask"] = bank["mask"].clone()
        lo, hi = (40, 50) if horizon >= 50 else (horizon // 4, 3 * horizon // 4)
        bank["mask"][:, lo:hi] = 0.
    elif mask == "drop50":
        rng = torch.Generator().manual_seed(1000000 + bank["eval_seed"])
        m = torch.rand((bank["n"], *bank["mask"].shape[1:]), generator=rng)
        bank["mask"] = (m[offset:offset+n] > .5).float()
    elif mask != "all":
        raise ValueError(mask)
    bank.update(n=n, offset=offset, horizon=horizon, sensor_mask=mask)
    bank["pair_id"] = ident(dict(inputs=forcing_id(bank), zero=tensor_id(bank["zero"]), dt=bank["dt"],
                                  param=bank["param"], idx=[offset, offset+n], H=horizon))
    return bank
