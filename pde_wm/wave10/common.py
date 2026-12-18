"""Wave-10 shared paths, serialization and content-addressed protocol checks."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import torch

from pde_wm.envs.spectral_control_envs import build_env
from scripts.run_experiment import build_method

ROOT = Path(os.getenv("WAVE10_OUTPUT", "outputs/wave10"))
DATA = Path(os.getenv("WAVE10_DATA", "data/wave10"))
METHODS = {"ph": "res_ph_cayley", "linear": "res_linear_exact",
           "free": "res_free_exp_sat", "gru": "res_gru_rssm",
           "lowrank": "res_free_lowrank", "zero_res": "res_zero_exp_sat"}
ENVS = {"ks": "ks1d_burnin", "jets": "ns2d_jets_switch",
        "turb": "ns2d_turb_switch", "legacy": "ns2d_jets",
        "cg_burgers": "controlgym_burgers", "cg_ac": "controlgym_allen_cahn",
        "cg_ks": "controlgym_kuramoto_sivashinsky"}
SPECS = {"ks": (400, 20, 8, .02, 32), "jets": (256, 16, 36, .02, 32),
         "turb": (400, 16, 16, .03, 64), "legacy": (1000, 16, 36, .02, 32)}
FIXED = {"linear", "zero_res", "zero", "dmdc", "oracle"}


def ident(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_id(x):
    if x is None:
        return None
    a = x.detach().contiguous().cpu().numpy()
    h = hashlib.sha256(str((a.dtype, a.shape)).encode())
    h.update(a.tobytes() if a.ndim == 0 else memoryview(a).cast("B"))
    return h.hexdigest()


def hashes(d):
    return {k: tensor_id(v) for k, v in sorted(d.items()) if v is None or torch.is_tensor(v)}


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".part.{os.getpid()}.{time.time_ns()}")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def dataset(env, ds):
    return DATA / f"d{ds}" / f"{ENVS[env]}_dataset.pt"


def base(env, ds):
    return ROOT / "matched" / f"{env}_d{ds}"


def checkpath(env, ds, method, seed, legacy=False):
    seed = 42 if method in FIXED else seed
    d = ROOT / "legacy" if legacy else base(env, ds)
    return d / f"{ENVS[env]}__{METHODS[method]}__seed{seed}" / "checkpoint.pt"


def environment(meta, refine=1):
    if refine not in (1, 2, 4):
        raise ValueError("Unregistered integrator refinement")
    kw = {"resolution": meta["spatial_shape"][0]} if meta["spatial_dim"] == 2 else {}
    env = build_env(meta["env"], **kw)
    period = env.dt * env.substeps
    env.dt /= refine
    env.substeps *= refine
    assert abs(env.dt * env.substeps - period) < 1e-12
    return env


@torch.no_grad()
def attach(net, anc):
    net.pod_basis.copy_(anc["pod_basis"])
    net.dynamics.set_linear_anchor(anc)
    net.belief_filter.set_linear_anchor(anc)


def verify_anchor(net, anc):
    for key, value in anc.items():
        if key == "dist_basis":
            continue  # no disturbance port in these tests
        found = [mod for mod in (net, net.dynamics, net.belief_filter) if hasattr(mod, key)]
        if not found or not all(torch.equal(getattr(mod, key).cpu(), value) for mod in found):
            raise ValueError(f"Protocol mismatch in {key}")


def restore(env, ds, method, seed, legacy=False):
    path = checkpath(env, ds, method, seed, legacy)
    ckpt = load(path)
    meta = ckpt["meta"]
    assert meta["env"] == ENVS[env] and ckpt["summary"]["method"] == METHODS[method]
    net = build_method(METHODS[method], meta, torch.device("cpu"))
    net.load_state_dict(ckpt["model"], strict=True)
    net.eval().requires_grad_(False)
    if not legacy:
        pack = load(base(env, ds) / "anchor.pt")
        if ckpt["summary"]["anchor_id"] != pack["id"] or ident(hashes(pack["anchor"])) != pack["id"]:
            raise ValueError("Wrong anchor or damaged cache")
        verify_anchor(net, pack["anchor"])
    return net, ckpt["summary"], path
