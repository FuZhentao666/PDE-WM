"""Development control for ill-conditioned identification in KS.

The planner-only branch leaves both the prior mean and covariance on the
original model. Only the trajectory supplied to the optimizer is swapped.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from pde_wm.models.route_b_ph_wm import fit_pod_dmdc_anchor
from .wave10.bank import case
from .wave10.common import (ROOT, atomic, attach, base, dataset, environment, hashes, ident, load,
                            restore, tensor_id, verify_anchor)
from .wave10.experiment import simulate
from .wave10.filters import projections
from .wave10.observer import Causal, restore_observer
from .wave10.physical import maps
from .wave10.telemetry import summarize

STUDY = ROOT.parent/"wave10_ridge"
COMMON = ("pod_basis", "c_site", "r_obs_var", "r_obs_cov", "p0_cov", "mu0_prior", "p_all_cov", "mu_all_prior")


class PlanningOnly:
    """Projection, dynamics and covariance come from the original frozen filter."""

    def __init__(self, original, planner):
        if not torch.equal(original.pod_basis, planner.pod_basis):
            raise ValueError("Different state coordinates")
        self.original = original
        self.planner = planner

    def rollout_latent(self, z, actions):
        return self.planner.rollout_latent(z, actions)

    def __getattr__(self, key):
        return getattr(self.original, key)


def common(a, b):
    for key in COMMON:
        if not torch.equal(a[key], b[key]):
            raise ValueError("Reidentification changed "+key)


def design(split, basis):
    z = split["u"].double().flatten(2) @ basis / len(basis)
    x = torch.cat([z[:, :-1], split["a"].double(), torch.ones_like(z[:, :-1, :1])], 2)
    return x.flatten(0, 1), z[:, 1:].flatten(0, 1)


def sensitivity(anchor, train, val, w):
    a, b, f = (anchor[k].double() for k in ("a_lin", "b_lin", "f_lin"))
    coeff = torch.cat((a, b, f[:, None]), 1).T
    def residual(x, y):
        return float((x @ coeff-y).norm()/y.norm())
    x, _ = train
    m = projections(dict(a_lin=a, b_lin=b))/3.
    p = w @ torch.linalg.pinv(w)
    return dict(anchor_id=ident(hashes(anchor)), train_error=residual(*train), val_error=residual(*val),
                gram_condition=float(torch.linalg.cond(x.T @ x)), spectral_radius=float(torch.linalg.eigvals(a).abs().max()),
                response_norm=float(m.norm()), response_hash=tensor_id(m), outside=float((m-m @ p).norm()/m.norm()),
                last16_fraction=float(m[:, 16:].norm()/m.norm()), last8_fraction=float(m[:, 24:].norm()/m.norm()),
                condition_regularized=None)


@torch.no_grad()
def calibrate(out, c):
    ds = c["ds"]
    cache = load(base("ks", ds)/"anchor.pt")
    reference = cache["anchor"]
    data = load(dataset("ks", ds))
    train, val = data["train_100"], data["val_id"]
    if (ident(hashes(reference)) != cache["id"] or hashes(train) != cache["info"]["train"] or
            hashes(val) != cache["info"]["validation"]):
        raise ValueError("Changed training protocol")
    meta = data["meta"]
    pde = environment(meta)
    basis = reference["pod_basis"].double()
    w = (reference["pod_basis"].T @ maps(pde)[0]).double()
    source, validation = design(train, basis), design(val, basis)
    gram = source[0].T @ source[0]
    rows, fits = {}, {}
    for q in c["powers"]:
        print("fit", ds, q, flush=True)
        if q == -4:
            anchor = reference
        else:
            torch.manual_seed(20301)
            anchor = fit_pod_dmdc_anchor(train["u"], train["a"],
                lambda u: pde.observe_sparse(u, meta["num_sensors"], noise_std=0.)[0],
                32, meta["noise_std"], ridge=10.**q)
            common(reference, anchor)
            fits[q] = anchor
        row = sensitivity(anchor, source, validation, w)
        row["condition_regularized"] = float(torch.linalg.cond(gram+10.**q*torch.eye(len(gram), dtype=torch.double)))
        rows[str(q)] = row
    atomic(out/"fits.pt", fits)
    return dict(fits=rows, train=cache["info"]["train"], validation=cache["info"]["validation"],
                pod=tensor_id(reference["pod_basis"]), original_id=cache["id"],
                feature_rms=source[0].square().mean(0).sqrt().tolist())


def controller(c, bank):
    ds = c["ds"]
    info = json.loads((STUDY/"jobs"/c["fit"]/"status.json").read_text())
    if info["status"] != "complete" or info["configuration"]["ds"] != ds:
        raise ValueError("Missing calibration")
    anchor = load(Path(info["artifact_path"])/"fits.pt")[c["power"]]
    fit = info["metrics"]["fits"][str(c["power"])]
    if ident(hashes(anchor)) != fit["anchor_id"]:
        raise ValueError("Corrupt calibration")
    original, summary, ckpt = restore("ks", ds, "linear", 42)
    common(load(base("ks", ds)/"anchor.pt")["anchor"], anchor)
    original_id = ident(hashes(original.state_dict()))
    cfg = c["baseline"]
    parent = json.loads((ROOT/"jobs"/c["source"]/"status.json").read_text())
    m = parent["metrics"]
    if (parent["configuration"] != cfg or parent["status"] != "complete" or
            m["checkpoint_state"] != original_id or m["pair_id"] != bank["pair_id"] or
            m["anchor_id"] != summary["anchor_id"] or summary["anchor_id"] != info["metrics"]["original_id"]):
        raise ValueError("Different base fit or input bank")
    replacement = copy.deepcopy(original)
    attach(replacement, anchor)
    verify_anchor(replacement, anchor)
    if c["phase"] == "planning":
        model = PlanningOnly(original, replacement)
    elif c["phase"] == "joint" and cfg["mode"] == "adaptive":
        model = replacement
    else:
        raise ValueError("Unregistered information change")
    ids = dict(checkpoint=str(ckpt), original_id=original_id, anchor_id=fit["anchor_id"],
               checkpoint_state=ident(hashes(replacement.state_dict())),
               filter_id=ident(hashes(model.belief_filter.state_dict())),
               propagation_id=ident(hashes(model.dynamics.state_dict())), baseline=c["source"])
    if c["phase"] == "planning" and ids["filter_id"] != m["filter_id"]:
        raise ValueError("Changed frozen filter")
    obs = None
    if cfg["mode"] != "adaptive":
        net, fit_info = restore_observer("ks", ds, cfg["observer_seed"], cfg["objective"], "extended")
        if fit_info["state_id"] != m["observer"]["state_id"] or fit_info["anchor_id"] != m["anchor_id"]:
            raise ValueError("Different learned observer")
        ids["observer"] = fit_info
        obs = Causal(net)
    return model, obs, ids


def run(out, c):
    bank = case("ks", c["ds"], "stationary", n=64, horizon=500)
    model, obs, ids = controller(c, bank)
    tr, _ = simulate(bank, model, mode=c["baseline"]["mode"], steps=6, length=6, detail=True, observer=obs)
    m = summarize(tr, bank)
    m.update(ids, action_sha256=tensor_id(tr["action"]), trace_sha256=ident(hashes(tr)))
    atomic(out/"trace.pt", dict(trace=tr, input_id=bank["input_id"], pair_id=bank["pair_id"], offset=0))
    return m
