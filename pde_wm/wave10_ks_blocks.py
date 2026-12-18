"""Independent KS replication of the estimation and identification interventions.

All training and test draws here are independent of the earlier registered
families. No geometry or planning choice is made from reserved outcomes.
"""
from __future__ import annotations

from contextlib import contextmanager
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import torch

from .wave10 import bank as banks, common as cm, holdout, panel, training
from .wave10.common import atomic, base, checkpath, dataset, environment, hashes, ident, load, sha, tensor_id
from .wave10.filters import FrozenFilter, projections
from .wave10.experiment import simulate
from .wave10.observer import Causal, restore_observer
from .wave10.physical import maps
from .wave10.telemetry import summarize, signed_first, list_finite
from . import wave10_kernel as kernel, wave10_ridge as ridge

STUDY = cm.ROOT.parent/"wave10_ks_blocks"
MODELS = ("linear", "free", "ph", "gru")
OBJECTIVES = ("contrast", "state")
TREATMENTS = ("whole", "carry", "zero", "shadow", "reflect", "oracle")
FEEDBACK = [[a, "extended", .5, "history"] for a in (*OBJECTIVES, "direct", "fir")]
H, N = 500, 256


def controllers():
    """(dynamics, observer, interposition, planning ridge power, training ridge power)."""
    for m, a, v in product(MODELS, OBJECTIVES, TREATMENTS):
        yield m, a, v, -4, -4
    for m, a, v in product(MODELS, OBJECTIVES, ("whole", "carry")):
        yield m, a, v, -3, -3
    for m, q in product(MODELS, (-4, -3)):
        yield m, "kf", "adaptive", q, q
    yield "dmdc", "kf", "lqr", None, None
    yield "linear", "kf", "adaptive", 1, 1
    for q in (-3, 1):
        yield "linear", "kf", "adaptive", q, -4
    # A whole, learned observer uses no propagated prior. Its -3 linear plan
    # is identical under the two filter fits and is evaluated just once.
    for a in OBJECTIVES:
        yield "linear", a, "carry", -3, -4


def name(v):
    return "_".join(map(str, v))


def draw(out, c):
    d = c["ds"]
    target = dataset("ks", d)
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = base("ks", d)/"ks_blocks_publish.json"
    if not receipt.exists():
        if target.exists() or (base("ks", d)/"anchor.pt").exists():
            raise ValueError("A dataset or anchor already occupies this key")
        work = target.parent/(".ks_blocks_"+out.name)
        work.mkdir(exist_ok=False)
        args = holdout.generator_args("ks", d, N, work)
        subprocess.run([sys.executable, "-u", str(holdout.SOURCE/"scripts/generate_datasets.py"), *args],
                       check=True)
        info = holdout.inspect_bank("ks", d, N, work/target.name)
        atomic(receipt, dict(staging=work.name, info=info))
    record = json.loads(receipt.read_text())
    stage = record["staging"]
    if Path(stage).name != stage or not stage.startswith(".ks_blocks_attempt_"):
        raise ValueError("Unknown staging path")
    raw = target.parent/stage/target.name
    info = holdout.inspect_bank("ks", d, N, raw)
    if info != record["info"]:
        raise ValueError("Draw changed before publication")
    holdout.publish(raw, target)
    holdout.publish(raw.with_name("ks1d_burnin_meta.json"), target.with_name("ks1d_burnin_meta.json"))
    if sha(target) != info["actual_sha256"]:
        raise ValueError("Draw changed after publication")
    return info


def bank(d):
    return banks.case("ks", d, "stationary", cohort="confirm", n=N, horizon=H)


@contextmanager
def location(q):
    """The identical estimator and training routine, with isolated checkpoint paths.

    common.base and common.checkpath resolve ROOT at call time. Dataset paths
    are unchanged. Each worker process handles a single assignment.
    """
    if q not in (-4, -3, 1):
        raise ValueError("Unknown identification")
    previous = cm.ROOT
    try:
        if q != -4:
            cm.ROOT = STUDY/f"alternative_{q}"
        yield
    finally:
        cm.ROOT = previous


def fit_path(d, q):
    with location(q):
        return base("ks", d)/"anchor.pt"


def model_at(d, t, method, q):
    with location(q):
        model, summary, path = cm.restore("ks", d, method, t)
    if summary["state_id"] != ident(hashes(model.state_dict())):
        raise ValueError("Checkpoint changed")
    return model, summary, path


@torch.no_grad()
def prepare(d):
    from pde_wm.models.route_b_ph_wm import fit_pod_dmdc_anchor
    original = training.prepare("ks", d)
    cache = load(fit_path(d, -4))
    data = load(dataset("ks", d))
    meta, train = data["meta"], data["train_100"]
    pde = environment(meta)
    basis = cache["anchor"]["pod_basis"]
    w = (basis.T @ maps(pde)[0]).double()
    source = ridge.design(train, basis.double())
    validation = ridge.design(data["val_id"], basis.double())
    fits = {}
    for q in (-4, -3, 1):
        if q == -4:
            anchor = cache["anchor"]
        else:
            torch.manual_seed(20301)
            anchor = fit_pod_dmdc_anchor(train["u"], train["a"],
                lambda u: pde.observe_sparse(u, meta["num_sensors"], noise_std=0.)[0],
                32, meta["noise_std"], ridge=10.**q)
            ridge.common(cache["anchor"], anchor)
            path = fit_path(d, q)
            info = dict(cache["info"], anchor=hashes(anchor), ridge=10.**q)
            saved = dict(anchor=anchor, id=ident(info["anchor"]), info=info)
            if path.exists():
                prior = load(path)
                if prior["info"] != info or saved["id"] != ident(hashes(prior["anchor"])):
                    raise ValueError("Different previous identification")
            else:
                atomic(path, saved)
        fits[str(q)] = ridge.sensitivity(anchor, source, validation, w)
        gram = source[0].T @ source[0]
        reg = gram + 10.**q * torch.eye(len(gram), dtype=gram.dtype)
        fits[str(q)]["condition_regularized"] = float(torch.linalg.cond(reg))
    inputs = banks.generate(env="ks", ds=d, schedule="stationary", cohort="confirm")
    return dict(original=original, fits=fits, inputs=inputs, pod=tensor_id(basis),
                dmdc=ident(hashes(cache["dmdc"])), readout=tensor_id(w))


def derivative(out, d):
    x = bank(d)
    pde = environment(x["meta"])
    basis = load(fit_path(d, -4))["anchor"]["pod_basis"]
    w = (basis.T @ maps(pde)[0]).double()
    pde, basis = pde.double(), basis.double()
    u = x["initial"].double()
    truth = kernel.mixed_response(pde, u, basis, 6)
    checks = kernel.difference(pde, u, basis, 6, None, truth)
    vals = dict(physical=truth, checks=checks, w=w)
    fits = {}
    for q in (-4, -3, 1):
        a = load(fit_path(d, q))["anchor"]
        kernel.same(a["pod_basis"].double(), basis)
        m = projections(dict(a_lin=a["a_lin"].double(), b_lin=a["b_lin"].double()))/3.
        vals[str(q)] = m
        fits[str(q)] = ident(hashes(a))
    atomic(out/"response.pt", vals)
    return dict(pair_id=x["pair_id"], inputs=x["input_id"], fits=fits, response=ident(hashes(vals)))


class Observed:
    """Observe raw estimates and recurrent memory for event accounting only."""

    def __init__(self, net, v, model, x):
        self.observer = net
        self.v = v
        self.inner = Causal(net) if v in ("whole", "carry") else kernel.Intervention(
            net, v, shadow=FrozenFilter(model) if v == "shadow" else None,
            oracle=kernel.ReplayTruth(model, x) if v == "oracle" else None)
        self.flags, self.first = [], None

    @torch.no_grad()
    def update(self, k, y, mask, previous):
        result, reading = self.inner.update(k, y, mask, previous)
        if self.v in ("whole", "carry"):
            raw, memory = result, self.inner.memory[0]
        else:
            raw, memory = self.inner.raw[-1], self.inner.causal.memory[0]
        values = [raw, memory, reading]
        if self.v == "shadow":
            values.append(self.inner.extra[-1])
        a = torch.cat(values, 1)
        self.flags.append((~torch.isfinite(a) | (a.abs() > 100.)).any(-1))
        if not k:
            self.first = dict(first_raw=tensor_id(raw), first_readout=tensor_id(reading))
        return result, reading


def select(d, t, v, x):
    m, a, variant, q, r = v
    if m == "dmdc":
        fit = load(fit_path(d, -4))["dmdc"]
        return dict(dmdc=fit), dict(classical=ident(hashes(fit)))
    model, fit, path = model_at(d, t, m, r)
    original = load(fit_path(d, -4))["anchor"]
    ridge.common(original, load(fit_path(d, r))["anchor"])
    planning = fit
    if q != r:
        if m != "linear" or r != -4 or variant not in ("carry", "adaptive"):
            raise ValueError("Only the designated linear policies change the planner alone")
        planner, planning, _ = model_at(d, t, m, q)
        model = ridge.PlanningOnly(model, planner)
    proof = dict(prior=fit["state_id"], planning=planning["state_id"], prior_anchor=fit["anchor_id"],
                 planning_anchor=planning["anchor_id"], filter_id=ident(hashes(model.belief_filter.state_dict())),
                 checkpoint=str(path), selected_epoch=fit["best_epoch"])
    if a == "kf":
        return dict(model=model, mode="adaptive"), proof
    net, info = restore_observer("ks", d, t, a, "extended")
    if info["anchor_id"] != ident(hashes(original)):
        raise ValueError("Observer not fitted on the original common training stimuli")
    kernel.same(net.direction, model.pod_basis.T @ maps(environment(x["meta"]))[0])
    obs = Observed(net, variant, model, x)
    proof.update(observer=info["state_id"], stream=info["stream_id"])
    return dict(model=model, mode="subspace" if variant == "carry" else "observer", observer=obs), proof


def evaluate(out, c, x):
    v = tuple(c["arm"])
    options, proof = select(c["ds"], c["label"], v, x)
    tr, _ = simulate(x, steps=6, length=6, detail=True, **options)
    if "observer" in options:
        obs = options["observer"]
        if v[2] == "oracle":
            obs.inner.history(tr)  # verify the privileged branch against every realized field
        tr["observer_flag"] = torch.stack(obs.flags[:x["horizon"]], 1)
        proof.update(obs.first)
    proof["first_y"] = tensor_id(tr["y"][:, 0])
    tr["filter_flag"] = tr["latent_flag"].clone()
    if "observer_flag" in tr:
        tr["latent_flag"] = tr["filter_flag"] | tr["observer_flag"]
    result = summarize(tr, x)
    result.update(proof=proof, trace_id=ident(hashes(tr)), action_id=tensor_id(tr["action"]),
                  first_filter=signed_first(tr["filter_flag"]).tolist(),
                  first_observer=signed_first(tr["observer_flag"]).tolist() if "observer_flag" in tr else None,
                  first_rel_l2=list_finite(tr["rel_l2"][:, 0]), path_rel_l2=list_finite(tr["rel_l2"].double().mean(1)))
    atomic(out/"trace.pt", dict(trace=tr, pair_id=x["pair_id"], input_id=x["input_id"]))
    return result


def execute(c, out, expected=None):
    d, t, stage = c["ds"], c["label"], c["phase"]
    if stage == "draw":
        return draw(out, c)
    if sha(dataset("ks", d)) != expected["actual_sha256"]:
        raise ValueError("Independent split no longer matches its eligibility record")
    if stage == "prepare":
        return prepare(d)
    if stage == "train":
        with location(c["power"]):
            return training.train("ks", d, c["method"], c["seed"], c["epochs"], "cpu")
    if stage == "teach":
        from .wave10.teaching import run
        return run(out, env="ks", ds=d, shard=c["shard"], n=N, horizon=192, device="cuda")
    if stage == "observer":
        from .wave10.observer import train
        return train(out, env="ks", ds=d, seed=t, objective=c["objective"], coverage="extended",
                     updates=800, device="cuda")
    if stage == "fir":
        from .wave10.fir import train
        return train(out, env="ks", ds=d, seed=42, objective="fir", coverage="extended", device="cpu")
    if stage == "derivative":
        return derivative(out, d)
    if stage == "feedback":
        return panel.run(out, env="ks", ds=d, schedule="stationary", seed=t, n=N, horizon=H, cohort="confirm",
                         device="cpu", match_cpu=True, arms=FEEDBACK)
    if stage == "eval":
        return evaluate(out, c, bank(d))
    raise ValueError(stage)
