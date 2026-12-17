"""Train matched residuals with a single cached POD and shared stochastic batches."""
from __future__ import annotations

import copy
import math
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from pde_wm.models.route_b_ph_wm import fit_pod_dmdc_anchor
from scripts.run_experiment import build_method
from scripts.run_wave9_long_closed_loop import _fit_dmdc_lqr_controller
from .common import (ENVS, FIXED, METHODS, atomic, attach, base, checkpath, dataset, environment,
                     hashes, ident, load, sha, tensor_id, verify_anchor)


def prepare(env, ds):
    folder = base(env, ds)
    file = dataset(env, ds)
    data = load(file)
    meta = data["meta"]
    assert meta["env"] == ENVS[env]
    train = data["train_100"]
    for key in ("train_100", "val_id"):
        for k, v in data[key].items():
            if not torch.isfinite(v).all():
                raise FloatingPointError(f"Nonfinite {key}.{k}")
    train_hash = hashes(train)
    val_hash = hashes(data["val_id"])
    pde = environment(meta)
    torch.manual_seed(20301)
    anchor = fit_pod_dmdc_anchor(
        train["u"], train["a"],
        lambda u: pde.observe_sparse(u, meta["num_sensors"], noise_std=0.)[0],
        48 if meta["spatial_dim"] == 2 else 32, meta["noise_std"])
    torch.manual_seed(20302)
    dmdc = _fit_dmdc_lqr_controller(pde, meta["env"], train, meta)
    info = dict(env=env, dataset_seed=ds, dataset_sha256=sha(file), train=train_hash,
                validation=val_hash, anchor=hashes(anchor), dmdc=hashes(dmdc),
                pod_seed=20301, classical_seed=20302, meta=meta)
    aid = ident(info["anchor"])
    if (folder / "anchor.pt").exists():
        old = load(folder / "anchor.pt")
        if old["id"] != aid or old["info"]["train"] != train_hash:
            raise ValueError("Attempted to replace an existing unmatched anchor")
    atomic(folder / "anchor.pt", dict(anchor=anchor, dmdc=dmdc, id=aid, info=info))
    atomic(folder / "protocol.json", info)
    return dict(anchor_id=aid, split_id=ident(train_hash), dataset_sha256=info["dataset_sha256"])


def _ds(s, n=None):
    return TensorDataset(*(s[k][:n] for k in ("u", "a", "y_sparse", "mask", "q")))


def train(env, ds, method, seed, epochs=60, device="cpu"):
    dest = checkpath(env, ds, method, seed)
    if method in FIXED:
        seed, epochs = 42, 0
    cache = load(base(env, ds) / "anchor.pt")
    if ident(hashes(cache["anchor"])) != cache["id"]:
        raise ValueError("Damaged training anchor")
    key = dict(env=ENVS[env], method=METHODS[method], seed=seed, epochs=epochs,
               dataset_seed=ds, anchor_id=cache["id"], split_id=ident(cache["info"]["train"]),
               batch_size=32, dt=0.2, route_b_version=3, precision="float32", device=device,
               train_stream_seed=50000 + seed, version="matched1")
    if dest.exists():
        old = load(dest)
        if all(old["summary"].get(k) == v for k, v in key.items()):
            return old["summary"]
        raise ValueError("Existing checkpoint differs from recipe")
    data = load(dataset(env, ds))
    if hashes(data["train_100"]) != cache["info"]["train"] or hashes(data["val_id"]) != cache["info"]["validation"]:
        raise ValueError("Dataset changed since anchor fit")
    meta = data["meta"]
    torch.manual_seed(seed)
    net = build_method(METHODS[method], meta, torch.device("cpu"))
    attach(net, cache["anchor"])
    verify_anchor(net, cache["anchor"])
    net.to(device)
    groups = []
    for gal, lr in [(True, .003), (False, .001)]:
        params = [p for name, p in net.named_parameters()
                  if p.requires_grad and name.startswith("dynamics.gal_") == gal]
        if params:
            groups.append(dict(params=params, lr=lr, weight_decay=.01))
    opt = torch.optim.AdamW(groups)

    def scale(ep):
        if ep < 5:
            return (ep + 1.) / 5
        return .05 + .475 * (1. + math.cos(math.pi * (ep - 5) / max(1, epochs - 5)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, scale)
    train_set = _ds(data["train_100"])
    val = DataLoader(_ds(data["val_id"], 32), batch_size=32, shuffle=False)
    start, best, best_epoch, best_state, hist = 0, math.inf, -1, None, []
    progress = dest.parent / "resume.pt"
    if progress.exists():
        saved = load(progress)
        if saved["key"] != key:
            raise ValueError("Resume recipe differs")
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        best, best_epoch, best_state = saved["best"]
        start, hist = saved["epoch"] + 1, saved["history"]
    t0 = time.monotonic()
    for ep in range(start, epochs + 1):
        running, count = 0., 0
        if ep:
            # Methods have different initialization costs. Reset the data stream explicitly.
            torch.manual_seed(key["train_stream_seed"] + ep * 1000)
            net.train()
            for batch in DataLoader(train_set, batch_size=32, shuffle=True):
                opt.zero_grad(set_to_none=True)
                loss, _ = net.compute_training_loss(*(t.to(device) for t in batch))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss epoch {ep}")
                loss.backward()
                for params in (net.core_parameters(), net.assimilation_parameters()):
                    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                running += loss.item()
                count += 1
            sched.step()
        if ep % 5 == 0 or ep == epochs:
            net.eval()
            with torch.no_grad():
                _, stats = net.compute_training_loss(*(v.to(device) for v in next(iter(val))))
            score = float(stats["val_loss_clean"])
            if not math.isfinite(score):
                raise FloatingPointError(f"Nonfinite validation loss epoch {ep}")
            if score < best:
                best, best_epoch = score, ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            hist.append(dict(epoch=ep, val_loss=score, train_loss=running / count if count else None))
            print(f"{env} {method} {seed} epoch={ep} val={score:.8g} elapsed={time.monotonic()-t0:.1f}", flush=True)
            if ep != epochs:
                atomic(progress, dict(key=key, epoch=ep, net=net.state_dict(), optimizer=opt.state_dict(),
                                      scheduler=sched.state_dict(), history=hist, best=(best, best_epoch, best_state)))
    net.load_state_dict(best_state)
    verify_anchor(net, cache["anchor"])
    summary = dict(**key, best_epoch=best_epoch, best_val_loss=best, state_id=ident(hashes(best_state)),
                   k_fixed_sha256=tensor_id(net.belief_filter.k_fixed))
    atomic(dest, dict(summary=summary, model=best_state, meta=meta))
    atomic(dest.parent / "history.json", dict(**summary, history=hist))
    return summary
