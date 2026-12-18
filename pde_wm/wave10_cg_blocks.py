"""Fresh ControlGym batch replication. Keep the first external study immutable."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from .wave10 import external as cg, external_candidate as candidate, external_confirm as previous
from .wave10 import fir, observer, training
from .wave10.common import ENVS, atomic, base, dataset, hashes, ident, load, sha, tensor_id
from .wave10.recipes import job
from .wave10.telemetry import event_codes, list_finite

VERSION = "cg_independent_blocks_v1"
BLOCKS = tuple((416701+257*i, 1201+2*i) for i in range(32))
PRIOR = ((cg.DATA_SEED, cg.TEST_SIZE), *((d, previous.N) for d in previous.DATA_SEEDS))
STAGES = ("prepare", "train", "fir", "observer", "eval")
ARMS = dict(previous.ARMS, **{"half.fir": ("observer", "fir")})
FIXED = previous.FIXED | {"half.fir"}
COMPARISONS = (*previous.PRIMARY, ("half.direct", "half.contrast"), ("half.direct", "half.fir"),
               ("half.contrast", "half.fir"), ("ph", "linear"), ("ph", "free"), ("ph", "ph.fixed"))
FAMILY = 2 * len(COMPARISONS) * len(cg.ENV_IDS)
N = 256
ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT/"docs/WAVE10_CG_BLOCKS_PREREGISTRATION.md"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def design():
    return dict(protocol=VERSION, preregistration=previous.lf_digest(DOCUMENT),
                original=previous.plan(), blocks=BLOCKS, prior=PRIOR, arms=ARMS,
                locked_pairs=COMPARISONS, both_directions=True, family=FAMILY, starts=N,
                fir_taps=fir.TAPS, fir_ridge=fir.RIDGE, fir_scale=fir.ACTION_SCALE,
                split_lengths=[cg.TRAIN_SIZE, cg.VAL_SIZE, N], label_order=list(cg.ENV_IDS))


def recipes(stage):
    require(stage in STAGES, "Unregistered stage")
    key = design()
    for ds, label in BLOCKS:
        for env in cg.ENV_IDS:
            cfg = dict(stage=stage, env=env, ds=ds, protocol=VERSION, plan_id=ident(key),
                       device="cuda" if stage == "observer" else "cpu", preregistration=key["preregistration"])

            def trial(question, **settings):
                return job("cg_blocks", question, **cfg, **settings)

            if stage == "prepare":
                yield trial("Generate disjoint native resets for an independent batch.", method="data", seed=ds, n=N)
            elif stage == "train":
                for method in previous.FAMILIES:
                    yield trial("Match the training split and estimator across dynamics.",
                                method=method, seed=42 if method == "linear" else label,
                                epochs=0 if method == "linear" else 60)
            elif stage in ("observer", "fir"):
                for obj in (candidate.OBJECTIVES if stage == "observer" else ("fir",)):
                    yield trial("Fit feedback from measurements and past commands on the same offline labels.",
                                method=obj, objective=obj, seed=42 if stage == "fir" else label,
                                updates=candidate.UPDATES if stage == "observer" else 0,
                                coverage="offline", sensors=candidate.SENSORS)
            else:
                for arm, (method, intervention) in ARMS.items():
                    half = dict(controller="half", objective=intervention,
                                updates=0 if arm in FIXED else candidate.UPDATES,
                                coverage="offline", sensors=candidate.SENSORS)
                    yield trial("Estimate the probability of an improvement in a fresh native batch.",
                                arm=arm, method=method, seed=42 if arm in FIXED else label, n=N, layout="all",
                                horizon=cg.EVAL_LENGTH, length=cg.LENGTH, steps=cg.STEPS,
                                **(half if arm.startswith("half.") else dict(mode=intervention)))


def starts(fields):
    return {name: [tensor_id(row.to(dtype)) for row in fields]
            for name, dtype in (("f64", torch.float64), ("f32", torch.float32))}


def old_starts(env):
    """Repeat the historical reset calls. No prior results or model weights are needed."""
    panel = {"f64": [], "f32": []}
    for d, n in PRIOR:
        for split, length in (("train", cg.TRAIN_SIZE), ("val", cg.VAL_SIZE), ("test", n)):
            ids = cg._seeds(env, d, split, length)[0]
            init = cg._initial(env, ids)[1]
            for key, values in starts(init).items():
                panel[key].extend(values)
    return panel


def eligible(old, banks):
    """Verify cross-block and split assignments using inputs only, before any model fitting."""
    require(set(old) == set(cg.ENV_IDS), "Incomplete historical reset inventory")
    require(set(banks) == {f"{e}_{d}" for d, _ in BLOCKS for e in cg.ENV_IDS}, "Incomplete reset grid")
    streams, seeds = set(), set()
    digest = ident(design())
    for e in cg.ENV_IDS:
        seen = {k: set(old[e][k]) for k in ("f64", "f32")}
        prior_size = sum(cg.TRAIN_SIZE + cg.VAL_SIZE + n for _, n in PRIOR)
        require(all(len(old[e][k]) == len(seen[k]) == prior_size for k in seen), "Invalid historical inventory")
        for d, n in PRIOR:
            for split, size in (("train", cg.TRAIN_SIZE), ("val", cg.VAL_SIZE), ("test", n)):
                ids, controls, noise = cg._seeds(e, d, split, size)
                seeds.update(ids.tolist())
                streams.update([controls, noise])
        for d, _ in BLOCKS:
            b = banks[f"{e}_{d}"]
            require(b["plan_id"] == digest and b["meta"]["env"] == ENVS[e] and b["dataset_seed"] == d
                    and b["anchor_id"] == ident(b["anchor"]) and b["split_sizes"] == [160, 32, 256],
                    "Changed plant or dataset recipe")
            for key, split, length in (("train", "train", 160), ("validation", "val", 32), ("test", "test", 256)):
                ids, a, u = cg._seeds(e, d, split, length)
                require(max(a, u, int(ids[-1])) < 2**32 and b[key]["reset_seeds"] == tensor_id(ids)
                        and not seeds.intersection(ids.tolist()), "Reset seed range or hash mismatch")
                require(a not in streams and u not in streams and a != u, "Shared PyTorch random stream")
                if split == "test":
                    require(b["evaluation_seed"] == u and b["pairing"]["reset_seeds"] == tensor_id(ids),
                            "Incorrect test measurement pairing")
                seeds.update(ids.tolist())
                streams.update([a, u])
                for precision in seen:
                    field_ids = b["initial_ids"][key] if precision == "f64" else b["initial_ids_f32"][key]
                    require(len(field_ids) == len(set(field_ids)) == length
                            and not seen[precision].intersection(field_ids), f"Repeated initial condition in {e}")
                    seen[precision].update(field_ids)
    noises = [v[k]["noise"] for v in banks.values() for k in ("train", "validation", "test")]
    require(len(noises) == len(set(noises)), "Repeated noise tensor")
    return dict(blocks=len(BLOCKS), resets=len(seeds), fresh=len(banks)*(cg.TRAIN_SIZE+cg.VAL_SIZE+N),
                distinct_split_noise=len(noises), design=digest, history=ident(old),
                banks={k: ident(v) for k, v in sorted(banks.items())})


def checked_pack(env, ds):
    pack = candidate._pack(env, ds, "offline", candidate.SENSORS)
    info = pack["info"]
    require(info["plan_id"] == ident(design()) and info["meta"]["confirmation"] == VERSION,
            "ControlGym block cache provenance differs")
    require(hashes(pack["classical"]) == info["classical"] and sha(dataset(env, ds)) == info["dataset_sha256"],
            "Changed classical fit or episode bank")
    return pack


def prepare(env, ds):
    path = dataset(env, ds)
    dest = base(env, ds) / "anchor.pt"
    if dest.exists():
        return checked_pack(env, ds)["info"]
    audit = cg._native_audit(env)
    train = cg._split(env, ds, "train", cg.TRAIN_SIZE, cg.TRAIN_LENGTH)
    val = cg._split(env, ds, "val", cg.VAL_SIZE, cg.TRAIN_LENGTH)
    test = cg._split(env, ds, "test", N, cg.EVAL_LENGTH)
    splits = {"train": train, "validation": val, "test": test}
    row_ids = {name: [tensor_id(x) for x in split["initial"]] for name, split in splits.items()}
    initial = torch.cat([s["initial"] for s in splits.values()])
    unique = {key: len(torch.unique(initial.to(dtype), dim=0))
              for key, dtype in (("f64", torch.float64), ("f32", torch.float32))}
    if unique["f64"] != len(initial) or unique["f32"] != len(initial):
        raise ValueError("Repeated reset state. Preserve the failed job without replacing any seed")
    meta = dict(env=ENVS[env], spatial_dim=1, spatial_shape=[256], channels=1, num_sensors=10,
                observable_dim=3, action_dim=8, noise_std=cg.NOISE_STD, horizon=cg.TRAIN_LENGTH,
                test_horizon=cg.EVAL_LENGTH, protocol=cg.VERSION, sensor_idx=audit["sensors"],
                confirmation=VERSION)
    atomic(path, dict(meta=meta, train_100=train, val_id=val, test_id=test))
    anc, classical = cg._anchor(train, 32), cg._anchor(train, 16)
    if not torch.equal(anc["pod_basis"][:, :16], classical["pod_basis"]):
        raise ValueError("DMDc16 POD basis is misaligned")
    hid = hashes(anc)
    w, h = candidate.maps(anc["b_lin"])
    initial32 = {name: [tensor_id(x.float()) for x in split['initial']] for name, split in splits.items()}
    paired_noise = test["noise"][:, :cg.EVAL_LENGTH]
    pairing = hashes(dict(initial=test["initial"], reset_seeds=test["reset_seeds"], C=test["C"],
                          noise=paired_noise, zero=test["zero"], zero_native=test["zero_native"]))
    sensors = hashes(dict(C=test["C"].float(), mask=cg._mask("all", N, cg.EVAL_LENGTH), noise=paired_noise))
    info = dict(version=cg.VERSION, plan_id=ident(design()), anchor=hid, anchor_id=ident(hid),
                classical=hashes(classical), dataset_sha256=sha(path), dataset_seed=ds, meta=meta, audit=audit,
                map_id=ident(hashes(dict(W=w, H=h))), pairing=pairing, sensor=sensors,
                initial_ids=row_ids, initial_ids_f32=initial32, all_initial_unique=unique, split_sizes=[len(v) for v in row_ids.values()],
                test_unique=len(row_ids["test"]), evaluation_seed=test["obs_seed"],
                **{name: hashes(s) for name, s in splits.items()})
    atomic(dest, dict(id=info["anchor_id"], anchor=anc, classical=classical, info=info))
    atomic(base(env, ds) / "protocol.json", info)
    return info


class RidgePolicy(candidate.Policy):
    """Reuse the exact causal interface, command scaling and failed-row handling."""

    def __init__(self, task, pack, w):
        net, meta = fir.restore_observer(task["env"], task["ds"], 42, "fir", "offline", candidate.SENSORS)
        require(meta["anchor_id"] == pack["id"] and meta["stream_id"] == ident(pack["info"]["train"])
                and meta["rows"] == cg.TRAIN_SIZE*(cg.TRAIN_LENGTH+1), "Unexpected FIR fit")
        self.task, self.w = task, w
        self.net = self.filt = self.warm = self.dynamics_id = None
        self.observer_id = meta["state_id"]
        self.causal = observer.Causal(net)


def evaluate_fir(task):
    """Mirror the historical official rollout, changing only the policy constructor."""
    require(task["objective"] == "fir" and task["seed"] == 42, "Expected fixed FIR control")
    start = time.monotonic()
    env, ds, layout, n, horizon = (task[k] for k in ("env", "ds", "layout", "n", "horizon"))
    if task["device"] != "cpu" or layout not in ("all", "blackout"):
        raise ValueError("Expected the native CPU panel with ten sensors")
    pack = candidate._pack(env, ds, task["coverage"], task["sensors"])
    info = pack["info"]
    data = load(dataset(env, ds))
    s = data["test_id"]
    if data["meta"] != info["meta"] or hashes(s) != info["test"]:
        raise ValueError("Test split mismatch")
    if not (0 < n <= len(s["initial"]) and 0 < horizon <= s["zero"].shape[1]):
        raise ValueError("Missing paired reference data")
    ids = s["reset_seeds"][:n]
    episodes, x = cg._initial(env, ids)
    mat = s["C"].float()
    if (not torch.equal(x, s["initial"][:n]) or not torch.equal(torch.from_numpy(episodes[0].C), s["C"])
            or horizon > episodes[0].n_steps):
        raise ValueError("Native reset, horizon or sensor mismatch")
    noise = s["noise"][:n, :horizon]
    mask = cg._mask(layout, n, horizon)
    pairing = hashes(dict(initial=x, reset_seeds=ids, C=s["C"], noise=noise,
                          zero=s["zero"][:n, :horizon], zero_native=s["zero_native"][:n, :horizon]))
    sensor = hashes(dict(mask=mask, C=mat, noise=noise))
    w, h = candidate.maps(pack["anchor"]["b_lin"])
    basis = pack["anchor"]["pod_basis"]
    policy = RidgePolicy(task, pack, w)
    prev, alive = torch.zeros(n, 8), torch.ones(n, dtype=torch.bool)
    threshold = 100. * x.square().mean(-1).clamp_min(1.)
    trace, control_s = [], 0.
    for k in range(horizon):
        y = ((x.float() @ mat.T) + noise[:, k]) * mask[:, k]
        tic = time.monotonic()
        action, post, p, aux, plan = policy.step(k, y, mask[:, k], prev)
        control_s += time.monotonic() - tic
        code = event_codes(y, aux, plan, action, x, x.new_zeros(n))
        execute = alive & (code == 0)
        x1, native, done, trunc, bad = cg._advance(episodes, x, action, execute, k+1)
        if done.any() and k+1 != horizon:
            raise ValueError("Unexpected episode termination")
        field = x1.square().mean(-1)
        effort = .01 * action.double().square().mean(-1)
        cost = field + effort
        code = event_codes(y, aux, plan, action, x1, cost)
        code[~alive] = 0
        physical = bad | (execute & (~torch.isfinite(cost) | (field > threshold)))
        # Direct observers have a task coordinate p and no latent field. Name this explicitly in the record.
        output_bad = alive & (~torch.isfinite(post).all(-1) | (post.abs() > 100.).any(-1))
        # Post hoc diagnostics use x_k only AFTER the action has been executed.
        residual = (p - (x.float() @ basis / len(basis)) @ w).double()
        proxy_regret = ((residual @ h.double()) * residual).sum(-1)
        l2 = x.new_full((n,), torch.nan)
        saturation = (action.abs() >= 1.199999).float().mean(-1)
        trace.append(dict(field=field, effort=effort.masked_fill(~execute, torch.nan),
                          cost=cost, native=native, done=done, trunc=trunc, module=code,
                          physical=physical, latent=output_bad, saturated=saturation.masked_fill(~execute, torch.nan),
                          relative_l2=l2.masked_fill(~execute, torch.nan),
                          proxy_error=proxy_regret.masked_fill(~execute, torch.nan),
                          proxy_clip=(p.abs() >= 1.2).float().mean(-1).masked_fill(~execute, torch.nan),
                          action=action.masked_fill(~execute[:, None], torch.nan)))
        alive &= code == 0
        policy.mask_failed(alive)
        prev = action.masked_fill(~alive[:, None], 0.)
        x = x1.masked_fill(~alive[:, None], 0.)
        if (k+1) % 10 == 0:
            print(env, task["objective"], task["controller"], layout, k+1, int(alive.sum()), flush=True)
    panels, summary = {}, {}
    for length in sorted({min(20, horizon), horizon}):
        key = str(length)
        panels[key], summary[key] = cg._prefix(trace, s, length)
        for stat in ("proxy_error", "proxy_clip"):
            panels[key][stat] = list_finite(torch.stack([r[stat] for r in trace[:length]], 1).mean(1))
    return dict(task=task, pair_id=ident(pairing), pairing=pairing, sensor_id=ident(sensor), sensor=sensor,
                anchor_id=pack["id"], stream_id=ident(info["train"]), dataset_sha256=info["dataset_sha256"],
                map_id=ident(hashes(dict(W=w, H=h))), dynamics_id=policy.dynamics_id, observer_id=policy.observer_id,
                sensors=info["audit"]["sensors"], noise_std=cg.NOISE_STD, audit=info["audit"],
                evaluation_seed=s["obs_seed"], reset_seeds=ids.tolist(), native_limit=episodes[0].n_steps,
                initial_ids=[tensor_id(v) for v in s["initial"][:n]], output_space="p",
                action_sha256=tensor_id(torch.stack([r["action"] for r in trace], 1)),
                control_s=control_s, elapsed_s=time.monotonic()-start, summary=summary, by_horizon=panels)


def run(out, task, approval=None):
    """Run one locked assignment, leaving scores out of the launcher's log."""
    stage, e, d, t = (task[k] for k in ("stage", "env", "ds", "seed"))
    require(task in list(recipes(stage)), "Unregistered ControlGym block job")
    if stage == "prepare":
        data = dict(protocol_info=prepare(e, d))
    else:
        pack = checked_pack(e, d)
        require(approval == ident(pack["info"]), "Missing or stale input certificate")
        if stage == "train":
            data = dict(training=training.train(e, d, task["method"], t, epochs=task["epochs"], device="cpu"))
        elif stage in ("observer", "fir"):
            args = {k: task[k] for k in ("env", "ds", "objective", "seed", "coverage", "sensors", "device")}
            trained = (observer.train(out, **args, updates=task["updates"]) if stage == "observer"
                       else fir.train(out, **args))
            data = dict(training=trained, map_id=pack["info"]["map_id"])
        else:
            if task["arm"] == "half.fir":
                data = evaluate_fir(task)
            elif task["arm"].startswith("half."):
                data = candidate._evaluate(task)
            else:
                options = {k: task[k] for k in ("env", "ds", "method", "seed", "mode", "layout",
                                                "stage", "n", "horizon", "steps", "length")}
                data = cg._evaluate(**options, protocol=cg.VERSION)
            require(data["pairing"] == pack["info"]["pairing"] and data["sensor"] == pack["info"]["sensor"]
                    and data["initial_ids"] == pack["info"]["initial_ids"]["test"], "Changed test inputs")
    data["task"] = task
    path = out/"batch.json"
    atomic(path, data)
    return dict(plan_id=task["plan_id"], file_sha256=previous.lf_digest(path), canonical_sha256=ident(data))
