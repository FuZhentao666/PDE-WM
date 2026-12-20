"""Fixed-date KS paired continuations on development starts only.

Internal KS uses the project successor charge. ControlGym uses official
native calls with the pre-transition reward and a two-charge screening test.
Each arm observes only its own current sensors and previously executed action.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import math
import os
from pathlib import Path
import time

import torch

from .wave10 import common as cm

TASKS = ("ks", "cg_ks")
PROPOSALS = ("contrast", "fir")
ARMS = ("zero", "contrast_raw", "contrast_checked", "fir_raw", "fir_checked")
ENDS = (20, 50, 100, 200, 500)
TOL = 1.e-9


def require(value, message):
    if not value:
        raise ValueError(message)


def config(group):
    """One internal batch or one shard of official native instances per process."""
    require(group in ("kstrial", "ksdev"), "Unknown KS phase")
    trial = group == "kstrial"
    jobs = []
    for env in TASKS:
        native = env == "cg_ks"
        horizon = 20 if trial else (100 if native else 500)
        dates = [5, 20] if trial else ([20, 50] if native else [20, 50, 250])
        for fit in range(1 if trial else 3):
            ds, label = ((416701+257*fit, 1201+2*fit) if native
                         else (871211+151*fit, 1701+2*fit))
            for role in (("trial",) if trial else ("train", "dev")):
                key = 79*("trial", "train", "dev").index(role)+17*fit
                total = (2 if native else 8) if trial else 64
                size = min(total, 8) if native else total
                seed = 428611+key if native else 374117003+key
                noise = 10000*seed+8211 if native else 384119021+key
                for offset in range(0, total, size):
                    jobs.append(dict(stage="ks", group=group, env=env, role=role, fit=fit,
                                     ds=ds, label=label, n=size, offset=offset, total=total,
                                     initial=seed, noise=noise, horizon=horizon, periods=dates,
                                     backend="cpu" if native else "cuda",
                                     clock="pre" if native else "post", protocol=1))
    return jobs


def _finite(x):
    return torch.isfinite(x).reshape(len(x), -1).all(-1)


def energy(x, native):
    return x.square().sum(-1) if native else x.square().mean(-1)


def price(u, native):
    u = u.double()
    return u.square().sum(-1) if native else .01*u.square().mean(-1)


def local(plus, minus, u, native, last):
    """Hypothetical savings of the full proposal, even if the selector rejects."""
    a = energy(minus, native)
    b = energy(plus, native)+price(u, native)
    if native and last:
        return -price(u, native), torch.zeros_like(a, dtype=torch.bool)
    return a-b, a-b > TOL*torch.maximum(a, b).clamp_min(1.)


class Internal:
    native = False

    def __init__(self, pde):
        self.pde = pde

    def fork(self):
        return self  # Stateless batched transition.

    def step(self, x, u, alive, k):
        y = self.pde.step(x[:, None], u.double())[:, 0]
        cost = energy(y, False)+price(u, False)
        bad = alive & (~_finite(y) | ~torch.isfinite(cost))
        return y, cost, bad


class Native:
    """Each fork has independent simulator state, counter and random generator."""
    native = True

    def __init__(self, episodes):
        self.episodes = episodes

    def fork(self):
        # ControlGym 1.0.0 reads fixed geometry and mutates only the state,
        # generator and step count during a KS step. Share no mutable history.
        other = []
        for src in self.episodes:
            dst = copy.copy(src)
            dst.state, dst.rng = src.state.copy(), copy.deepcopy(src.rng)
            other.append(dst)
        return Native(other)

    def step(self, x, u, alive, k):
        from .wave10 import external as cg
        y, cost, done, trunc, bad = cg._advance(self.episodes, x, u, alive, k+1)
        require(not done.any(), "Native task ended before the study cutoff")
        return y, cost, bad | trunc | (alive & ~torch.isfinite(energy(y, True)))

    def select(self, other, choose):
        self.episodes = [p if take else z for p, z, take in
                         zip(self.episodes, other.episodes, choose.tolist(), strict=True)]


def _check_close(x, y, ok, text):
    require(torch.allclose(x[ok], y[ok], atol=1.e-8, rtol=2.e-10), text)


def continuation(sim, zero_sim, plus, minus, fee_plus, fee_minus, saving, valid,
                 k, horizon, limit):
    """Follow the two first-step outcomes with zero to the actual deadline.

    k is a zero-based decision index. The native successor is charged on the
    following step, already included in S and therefore omitted once from T.
    """
    require(0 <= k < horizon, "Bad continuation deadline")
    first, second = sim.fork(), zero_sim.fork()
    native = sim.native
    alive = valid.clone()
    charge = fee_plus-fee_minus
    T = torch.zeros_like(charge)
    A, Q = T.clone(), T.clone()
    zero = plus.new_zeros((len(plus), 8))
    failure = torch.where(alive, -1, k+1)
    alarm = alive & (torch.maximum(plus.square().mean(-1), minus.square().mean(-1)) > limit)
    for j in range(k+1, horizon):
        yp, cp, bp = first.step(plus, zero, alive, j)
        yz, cz, bz = second.step(minus, zero, alive, j)
        charge = charge+(cp-cz)
        if not native or j > k+1:
            p, z = (plus, minus) if native else (yp, yz)
            d = p-z
            T += cp-cz
            A += (2*z*d).sum(-1) if native else (2*z*d).mean(-1)
            Q += energy(d, native)
        bad = alive & (bp | bz | ~torch.isfinite(charge) | ~torch.isfinite(T)
                       | ~torch.isfinite(A) | ~torch.isfinite(Q))
        failure[bad] = j+1
        alive &= ~bad
        alarm |= alive & (torch.maximum(yp.square().mean(-1), yz.square().mean(-1)) > limit)
        plus, minus = yp.masked_fill(~alive[:, None], 0.), yz.masked_fill(~alive[:, None], 0.)
    _check_close(charge, T-saving, alive, "Window and native reward disagree")
    _check_close(T, A+Q, alive, "Broken signed tail")
    values = {name: value.masked_fill(~alive, torch.nan)
              for name, value in dict(S=saving, T=T, D=charge, A=A, Q=Q).items()}
    return dict(**values, branch_failure=failure, branch_alarm=alarm)


def _stack(rows):
    return {k: torch.stack([v[k] for v in rows], dim=1) for k in rows[0]}


def _first(flags):
    return torch.where(flags.any(1), flags.long().argmax(1)+1, -1)


def rollout(sim, initial, noise, observe, reader, checked, dates):
    """The unchecked controller has no access to the offline counterfactuals."""
    native = sim.native
    n, horizon, _ = noise.shape
    require(dates and sorted(set(dates)) == list(dates) and min(dates) > 0
            and max(dates) <= horizon, "Invalid origins")
    x = initial.clone()
    alive = torch.ones(n, device=x.device, dtype=torch.bool)
    zero = noise.new_zeros((n, 8))
    previous = zero
    records, pulses, replay = [], [], []
    limit = 100.*initial.square().mean(-1).clamp_min(1.)
    cumulative = initial.new_zeros(n)
    for k in range(horizon):
        y = observe(x)+noise[:, k]
        code = torch.zeros_like(alive, dtype=torch.long)
        latent = torch.zeros_like(alive)
        if reader is None:
            u = zero
        else:
            u, latent, bad_read = reader(k, y, previous)
            code[alive & ~_finite(y)] = 1
            code[alive & (code == 0) & bad_read] = 3
            code[alive & (code == 0) & ~_finite(u)] = 6
        attempt = alive & (code == 0)
        u = u.masked_fill(~attempt[:, None], 0.)
        audit = reader is not None and k+1 in dates
        other = sim.fork() if (checked or audit) else None
        plus, fee_plus, bp = sim.step(x, u, attempt, k)
        take = attempt.clone() if reader is not None else torch.zeros_like(alive)
        saving = torch.full_like(cumulative, torch.nan)
        x1, cost = plus, fee_plus
        bad = bp
        if other is not None:
            minus, fee_minus, bz = other.step(x, zero, attempt, k)
            saving, accept = local(plus, minus, u, native, k+1 == horizon)
            branch_ok = attempt & ~bp & ~bz & torch.isfinite(saving)
            if audit:
                pulses.append(continuation(sim, other, plus, minus, fee_plus, fee_minus,
                                           saving, branch_ok, k, horizon, limit))
            if checked:
                take = accept & branch_ok
                bad = attempt & ~branch_ok
                x1 = torch.where(take[:, None], plus, minus)
                cost = torch.where(take, fee_plus, fee_minus)
                if native:
                    sim.select(other, take)
        code[attempt & bad] = 7
        cumulative = cumulative+cost
        code[attempt & ~bad & ~torch.isfinite(cumulative)] = 8
        ok = attempt & (code == 0)
        take &= ok
        action = torch.where(take[:, None], u, zero)
        physical = alive & (bad | ~torch.isfinite(cumulative) | (x1.square().mean(-1) > limit))
        record = dict(sensor=y.masked_fill(~alive[:, None], torch.nan),
                      proposal=u.masked_fill(~attempt[:, None], torch.nan),
                      action=action.masked_fill(~ok[:, None], torch.nan),
                      cost=cost.masked_fill(~ok, torch.nan),
                      pre=energy(x, native).masked_fill(~alive, torch.nan),
                      post=energy(x1, native).masked_fill(~ok, torch.nan),
                      effort=price(action, native).masked_fill(~ok, torch.nan),
                      local=saving.masked_fill(~ok, torch.nan), take=take,
                      available=ok, physical=physical, latent=latent & alive, module=code)
        records.append(record)
        if native:
            replay.append(x1[0].clone())
        previous = action.masked_fill(~ok[:, None], 0.)
        x = x1.masked_fill(~ok[:, None], 0.)
        alive = ok
    result = _stack(records)
    result["first_bad"] = _first(~result["available"])
    result["first_physical"] = _first(result["physical"])
    result["first_latent"] = _first(result["latent"])
    if pulses:
        result.update(_stack(pulses))
    if native:
        result["sample"] = torch.stack(replay)
    return result


@contextmanager
def _external_paths():
    """Read the earlier external study in its original separate namespace."""
    old_root, old_data = cm.ROOT, cm.DATA
    try:
        cm.ROOT = Path(os.getenv("RISK_CG_OUTPUT", str(old_root.parent/"wave10_cg_blocks")))
        cm.DATA = Path(os.getenv("RISK_CG_DATA", str(old_data.parent/"wave10_cg_blocks")))
        yield
    finally:
        cm.ROOT, cm.DATA = old_root, old_data


def _noise(c, d, std):
    start, n = c["offset"], c["n"]
    g = torch.Generator().manual_seed(c["noise"])
    # Slice once from the full assigned bank, including the unused final frame.
    return (std*torch.randn(c["total"], c["horizon"]+1, d, generator=g))[start:start+n].clone()


def internal_inputs(c, device):
    from .wave10.teaching import layout
    from pde_wm.envs.spectral_control_envs import build_env
    pde = build_env("ks1d_burnin")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(c["initial"])
        raw = pde.sample_initial_state(c["total"], torch.device("cpu"))
    zero = torch.zeros(c["total"], 8)
    x = raw.clone()
    for _ in range(40):
        x = pde.step(x, zero)
    start = c["offset"]
    x = x[start:start+c["n"], 0].double().contiguous()
    require(_finite(x).all(), "Invalid KS burn-in")
    sensors = layout(dict(spatial_dim=1, spatial_shape=[128], num_sensors=8))
    noise = _noise(c, 8, .02)
    bank = dict(raw=raw, initial=x, sites=sensors, noise=noise)
    idx = sensors.to(device)
    desc = dict(size=pde.n_grid, burnin=40, period=pde.dt*pde.substeps, substeps=pde.substeps,
                dt=pde.dt, mu=pde.mu, precision="f32 burn-in and readout, f64 rollout",
                static_force=cm.tensor_id(pde.mu*pde.static_forcing_cos),
                actuators=cm.tensor_id(pde.actuator_basis))
    def observe(value):
        return value.float().index_select(-1, idx)
    return Internal(pde.double().to(device)), bank, observe, desc


def external_inputs(c):
    from .wave10 import external as cg
    ids, _, obs = cg._seeds("cg_ks", c["initial"], "test", c["total"])
    require(obs == c["noise"] and int(ids.max()) < 2**32, "Wrong native noise stream")
    seeds = ids[c["offset"]:c["offset"]+c["n"]].clone()
    sim, x = cg._initial("cg_ks", seeds)
    first = sim[0]
    C = torch.from_numpy(first.C.copy())
    require(all(r.n_steps == 500 and r.integration_time == .005 and r.sample_time == .5
                and r.process_noise_cov == 0. and r.sensor_noise_cov == .25
                and torch.equal(C, torch.from_numpy(r.C)) for r in sim), "Native dynamics changed")
    noise = _noise(c, 10, cg.NOISE_STD)
    bank = dict(reset_seeds=seeds, initial=x, noise=noise, C=C)
    desc = dict(version=cg.VERSION, period=first.sample_time, dt=first.integration_time,
                substeps=int(first.sample_time//first.integration_time), n_steps=first.n_steps,
                process_noise=0., sensor_sd=cg.NOISE_STD,
                actuators=cm.tensor_id(torch.from_numpy(first.control_sup)),
                precision="native float64 solver, float32 policy")
    def observe(value):
        return value.float() @ C.float().T
    return Native(sim), bank, observe, desc


def _internal_models(c, device):
    from .wave10 import observer, fir
    ds, seed = c["ds"], c["label"]
    pack = cm.load(cm.base("ks", ds)/"anchor.pt")
    info = pack["info"]
    original = cm.dataset("ks", ds)
    require(cm.ident(cm.hashes(pack["anchor"])) == pack["id"] and
            info["dataset_seed"] == ds and cm.sha(original) == info["dataset_sha256"],
            "Internal training input or anchor mismatch")
    meta = info["meta"]
    require(meta["env"] == "ks1d_burnin" and meta["burnin_steps"] == 40 and
            meta["num_sensors"] == 8 and meta["noise_std"] == .02, "Wrong KS settings")
    readers = {}
    proof = dict(anchor=pack["id"], dataset=info["dataset_sha256"])
    for method in PROPOSALS:
        restore = fir.restore_observer if method == "fir" else observer.restore_observer
        net, old = restore("ks", ds, seed, method, "extended", device=device)
        require(old["anchor_id"] == pack["id"] and old["objective"] == method and
                old["seed"] == (42 if method == "fir" else seed) and old["ds"] == ds
                and old["coverage"] == "extended" and old["sensors"] == "default"
                and old["state_id"] == cm.ident(cm.hashes(net.state_dict())),
                "Wrong KS controller")
        readers[method] = net
        proof[method] = dict(state=old["state_id"], stream=old["stream_id"])

    def make_reader(method):
        causal = observer.Causal(readers[method])
        def read(k, y, previous):
            estimate, direction = causal.update(k, y, torch.ones_like(y), previous)
            tracked = torch.cat((estimate, causal.memory[0]), -1)
            latent = ~_finite(tracked) | (tracked.abs() > 100).any(-1)
            return -.5*direction.clamp(-1.2, 1.2), latent, ~_finite(tracked) | ~_finite(direction)
        return read
    return make_reader, proof


def _external_models(c):
    from . import wave10_cg_veto as prior
    from .wave10 import external_candidate as fit
    ds = c["ds"]
    require(prior.prior.BLOCKS[c["fit"]] == (ds, c["label"]), "Wrong ControlGym block")
    pack = prior.prior.checked_pack("cg_ks", ds)
    w, h = fit.maps(pack["anchor"]["b_lin"])
    earlier = prior.earlier()
    proof = dict(anchor=pack["id"], dataset=pack["info"]["dataset_sha256"],
                 stream=cm.ident(pack["info"]["train"]))
    def make_reader(method):
        task = earlier["cg_ks", ds, method]
        pol = prior.load_proposer(pack, w, h, task, method)
        identity = prior.fitted(pol, pack, w, h)
        require(proof.setdefault(method, identity) == identity, "Changed native policy")
        def read(k, y, previous):
            u, post, _, aux, plan = pol.step(k, y, torch.ones_like(y), previous)
            require(plan is None, "Unexpected planning branch")
            latent = ~_finite(post) | (post.abs() > 100).any(-1)
            return u, latent, ~_finite(post) | ~aux["covariance_finite"]
        return read
    return make_reader, proof


def _replay_native(seed, trace):
    from .wave10 import external as cg
    episodes, x = cg._initial("cg_ks", [int(seed)])
    alive = torch.ones(1, dtype=torch.bool)
    for k, u in enumerate(trace["action"][0]):
        if not trace["available"][0, k]:
            break
        x, fee, _, trunc, bad = cg._advance(episodes, x, u[None], alive, k+1)
        require(not (bad | trunc).any() and torch.equal(x[0], trace["sample"][k])
                and float(fee[0]) == float(trace["cost"][0, k]),
                "Independent native command replay failed")
    return int(trace["available"][0].sum())


def fingerprints(x):
    return {k: [cm.tensor_id(t.to(dt)) for t in x] for k, dt in
            (("f32", torch.float32), ("f64", torch.float64))}


def history(c, bank):
    """Scope is the three source fits and their parent splits. No blindness claim."""
    ids = fingerprints(bank["initial"])
    retained = {}
    for j in range(3):
        env = c["env"]
        ds = 416701+257*j if env == "cg_ks" else 871211+151*j
        data = cm.load(cm.dataset(env, ds))
        for split in ("train_100", "val_id", "test_id"):
            old = data[split]
            x = old["initial"] if env == "cg_ks" else old["u"][:, 0].flatten(1)
            previous = fingerprints(x)
            common = {p: [i for i, v in enumerate(ids[p]) if v in set(previous[p])]
                      for p in ids}
            if env == "cg_ks":
                require(not set(old["reset_seeds"].tolist()).intersection(bank["reset_seeds"].tolist())
                        and old["obs_seed"] != c["noise"], "Reused native seed")
            if any(common.values()):
                retained[f"{ds}_{split}"] = common
    return dict(fields=ids, overlaps=retained, source_blocks=3)


def _tail_mean(x):
    if not x.numel() or not torch.isfinite(x).all():
        return None
    x = x.sort().values
    m = len(x)/10
    low = int(m)
    return float((x[:low].sum()+(m-low)*x[low])/m)


def check(trace, dates, native, checked):
    ok = trace["available"]
    require(ok.ndim == 2 and ok.shape == trace["cost"].shape, "Malformed time axis")
    require(not ((~ok[:, :-1]) & ok[:, 1:]).any(), "A failed path resumed")
    require(torch.equal(_first(~ok), trace["first_bad"]) and
            torch.equal(_first(trace["module"] != 0), trace["first_bad"]),
            "Wrong first failure time")
    require((trace["action"][ok].abs() <= .600001).all(), "Escaped command box")
    _check_close(trace["cost"], trace["pre" if native else "post"]+trace["effort"], ok,
                 "Incorrect charge clock")
    _check_close(trace["post"][:, :-1], trace["pre"][:, 1:], ok[:, 1:], "Timestamp mismatch")
    _check_close(trace["effort"], price(trace["action"], native), ok, "Repeated action price")
    chosen = trace["take"]
    require(not (chosen & ~ok).any(), "Action on failed state")
    commands = torch.where(chosen[..., None], trace["proposal"], 0.)
    require(torch.equal(commands[ok], trace["action"][ok]), "Changed action after checking")
    if checked:
        require(torch.isfinite(trace["local"][ok]).all()
                and (trace["local"][chosen] > 0).all(), "Checked a non-saving pulse")
        if native:
            require(not chosen[:, -1].any(), "Last native check used a field beyond H")
    if dates:
        good = trace["branch_failure"] < 0
        require(good.shape == (len(ok), len(dates)), "Missing branch labels")
        require(all(torch.equal(torch.isfinite(trace[k]), good) for k in ("S", "T", "D", "A", "Q")),
                "Missing or unmarked label failure")
        _check_close(trace["T"]-trace["S"], trace["D"], good, "Bad net label")
        _check_close(trace["A"]+trace["Q"], trace["T"], good, "Tail reconstruction failed")
        _check_close(trace["S"], trace["local"][:, [d-1 for d in dates]], good,
                     "Wrong local savings date")
        for i, d in enumerate(dates):
            if d+int(native) >= ok.shape[1]:
                require((trace["T"][good[:, i], i] == 0).all(), "Tail after scoring deadline")


def endpoint(trace, zero, checked, horizon):
    """The actual prefix of this controller, with no artificial early correction."""
    require(0 < horizon <= trace["cost"].shape[1], "Unsupported endpoint")
    valid = (trace["available"][:, :horizon] & zero["available"][:, :horizon]).all(-1)
    cost = trace["cost"][:, :horizon].sum(-1)
    reference = zero["cost"][:, :horizon].sum(-1)
    loss = cost-reference
    gain = -100*loss/reference
    valid &= torch.isfinite(gain) & torch.isfinite(loss) & (reference > 0)
    good_action = trace["action"][:, :horizon].abs().sum(-1) > 0
    alarm = (trace["latent"][:, :horizon] | trace["physical"][:, :horizon]
             | zero["physical"][:, :horizon]).any(-1)
    lost = valid & (loss > 0)
    summary = dict(starts=len(loss), invalid=int((~valid).sum()), alarms=int(alarm.sum()),
                   losses=int(lost.sum()), adverse=int((lost | ~valid).sum()),
                   gain=None, worst_tenth=None, effort=None, nonzero=None, accepted=None,
                   reversals=None, inactive=None, mean_loss=None)
    if valid.all():
        summary.update(gain=float(gain.mean()), worst_tenth=_tail_mean(gain),
                       mean_loss=float(loss.mean()),
                       effort=float(trace["effort"][:, :horizon].sum(-1).mean()),
                       nonzero=float(good_action.double().mean()),
                       inactive=int((~good_action.any(-1)).sum()),
                       accepted=float(trace["take"][:, :horizon].double().mean()))
    if checked and horizon == trace["cost"].shape[1]:
        # Every executed nonzero command passed a strictly positive local test.
        summary["reversals"] = int((lost & good_action.any(-1)).sum())
    return summary


def run_panel(c, sim, bank, observe, reader):
    """All arms share one input bank. No shared controller memory across histories."""
    device = "cpu" if sim.native else sim.pde.actuator_basis.device
    x = bank["initial"].to(device)
    noise = bank["noise"][:, :c["horizon"]].to(device)
    result = {}
    reports = {}
    for arm in ARMS:
        start = time.perf_counter()
        name = arm.split("_")[0]
        checked = arm.endswith("_checked")
        policy = None if name == "zero" else reader(name)
        track = rollout(sim.fork(), x, noise, observe, policy, checked, c["periods"])
        track = {k: value.cpu() for k, value in track.items()}
        check(track, c["periods"] if policy is not None else [], sim.native, checked)
        if arm == "zero":
            zero = track
        else:
            require(torch.equal(zero["sensor"][:, 0], track["sensor"][:, 0]),
                    "Unpaired first observation")
        report = dict(seconds=time.perf_counter()-start,
                      horizons={str(h): endpoint(track, zero, checked, h)
                                for h in ENDS if h <= c["horizon"]})
        if policy is not None:
            valid = track["branch_failure"] < 0
            report.update(branch_invalid=int((~valid).sum()), branch_alarms=int(track["branch_alarm"].sum()),
                          branch_losses=int(((track["D"] > 0) & valid).sum()),
                          local_reversals=int(((track["S"] > 0) & (track["D"] > 0) & valid).sum()))
        if sim.native:
            report["replayed"] = _replay_native(bank["reset_seeds"][0], track)
        reports[arm] = report
        result.update({f"{arm}.{key}": v for key, v in track.items()})
        print(c["env"], arm, "seconds", round(time.perf_counter()-start, 2), flush=True)
    return result, reports


@torch.no_grad()
def execute(c, device="cuda"):
    require(c in config(c["group"]), "Unregistered KS assignment")
    native = c["env"] == "cg_ks"
    if native:
        with _external_paths():
            sim, bank, observe, solver = external_inputs(c)
            reader, proof = _external_models(c)
            ancestry = history(c, bank)
            result, reports = run_panel(c, sim, bank, observe, reader)
    else:
        sim, bank, observe, solver = internal_inputs(c, device)
        reader, proof = _internal_models(c, device)
        ancestry = history(c, bank)
        result, reports = run_panel(c, sim, bank, observe, reader)
    result.update(initial=bank["initial"], noise=bank["noise"],
                  start_index=torch.arange(c["offset"], c["offset"]+c["n"]))
    if native:
        result["reset_seeds"] = bank["reset_seeds"]
    summary = dict(stage="ks", env=c["env"], role=c["role"], fit=c["fit"],
                   clock=c["clock"], periods=c["periods"], horizon=c["horizon"],
                   backend="cpu" if native else str(device), solver=solver, arms=reports,
                   inputs=cm.hashes(bank), weights=proof, history=ancestry, config_id=cm.ident(c),
                   code=cm.sha(Path(__file__)), output=cm.ident(cm.hashes(result)))
    return result, summary
