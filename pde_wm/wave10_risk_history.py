"""Matched sensor-only MPC and DMDc-KF-LQR under the Wave-10 risk clocks.

Every controller has its own reached fields, estimates and shifted warm starts.
Only the prescribed sensor rows and the previous executed commands enter the
controllers. All gains and quadratic objectives can be prepared before testing.
"""
from __future__ import annotations

import math
import time

import torch

from pde_wm.models.route_b_ph_wm import NeuralKalmanBeliefFilter
from pde_wm.wave10 import common, continuation_filter as continuation, filters, observer
from pde_wm.wave10_risk_panels import Panel
from pde_wm.wave10_risk_planning import LQPlan
from pde_wm import wave10_risk_control as control


ARMS = ("linear_mpc", "linear_fixed_mpc", "linear_reg_mpc", "contrast_mpc", "state_mpc",
        "kf_history_anchor_mpc", "kf_history_mpc", "dmdc_kf_lqr")
WINDOW = 6
CAP = .3
EXTRA = .05


def config(group):
    if group not in ("histtrial", "history"):
        raise ValueError(group)
    match = "planningtrial" if group == "histtrial" else "planning"
    keys = ("env", "n", "horizon", "fit", "scheme", "variant", "initial", "noise", "random")
    return [dict(stage="history", proposal="history", arms=list(ARMS), window=WINDOW, steps=20,
                 lr=.15, limit=CAP, extra_weight=EXTRA, **{k: c[k] for k in keys})
            for c in control.config(match)]


def _require(value, message):
    if not value:
        raise ValueError(message)


def _finite(**items):
    for name, x in items.items():
        if torch.is_tensor(x) and not torch.isfinite(x).all():
            raise FloatingPointError(f"Nonfinite coefficient {name}")


def _anchor_gains(anchor, horizon):
    """Complete masks make the covariance update independent of each observation.

    Run the original float32 Joseph update once per period on the CPU. The fixed
    gain still uses the original 200 double-precision design iterations.
    """
    c = anchor["c_site"]
    features = NeuralKalmanBeliefFilter(c.shape[0], c.shape[1], anchor["b_lin"].shape[1],
                                        pod_anchored=True)
    features.set_linear_anchor(anchor)
    a, eye = features.a_lin, features.eye_lat
    p = features.p0_cov[None]
    y, prior = c.new_zeros((1, c.shape[0])), c.new_zeros((1, c.shape[1]))
    gains = []
    for t in range(horizon):
        if t:
            p = a @ p @ a.T + features.q_cov
            p = .5*(p+p.transpose(1, 2))
        gain, p, *_ = filters.kalman(prior, p, y, torch.ones_like(y), c, features.r_obs_cov, eye)
        gains.append(gain[0])
    table = torch.stack(gains)
    _finite(adaptive=table, fixed=features.k_fixed, final_covariance=p)
    return table, features.k_fixed


def _classical_tables(spec, horizon):
    """Wave-9 DMDc drift filter and six-stage affine LQR, shortened near the end."""
    a, b, c, f = (spec[k] for k in ("A", "B", "C", "f"))
    _require(a.dtype == torch.float64 and b.shape == (len(a), 8), "Unexpected DMDc state or control")
    p = spec["prior"]
    observation = torch.diag(spec["var"])
    gains = []
    for t in range(horizon):
        if t:
            p = a @ p @ a.T + spec["W"]
        pc = p @ c.T
        k = torch.linalg.solve(c @ pc + observation, pc.T).T
        p = p - k @ c @ p
        gains.append(k)
    q = .5*torch.eye(len(a), dtype=a.dtype)
    q[spec["d0"]:, spec["d0"]:] = 0.
    r = (.01/8)*torch.eye(8, dtype=a.dtype)
    cost = torch.zeros_like(q)
    value = torch.zeros_like(f)
    policy, bias = [], []
    for _ in range(WINDOW):
        weight = cost+q
        left = torch.linalg.solve(r+b.T@weight@b, b.T)
        k = left@weight@a
        linear = value+f@weight
        policy.append(k)
        bias.append(linear@left.T)
        value = linear@(a-b@k)
        cost = a.T@weight@(a-b@k)
    if not (torch.allclose(policy[-1], spec["K0"], atol=1.e-10, rtol=1.e-9)
            and torch.allclose(bias[-1], spec["bias0"], atol=1.e-10, rtol=1.e-9)):
        raise ValueError("Cached six-step DMDc policy disagrees with the reconstruction")
    result = dict(gain=torch.stack(gains), policy=torch.stack(policy), bias=torch.stack(bias))
    _finite(**result, final_covariance=p)
    return result


def _update(t, y, previous, last, matrices):
    """Sparse readings and the actually paid preceding command only."""
    a, b, f, c, initial, k = matrices
    if t == 0:
        prior = initial.expand(len(y), -1)
    else:
        prior = last @ a.T + previous.to(a.dtype) @ b.T + f
    return prior + (y.to(a.dtype) - prior @ c.T) @ (k if k.ndim == 2 else k[t]).T


def _physical_model(net):
    """Undo continuation_filter's standardization before charging POD energy."""
    s = net.spread.double()
    center = net.center.double()
    _require(bool((s > 0).all()), "Zero continuation scale")
    a = s[:, None] * net.A.double().T / s[None]
    b = s[:, None] * net.B.double().T
    f = center + s*net.b.double() - a@center
    _finite(a=a, b=b, f=f)
    return a, b, f


def _continuation(p, anchor_id):
    """Use the original training-only labels. No checkpoint creation or mutation."""
    start = time.perf_counter()
    data, readout, _, stream, source, noise = observer.labels(p.env, p.fit[0], "extended", "default")
    _require(source == anchor_id and all(p.ids[k]["stream_id"] == stream for k in ("contrast", "state")),
             "History and C/S training streams must match")
    loaded = time.perf_counter()
    net, stats = continuation.fit(data, readout, noise, "kf_state")
    elapsed = time.perf_counter()-loaded
    net.eval().requires_grad_(False)
    state = common.ident(common.hashes(net.state_dict()))
    return net, dict(**stats, objective="kf_state", stream_id=stream, state_id=state,
                     anchor_id=source, shards=8, load_seconds=loaded-start, fit_seconds=elapsed)


class AdamMPC:
    """Last-iterate projected Adam on the exact affine quadratic, with a shifted warm start.

    Reuse the condensed matrices of LQPlan. Its sum objective is divided by
    window length for the historical optimizer. The additional regularizer
    applies only to selection. No extra physical calls are made.
    """
    def __init__(self, plan, steps=20, lr=.15, extra=0.):
        _require(plan.adim == 8 and not plan.scheduled and plan.timing == "post" and
                 plan.limit == CAP and plan.horizon >= WINDOW and steps >= 1 and lr > 0 and extra >= 0,
                 "Unsupported history MPC design")
        self.steps = steps
        self.lr = lr
        self.table = {}
        for length in range(1, WINDOW+1):
            d, e, h, *_ = plan._condense(length, length, False, "zero")
            if extra:
                h = h.clone()
                h.diagonal().add_(extra/plan.adim)
            self.table[length] = d, e, h

    def solve(self, z, length, warm=None):
        """Return a feasible plan and sum-cost diagnostics for each independent start."""
        d, e, h = self.table[length]
        z = z.double()
        x = torch.cat((z, torch.ones_like(z[:, :1])), dim=1)
        base = (x*(x@d)).sum(-1)
        linear = x@e
        a = torch.zeros_like(linear) if warm is None else warm[:, :length].double().reshape_as(linear)
        m, v = torch.zeros_like(a), torch.zeros_like(a)
        initial_ok = torch.isfinite(base) & torch.isfinite(linear).all(-1) & torch.isfinite(a).all(-1)
        first = torch.where(initial_ok, -1, 0)
        a = a.clamp(-CAP, CAP)
        warm_delta = (a * (a@h + 2*linear)).sum(-1)
        for j in range(self.steps):
            grad = (2./length)*(a@h+linear)
            m.mul_(.9).add_(grad, alpha=1.-.9)
            v.mul_(.999).addcmul_(grad, grad, value=1.-.999)
            rate = self.lr
            if self.steps > 6 and j >= self.steps//2:
                rate *= 1.-.7*(j-self.steps//2)/(self.steps-self.steps//2)
            size = rate*math.sqrt(1.-.999**(j+1))/(1.-.9**(j+1))
            candidate = a-size*m/(v.sqrt()+1.e-8)
            finite = torch.isfinite(candidate).all(-1) & torch.isfinite(v).all(-1)
            first = torch.where((first < 0) & ~finite, j+1, first)
            a = candidate.clamp(-CAP, CAP)
        value = a@h
        delta = (a*(value+2*linear)).sum(-1)
        g = 2*(value+linear)
        residual = (a-(a-g).clamp(-CAP, CAP)).abs().amax(-1)
        gap = (g*(a + CAP*g.sign())).sum(-1)
        ok = torch.isfinite(torch.stack((base+delta, delta, warm_delta, gap, residual))).all(0)
        first = torch.where((first < 0) & ~ok, self.steps+1, first)
        bad = first >= 0
        plan = torch.where(bad[:, None], 0., a).view(len(a), length, 8)
        info = dict(predicted_gain=-delta, warm_gain=warm_delta-delta, residual=residual,
                    gap=gap, bad_iter=first, solve_bad=bad)
        return plan, info


def _prepare(p, c, device):
    path = common.base(p.env, p.fit[0])/"anchor.pt"
    pack = common.load(path)
    info, data = pack["info"], pack["dmdc"]
    _require(info["env"] == p.env and info["dataset_seed"] == p.fit[0] and
             common.ident(common.hashes(p.anchor)) == pack["id"] == common.ident(common.hashes(pack["anchor"]))
             and common.hashes(data) == info["dmdc"] and info["train"], "Mismatched identification cache")
    _require(info["pod_seed"] == 20301 and info["classical_seed"] == 20302 and
             data["d0"] == 48 and data["d"] == 52 and data["m_sens"] == len(p.sites),
             "Unexpected linear model design")
    anchor = p.anchor
    _finite(**data)
    _finite(**anchor)
    clock = time.perf_counter()
    adaptive, fixed = _anchor_gains(anchor, p.h)
    dmdc = _classical_tables(data, p.h)
    filter_seconds = time.perf_counter()-clock
    net, fit = _continuation(p, pack["id"])
    short = LQPlan.from_anchor(anchor, p.env, horizon=WINDOW, device=device)
    long = LQPlan(*_physical_model(net), horizon=WINDOW, device=device)
    planners = {k: AdamMPC(model, c["steps"], c["lr"], extra) for k, model, extra in
                [("anchor", short, 0.), ("regularized", short, c["extra_weight"]), ("continuation", long, 0.)]}
    net.to(device)
    readers = dict(contrast_mpc=p.readers["contrast"], state_mpc=p.readers["state"],
                   kf_history_mpc=observer.Causal(net), kf_history_anchor_mpc=observer.Causal(net))
    a = tuple(anchor[k].to(device) for k in ("a_lin", "b_lin", "f_lin", "c_site", "mu0_prior"))
    d = tuple(data[k].to(device) for k in ("A", "B", "f", "C", "init_mean"))
    adaptive = (*a, adaptive.to(device))
    tables = dict(linear_mpc=adaptive, linear_fixed_mpc=(*a, fixed.to(device)), linear_reg_mpc=adaptive,
                  dmdc_kf_lqr=(*d, dmdc["gain"].to(device)))
    fixed = (dmdc["policy"].to(device), dmdc["bias"].to(device))
    metadata = dict(anchor_id=pack["id"], classical_id=common.ident(info["dmdc"]),
                    train_id=common.ident(info["train"]), cache_sha256=common.sha(path),
                    filter_seconds=filter_seconds, gain_ids=common.hashes(dict(
                        adaptive=tables["linear_mpc"][-1], fixed=tables["linear_fixed_mpc"][-1], **dmdc)),
                    continuation=fit, models=dict(short=short.diagnostics, continuation=long.diagnostics))
    return readers, tables, planners, fixed, metadata


def _decide(bundle, name, t, y, previous, state, warm, length):
    readers, tables, planners, fixed = bundle
    if name in readers:
        reader = readers[name]
        z, direction = reader.update(t, y, torch.ones_like(y), previous.float())
        # Existing continuation_filter.Causal exposes standardized coordinates.
        # Both history arms charge the original physical POD coordinates.
        memory = reader.memory[0]
        if name.startswith("kf_history"):
            z = z*reader.observer.spread + reader.observer.center
        monitor = torch.cat((z, direction, memory), -1)
    else:
        z = _update(t, y, previous, state, tables[name])
        monitor = z
    largest = monitor.abs().amax(-1)
    invalid = ~torch.isfinite(largest) | ~torch.isfinite(y).all(-1)
    threshold = invalid | (largest > 100.)
    if name == "dmdc_kf_lqr":
        gains, bias = fixed
        raw = -(z @ gains[length-1].T + bias[length-1])
        u = raw.clamp(-CAP, CAP)
        failed = ~torch.isfinite(raw).all(-1)
        na = raw.new_full((len(y),), torch.nan)
        facts = dict(predicted_gain=na, warm_gain=na, residual=na, gap=na, solve_bad=failed,
                     bad_iter=torch.where(failed, 0, -1))
        shifted = None
    else:
        model = {"linear_reg_mpc": "regularized", "kf_history_mpc": "continuation"}.get(name, "anchor")
        plan, facts = planners[model].solve(z, length, warm)
        u = plan[:, 0]
        shifted = torch.cat((plan[:, 1:], torch.zeros_like(plan[:, :1])), dim=1)
    bad = invalid | facts["solve_bad"]
    if shifted is not None:
        shifted = torch.where(bad[:, None, None], 0., shifted)
    u = torch.where(bad[:, None], 0., u)
    facts.update(latent=threshold, monitor_max=largest, estimate_bad=invalid, bad=bad)
    return u, z, shifted, facts


@torch.no_grad()
def execute(c, device="cuda"):
    """Matched physical loop. No controller receives the field or the external drive."""
    _require(c["stage"] == "history" and c["variant"] == "base" and c["scheme"] == "low"
             and c["env"] in ("turb", "jets") and tuple(c["arms"]) == ARMS
             and c["window"] == WINDOW and c["limit"] == CAP and c["extra_weight"] == EXTRA
             and c["steps"] == 20 and c["lr"] == .15 and 1 <= c["horizon"] <= continuation.LIMIT,
             "Unexpected history comparison")
    tic = time.perf_counter()
    p = Panel(c, device)
    names = c["arms"]
    b, n, h = len(names), p.n, p.h
    timings = control.Timings(device)
    if timings.gpu:
        torch.cuda.synchronize()
    load_seconds = time.perf_counter()-tic
    tic = time.perf_counter()
    *bundle, evidence = _prepare(p, c, device)
    if timings.gpu:
        torch.cuda.synchronize()
    preparation = time.perf_counter()-tic
    previous = p.initial.new_zeros(b, n, 8)
    w = p.init.repeat(b+1, 1, 1)
    threshold = 100*p.initial.clamp_min(1.)
    states, warm = [None]*b, [None]*b
    logs = []
    tic = time.perf_counter()
    for t in range(h):
        length = min(WINDOW, h-t)
        start = timings.mark()
        field = p.op.physical(w[n:])[:, ::p.g//64, ::p.g//64].float()
        y = (field[:, p.sites[:, 0], p.sites[:, 1]].reshape(b, n, -1) + p.noise[t])
        timings.done("observe", start)
        actions, details = [], []
        for j, name in enumerate(names):
            start = timings.mark()
            u, states[j], warm[j], facts = _decide(
                bundle, name, t, y[j], previous[j], states[j], warm[j], length)
            actions.append(u)
            details.append(facts)
            timings.done(name, start)
        start = timings.mark()
        action = previous = torch.stack(actions)
        force = p.force[t].repeat(b+1, 1, 1)
        force[n:] += p.force_action(action)
        w = p.advance(w, force)
        energy = p.op.energy(w)[0].reshape(b+1, n)
        zero, energy = energy[0], energy[1:]
        fee = .01*action.square().mean(-1)
        row = {k: torch.stack([r[k] for r in details]) for k in details[0]}
        row["bad"] |= ~torch.isfinite(energy+fee)
        row.update(cost=energy+fee, energy=energy, zero=zero, fee=fee, action=action, y=y,
                   physical=(energy > threshold) | ~torch.isfinite(energy),
                   reference=(zero > threshold) | ~torch.isfinite(zero))
        logs.append(row)
        timings.done("advance", start)
        if (t+1) % 10 == 0 or t+1 == h:
            if timings.gpu:
                torch.cuda.synchronize()
            print("history", t+1, "seconds", round(time.perf_counter()-tic, 3), flush=True)
    raw = {k: torch.stack([row[k] for row in logs]).cpu() for k in logs[0]}
    raw.update(initial=p.initial.cpu(), elapsed=timings.report(), length=torch.arange(h, 0, -1).clamp_max(WINDOW),
               executed=raw["action"], proposal=raw["action"], code=torch.full((h,b,n), -1, dtype=torch.long),
               bounds=torch.full((h,b,n,5), torch.nan, dtype=torch.float64))
    elapsed = time.perf_counter()-tic
    results = audit(c, raw)
    optimizer = dict(window=WINDOW, steps=c["steps"], lr=c["lr"], limit=CAP, extra_weight=EXTRA,
                     planning="condensed_projected_adam", gradients_per_mpc_arm=h*n*c["steps"],
                     decisions_per_arm=h*n, new_training="kf_state_only")
    info = dict(**p.info, arms=names, estimates=evidence, extra_true=[], optimizer=optimizer,
                load_seconds=load_seconds, preparation_seconds=preparation, loop_seconds=elapsed,
                period_steps=h*n*(b+1), results=results)
    return raw, info


def audit(c, raw):
    result = control.audit(c, raw)
    length = torch.arange(c["horizon"], 0, -1).clamp_max(WINDOW)
    _require(torch.equal(raw["length"], length), "Invalid terminal clock")
    _require(torch.equal(raw["bad"], raw["estimate_bad"] | raw["solve_bad"] | ~torch.isfinite(raw["cost"])),
             "Missing numerical failures")
    _require(torch.equal(raw["latent"], raw["estimate_bad"] | (raw["monitor_max"] > 100.)),
             "Wrong latent alarm")
    _require(torch.equal(raw["solve_bad"], raw["bad_iter"].ge(0)), "Missing failed optimizer iteration")
    _require(not raw["action"][raw["estimate_bad"] | raw["solve_bad"]].any(), "Expected a zero fallback")
    for j, name in enumerate(c["arms"]):
        if name == "dmdc_kf_lqr":
            continue
        valid = ~raw["bad"][:, j]
        for metric in ("gap", "residual", "warm_gain", "predicted_gain"):
            value = raw[metric][:, j]
            _require(torch.isfinite(value[valid]).all(), f"Unreported failure {name} {metric}")
            result[name]["mean_"+metric] = float(value.mean()) if valid.all() else None
    return result


def check_pair(history, planning):
    """Compare released panels. Use local untreated costs even if long FFT runs drift."""
    x, a = history
    y, b = planning
    for key in ("fit", "solver", "hashes", "weights", "source"):
        _require(a[key] == b[key], "Changed paired input or fit "+key)
    _require(torch.equal(x["initial"], y["initial"]) and x["zero"].shape == y["zero"].shape,
             "Changed initial energy or clock")
    _require(torch.equal(x["y"][0, 0], y["y"][0, 0]), "Changed first sensor frame")
    delta = (x["zero"]-y["zero"]).abs()
    mismatch = ~torch.isfinite(delta) | (delta > 1.e-9 + 2.e-10*y["zero"].abs())
    first = control.first_time(mismatch)
    return dict(first_zero_difference=torch.where(first <= len(delta), first, -1).tolist(),
                max_zero_difference=float(delta.max()) if torch.isfinite(delta).all() else None)
