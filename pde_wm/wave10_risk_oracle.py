"""Privileged true-model controls for the Wave-10 development panels.

One independent state per arm and start. Menu and optimizer jobs pair on the
same input bank, each with local untreated and full-field feedback references.
No observer updates, training, or ground-truth labels enter the policies.
"""
from __future__ import annotations

import time

import torch

from pde_wm.wave10_risk_panels import ENDS, SCALES, Panel
from pde_wm.wave10_risk_planning import optimize_true


def config(group):
    """Separate jobs for the two forecast costs. The roster is development only."""
    sizes = {"otrial": (16, 20, 0), "oracle": (8, 500, 1)}
    if group not in sizes:
        raise ValueError(group)
    n, h, role = sizes[group]
    jobs = []
    for suite in ("opt", "menu"):
        for j, env in enumerate(("turb", "jets")):
            ds = 372251041 + role * 5003 + j * 1000003
            c = dict(stage="oracle", suite=suite, env=env, n=n, horizon=h, scheme="low",
                     initial=ds, noise=ds+20000023, fit=0, variant="base", proposal="oracle",
                     window=2)
            if suite == "opt":
                c.update(steps=4, lr=.1)
            jobs.append(c)
    return jobs


def arms(c):
    m = c["window"]
    if c["suite"] == "menu":
        names = ("menu1", f"menu{m}_zero", f"menu{m}_feedback")
    elif c["suite"] == "opt":
        names = (f"pulse{m}", f"joint{m}")
    else:
        raise ValueError("Unknown oracle suite")
    return ("zero", "feedback", *names)


def budget(c):
    """Actual forward integrations, including replays. No conversion of VJPs into forwards."""
    h, n, m = c["horizon"], c["n"], c["window"]
    length = sum(min(m, h-t) for t in range(h))
    menu = c["suite"] == "menu"
    by_arm = {}
    for j, name in enumerate(arms(c)):
        calls = 0 if j < 2 else len(SCALES) if menu else c["steps"]+1
        duration = h if name == "menu1" else length
        forward = calls*n*duration
        # Menu execution reuses one of the five first successors.
        replay = n*h if j < 2 or not menu else 0
        by_arm[name] = dict(objectives=calls*n*h, adjoints=0 if menu else calls*n*h,
                            forecast_periods=forward, gradient_periods=0 if menu else forward,
                            separate_execution_periods=replay, paid_periods=n*h,
                            extra_periods=forward+replay-n*h, forward_periods=forward+replay)
    return dict(by_arm=by_arm, period_steps=sum(b["forward_periods"] for b in by_arm.values()),
                gradient_steps=sum(b["gradient_periods"] for b in by_arm.values()))


def _fee(u):
    return .01*u.square().mean(-1)


def _feedback(p, w):
    """Panel.observe(..., "oracle") without an unused noisy sensor or a fixed batch size."""
    x = p.op.physical(w.reshape(-1, *w.shape[-2:]))[:, ::p.g//64, ::p.g//64].float()
    direction = (x.flatten(1) @ p.readout).reshape(*w.shape[:-2], 8)
    bad = ~torch.isfinite(direction).all(-1)
    latent = bad | (direction.abs() > 100).any(-1)
    u = -.25*direction.clamp(-1.2, 1.2)
    return torch.where(bad[..., None], 0., u).double(), latent, bad


def _advance(p, t, w, u):
    """Input leading axes end in the start index. Broadcast only the assigned drive."""
    force = p.force[t] + p.force_action(u).reshape_as(w)
    return p.advance(w.reshape(-1, *w.shape[-2:]), force.reshape(-1, *w.shape[-2:])).reshape_as(w)


def _chosen(values, index):
    # (arm, fraction, start, ...) -> (arm, start, ...)
    shape = (*index.shape, *values.shape[3:])
    ix = index.reshape(*index.shape, *([1]*(values.ndim-3))).expand(shape)
    return values.gather(1, ix.unsqueeze(1)).squeeze(1)


def _menu(p, t, w, m, threshold):
    # Paid controls 0 and 1 and the three sets of five first actions use one batch.
    proposal, alarm, invalid = _feedback(p, w[1:])
    first = proposal[1:, None] * p.scales[None, :, None, None]
    u = torch.cat((torch.zeros_like(proposal[:1]), proposal[:1], first.flatten(0, 1)))
    start = torch.cat((w[:2], w[2:, None].expand(-1, len(p.scales), -1, -1, -1).flatten(0, 1)))
    successors = _advance(p, t, start, u)
    trial = successors[2:].unflatten(0, (3, len(p.scales)))
    first_energy = p.op.energy(trial)[0]
    immediate = first_energy + _fee(first)
    # Menu1 has no continuation. Both longer menus start at their OWN trials.
    branches = trial[1:]
    score = immediate.clone()
    forecast_alarm = first_energy > threshold
    bad = invalid[1:] | ~torch.isfinite(immediate).all(1)
    length = min(m, p.h-t)
    tail_energy = immediate.new_zeros((*immediate[1:].shape, m-1))
    tail_action = first.new_zeros((*first.shape[1:3], m-1, 8))
    for j in range(1, length):
        more, latent, failed = _feedback(p, branches[1])
        commands = torch.stack((torch.zeros_like(more), more))
        branches = _advance(p, t+j, branches, commands)
        energy = p.op.energy(branches)[0]
        score[1:] += energy + _fee(commands)
        forecast_alarm[1:] |= energy > threshold
        forecast_alarm[2] |= latent
        bad[2] |= failed.any(0)
        tail_energy[..., j-1] = energy
        tail_action[..., j-1, :] = more
    bad |= ~torch.isfinite(score).all(1)
    # Exact ties take the smaller fraction. A failed set stays invalid, even after fallback.
    chosen = torch.where(bad, 0, score.argmin(1))
    actual = torch.cat((successors[:2], _chosen(trial, chosen)))
    command = torch.cat((u[:2], _chosen(first, chosen)))
    clear = torch.zeros_like(invalid[:1])
    step = dict(proposal=proposal, first_energy=first_energy, immediate=immediate, tail_energy=tail_energy,
                tail_action=tail_action, score=score, choice=chosen,
                forecast_alarm=forecast_alarm.any(1), decision_bad=bad,
                latent=torch.cat((clear, alarm)), invalid=torch.cat((clear, invalid[:1], bad)))
    return actual, command, step


def _roll(p, t, w, plan):
    """Differentiable sum of successor energy and command fee, independent for each row."""
    fields = []
    for j in range(plan.shape[-2]):
        w = _advance(p, t+j, w, plan[..., j, :])
        fields.append(p.op.energy(w)[0])
    energy = torch.stack(fields, -1)
    return (energy + _fee(plan)).sum(-1), energy


def _opt(p, t, w, m, threshold, steps, lr):
    length = min(m, p.h-t)
    start = p.initial.new_zeros((2, p.n, length, 8))
    mask = start.new_ones(2, 1, length, 1)
    mask[0, :, 1:] = 0.
    trace = []

    def objective(candidate):
        # The pulse row has zero derivatives and zero commands after the first period.
        plan = candidate*mask
        cost, energy = _roll(p, t, w[2:], plan)
        trace.append((plan.detach(), energy.detach(), cost.detach()))
        return cost

    result = optimize_true(objective, start, .3, steps=steps, lr=lr)
    if len(trace) != steps+1:
        raise RuntimeError("Unequal optimizer evaluation budget")
    trials = start.new_zeros((2, p.n, steps+1, m, 8))
    energy = start.new_zeros(trials.shape[:-1])
    trials[..., :length, :] = torch.stack([a for a, _, _ in trace], 2)
    energy[..., :length] = torch.stack([e for _, e, _ in trace], 2)
    values = torch.stack([v for _, _, v in trace], 2)
    best = start.new_zeros((2, p.n, m, 8))
    best[..., :length, :] = result.actions*mask
    feedback, alarm, bad = _feedback(p, w[1:2])
    command = torch.cat((torch.zeros_like(feedback), feedback, best[:, :, 0]))
    # Reintegrate each best first command, with the same current load as in the preview.
    actual = _advance(p, t, w, command)
    clear = torch.zeros_like(bad)
    step = dict(iter_actions=trials, iter_energy=energy, iter_cost=values, best_plan=best, objective=result.cost,
                start_cost=result.initial, residual=result.residual, first_bad_eval=result.first_bad,
                forecast_alarm=(energy > threshold[:, None, None]).any((-2, -1)),
                decision_bad=~result.valid, latent=torch.cat((clear, alarm, clear, clear)),
                invalid=torch.cat((clear, bad, ~result.valid)))
    return actual, command, step


def _first(flag):
    """First one-based period per start, or -1."""
    return torch.where(flag.any(0), flag.int().argmax(0)+1, -1).tolist()


def _summaries(c, x):
    h, n = c["horizon"], c["n"]
    untreated = x["energy"][:, 0]
    by_arm = {}
    for k, name in enumerate(arms(c)):
        cost, u = x["cost"][:, k], x["executed"][:, k]
        bad = x["bad"][:, k] | x["bad"][:, 0] | ~torch.isfinite(x["initial"])[None, :]
        alarm = x["physical"][:, k] | x["latent"][:, k] | x["physical"][:, 0]
        entry = dict(first_invalid=_first(bad), first_alarm=_first(alarm), endpoints={})
        if k >= 2:
            forecast = x["forecast_alarm"][:, k-2]
            entry.update(first_forecast_alarm=_first(forecast), first_decision_failure=_first(
                x["decision_bad"][:, k-2]))
            if c["suite"] == "opt":
                residual = x["residual"][:, k-2]
                descent = x["start_cost"][:, k-2] - x["objective"][:, k-2]
                ready = bool(torch.isfinite(residual+descent).all())
                entry.update(max_residual=float(residual.max()) if ready else None,
                             mean_residual=float(residual.mean()) if ready else None,
                             mean_descent=float(descent.mean()) if ready else None,
                             strict_descent=int((descent > 0).sum()))
        for end in sorted({h, *(q for q in ENDS if q <= h)}):
            den = untreated[:end].sum(0)
            num = cost[:end].sum(0)
            gain = 100*(den-num)/den
            valid = ~bad[:end].any(0) & (den > 0) & torch.isfinite(den) & torch.isfinite(num)
            valid &= torch.isfinite(gain)
            complete = bool(valid.all() and torch.isfinite(gain.mean()))
            used = u[:end].abs().amax(-1).gt(0)
            entry["endpoints"][str(end)] = dict(
                starts=n, valid=int(valid.sum()), invalid_den=int(((den <= 0) | ~torch.isfinite(den)).sum()),
                alarms=int(alarm[:end].any(0).sum()), nonzero=int(used.sum()),
                loss_count=int(((gain < 0) & valid).sum()), gain=float(gain.mean()) if complete else None,
                worst=float(gain.min()) if complete else None,
                mean_total_fee=float(x["fee"][:end, k].sum(0).mean()) if complete else None)
        by_arm[name] = entry
    return by_arm


def _same(x, y, name):
    if not torch.allclose(x, y, rtol=2.e-10, atol=1.e-9, equal_nan=True):
        raise ValueError(f"Oracle check failed for {name}")


def audit(x, c):
    """Reprice saved trials, reconstruct winners and check paid debits without an FFT replay."""
    h, n, m = c["horizon"], c["n"], c["window"]
    names = arms(c)
    u = x["executed"]
    if u.shape != (h, len(names), n, 8) or u[:, 0].any() or not torch.isfinite(u).all():
        raise ValueError("Invalid executed action or reference")
    # The historical feedback uses a float32 clamp before promotion to double.
    cap = float(torch.tensor(.3, dtype=torch.float32))
    if (u.abs() > cap).any():
        raise ValueError("Exceeded the component limit")
    length = torch.arange(h, 0, -1).clamp_max(m)
    if not torch.equal(x["length"], length):
        raise ValueError("Incorrect final preview window")
    _same(x["fee"], _fee(u), "executed fee")
    _same(x["cost"], x["energy"] + x["fee"], "executed cost")
    if not torch.equal(x["physical"], x["energy"] > x["initial"].clamp_min(1.)*100):
        raise ValueError("Physical envelope check disagrees")
    if not torch.equal(x["bad"], x["invalid"] | ~torch.isfinite(x["cost"])):
        raise ValueError("Invalid outcome suppressed")
    if not torch.equal(x["invalid"][:, 2:], x["decision_bad"]):
        raise ValueError("Invalid decision suppressed")
    if (u[:, 2:][x["decision_bad"]] != 0).any():
        raise ValueError("Missing zero fallback")
    ok = ~x["decision_bad"]
    if c["suite"] == "menu":
        score = x["immediate"].clone()
        proposal = x["proposal"]
        if (proposal.abs() > cap).any() or not torch.isfinite(proposal).all():
            raise ValueError("Invalid feedback proposal")
        candidates = x["proposal"][:, 1:, None]*u.new_tensor(SCALES)[None, None, :, None, None]
        _same(x["immediate"], x["first_energy"] + _fee(candidates), "all candidate debits")
        tail = x["tail_energy"]
        feedback = x["tail_action"]
        unused = torch.arange(1, m)[None] >= length[:, None]
        if tail.movedim(-1, 1)[unused].any() or feedback.movedim(-2, 1)[unused].any():
            raise ValueError("Nonzero menu tail beyond horizon")
        if (feedback.abs() > cap).any() or not torch.isfinite(feedback).all():
            raise ValueError("Feedback limit exceeded")
        score[:, 1] += tail[:, 0].sum(-1)
        score[:, 2] += (tail[:, 1] + _fee(feedback)).sum(-1)
        _same(x["score"], score, "five candidate totals")
        if ((~torch.isfinite(x["score"]).all(2)) & ok).any():
            raise ValueError("Invalid candidate suppressed")
        winner = torch.where(ok, x["score"].argmin(2), 0)
        if not torch.equal(winner, x["choice"]):
            raise ValueError("Wrong fraction")
        _same(u[:, 1], x["proposal"][:, 0], "feedback")
        _same(u[:, 2:], x["proposal"][:, 1:] * u.new_tensor(SCALES)[winner][..., None], "chosen command")
        immediate = x["immediate"].gather(2, winner.unsqueeze(2)).squeeze(2)
        _same(x["cost"][:, 2:], immediate, "selected branch debit")
    else:
        a, e = x["iter_actions"], x["iter_energy"]
        unused = torch.arange(m)[None] >= length[:, None]
        if a.shape != (h, 2, n, c["steps"]+1, m, 8) or e.shape != a.shape[:-1]:
            raise ValueError("Optimizer budget mismatch")
        if a.movedim(-2, 1)[unused].any() or e.movedim(-1, 1)[unused].any():
            raise ValueError("Nonzero optimization tail beyond horizon")
        if a[:, 0, :, :, 1:].any() or a[:, :, :, 0].any() or (a.abs() > .3).any() or not torch.isfinite(a).all():
            raise ValueError("Pulse mask, box or warm-start violation")
        score = x["iter_cost"]
        _same(score, (e + _fee(a)).sum(-1), "all optimizer evaluations")
        if (~torch.isfinite(score).all(-1) & ok).any() or not torch.equal(
                x["first_bad_eval"].eq(-1), ok):
            raise ValueError("Invalid iterate suppressed")
        minimum, winner = score.min(-1)
        if not torch.isfinite(x["residual"][ok]).all() or (x["residual"][ok] < 0).any():
            raise ValueError("Invalid projected residual")
        _same(x["start_cost"][ok], score[..., 0][ok], "initial cost")
        _same(x["objective"][ok], minimum[ok], "best objective")
        ix = winner[..., None, None, None].expand(h, 2, n, 1, m, 8)
        _same(x["best_plan"][ok], a.gather(3, ix).squeeze(3)[ok], "best feasible iterate")
        _same(u[:, 2:], x["best_plan"][..., 0, :], "first command")
        selected = e[..., 0].gather(3, winner[..., None]).squeeze(3)
        _same(x["energy"][:, 2:][ok], selected[ok], "replayed successor")
    return _summaries(c, x)


@torch.no_grad()
def execute(c, device="cuda"):
    """Run true closed loops. Enter via no_grad, not inference_mode, for the adjoints."""
    names = arms(c)
    m = c["window"]
    if (c["stage"] != "oracle" or c["proposal"] != "oracle" or c["env"] not in ("turb", "jets")
            or c["variant"] != "base" or not isinstance(m, int) or m < 2
            or min(c["n"], c["horizon"]) < 1):
        raise ValueError("Invalid true-model control configuration")
    if c["suite"] == "opt" and torch.is_inference_mode_enabled():
        raise ValueError("The optimizer requires differentiable simulator calls")
    p = Panel(c, device)
    if p.n != c["n"] or p.h != c["horizon"]:
        raise ValueError("Input bank disagrees with configuration")
    w = p.init.unsqueeze(0).expand(len(names), -1, -1, -1)
    threshold = p.initial.clamp_min(1.)*100
    rows = []

    def synchronise():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)

    synchronise()
    tic = time.perf_counter()
    timings = []
    for t in range(p.h):
        if c["suite"] == "menu":
            w, u, row = _menu(p, t, w, m, threshold)
        else:
            w, u, row = _opt(p, t, w, m, threshold, c["steps"], c["lr"])
        energy, fee = p.op.energy(w)[0], _fee(u)
        cost = energy + fee
        row.update(energy=energy, fee=fee, cost=cost, executed=u, physical=energy > threshold,
                   bad=row["invalid"] | ~torch.isfinite(cost))
        rows.append(row)
        if (t+1) % 10 == 0 or t+1 == p.h:
            synchronise()
            timings.append(dict(period=t+1, seconds=time.perf_counter()-tic))
            print("oracle", c["suite"], "step", t+1, "seconds", round(timings[-1]["seconds"], 3), flush=True)
    data = {k: torch.stack([r[k] for r in rows]).cpu() for k in rows[0]}
    data.update(initial=p.initial.cpu(), length=torch.arange(p.h, 0, -1).clamp_max(m))
    stats = audit(data, c)
    work = budget(c)
    elapsed = timings[-1]["seconds"]
    return data, dict(**p.info, arms=names, statistics=stats, budget=work["by_arm"],
                      period_steps=work["period_steps"], gradient_steps=work["gradient_steps"],
                      elapsed=elapsed, progress=timings,
                      forward_periods_per_second=work["period_steps"]/elapsed if elapsed > 0 else None,
                      access=dict(uses_learned_weights=False, simulator="panel_exact_discretization",
                                  preview_for_planners=True, feedback="native_lattice_full_field"))


def check_pair(menu, opt):
    """Check released menu/opt jobs before comparing. Keep both local baselines."""
    x, a = menu
    y, b = opt
    if not a["arms"][2].startswith("menu") or not b["arms"][2].startswith("pulse"):
        raise ValueError("Expected a menu and an optimization run, in that order")
    if (a["source"]["input_id"] != b["source"]["input_id"] or a["hashes"] != b["hashes"]
            or a["solver"] != b["solver"] or not torch.equal(x["length"], y["length"])):
        raise ValueError("Different bank, solver or preview horizon")
    _same(x["initial"], y["initial"], "paired initial energy")
    out = {}
    for arm, name in enumerate(("zero", "feedback")):
        # Different FFT batch shapes can perturb long trajectories. Report any
        # disagreement before considering effects across the two ensembles.
        diff = (x["cost"][:, arm]-y["cost"][:, arm]).abs()
        action = (x["executed"][:, arm]-y["executed"][:, arm]).abs().amax(-1)
        invalid = x["bad"][:, arm] | y["bad"][:, arm] | ~torch.isfinite(diff+action)
        drift = (diff > 1.e-9+2.e-10*y["cost"][:, arm].abs()) | (action > 1.e-7)
        out[name] = dict(first_difference=_first(drift | invalid), first_invalid=_first(invalid),
                         max_cost_diff=None if invalid.any() else float(diff.max()),
                         max_command_diff=None if invalid.any() else float(action.max()))
    return out
