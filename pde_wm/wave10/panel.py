"""Device-paired causal feedback. All arms share a zero run and exogenous inputs."""
from __future__ import annotations

import time
import torch

from .bank import case, effort, energy, f_at, finite, step
from .common import atomic, base, environment, ident, load, tensor_id
from .observer import Causal, restore_observer
from .physical import _device, maps
from .design import DESIGNS as NAMES, positions
from .telemetry import event_codes, summarize


def advance(pde, u, action, f, param, chunk=None):
    """Bound host FFT working sets. There are no couplings between paths."""
    if chunk is None:
        return step(pde,u,action,f,param)
    if chunk<=0 or len(u)%chunk:
        raise ValueError("A batched CPU evaluation needs complete controller blocks")
    return torch.cat([step(pde,u[j:j+chunk],action[j:j+chunk],
                           None if f is None else f[j:j+chunk],param)
                      for j in range(0,len(u),chunk)])


def arm_id(arm):
    return "_".join(str(x) for x in arm)


@torch.no_grad()
def run(out, *, env, ds, schedule, seed, n, horizon, arms, cohort="dev", device="cuda", protocol=1,
        mask="all", noise_std=None, sensors="default", refine=1, intensity=1., offset=0, train_ds=None,
        work_audit=False, match_cpu=False):
    if protocol != 1 or len(set(map(arm_id, arms))) != len(arms):
        raise ValueError("Ambiguous panel")
    name = _device(device)
    fit_ds = ds if train_ds is None else train_ds
    bank = case(env, ds, schedule, cohort, refine, intensity, n, horizon, mask, noise_std, offset)
    pde = environment(bank["meta"], refine)
    proj, _ = maps(pde)
    from .forcing import PROJECTIONS, coefficients, feedback, geometry
    operators, geometry_info = None, None
    if any(a[3] in PROJECTIONS or a[1]=="forcing" for a in arms):
        operators, geometry_info = geometry(pde,device)
        if work_audit or env not in ("turb","jets"):
            raise ValueError("Forcing intervention requires a switched planar task")
    if any(a[3] not in (*PROJECTIONS,"history","reset","noact") for a in arms):
        raise ValueError("Unknown action law")
    if work_audit:
        from .work import WorkAudit
        audit = WorkAudit(pde, [a[2] for a in arms for _ in range(n)], device)
        decomposition = {}
    proj, pde = proj.to(device), pde.to(device)
    sensors_at = positions(bank["meta"], sensors, env, fit_ds).to(device)
    labels = ["zero", *map(arm_id, arms)]
    controller, sources = [], {}
    pack = load(base(env, fit_ds) / "anchor.pt")
    basis = pack["anchor"]["pod_basis"].to(device)
    idx = 0
    for objective, coverage, scale, history in arms:
        if objective == "fir":
            from .fir import restore_observer as restore_fir
            read = restore_fir
        elif objective in ("kf_state","kf_joint"):
            from .continuation_filter import restore_observer as restore_kf, LIMIT
            if mask!="all" or history in ("reset","noact") or horizon>LIMIT or noise_std is not None:
                raise ValueError("The precomputed Kalman gains require the registered complete observations")
            read = restore_kf
        elif objective == "load_filter":
            from .load_filter import restore_observer as restore_load
            read = restore_load
        else:
            read = restore_observer
        obs, state = read(env, fit_ds, seed, objective, coverage, sensors, device)
        if state["anchor_id"] != pack["id"]:
            raise ValueError("Wrong training representation")
        sources[labels[idx+1]] = state
        controller.append(Causal(obs, reset=history == "reset",
                                 no_action=coverage == "noact" or history == "noact"))
        idx += 1
    init = bank["initial"].to(device)
    z = init.new_zeros(n, pde.action_dim)
    fp = bank["forcing"]
    if fp is not None:
        fp = fp.to(device)
    noise = bank["noise"].to(device)
    masks = bank["mask"].to(device)
    u = init.repeat((len(labels),) + (1,)*(init.ndim-1))
    threshold = 100.*energy(u).clamp_min(1.)
    prev = z.repeat(len(labels), 1)
    costs = prev.new_zeros(len(prev))
    track = {}
    t0 = time.monotonic()
    # Even during a blackout, the mask is visible and the hidden state advances on past controls.
    for k in range(horizon):
        f = f_at(fp, k)
        if f is not None:
            f = f.repeat(len(labels), 1)
        y, m = pde.observe_sparse(u[n:], bank["meta"]["num_sensors"], noise_std=0.,
                                  sensor_coords=sensors_at, dropout_mask=masks[:, k].repeat(len(arms), 1),
                                  noise_override=noise[:, k].repeat(len(arms), 1))
        estimates, readings, hidden, acts = [], [], [], [z]
        for i, learner in enumerate(controller):
            block = slice(i*n, (i+1)*n)
            estimate, reading = learner.update(k, y[block], m[block], prev[n:][block])
            hidden.append(learner.memory[0].abs().amax(dim=1, keepdim=True))
            estimates.append(estimate)
            readings.append(reading)
            law = arms[i][3]
            v = feedback(reading, law, operators) if law in PROJECTIONS else reading.clamp(-1.2, 1.2)
            acts.append(-float(arms[i][2])*v)
        action = torch.cat(acts)
        # Privileged traces are computed only after all actions for this step are fixed.
        actual = u[n:].flatten(1) @ proj
        if operators is not None:
            for i,arm in enumerate(arms):
                if arm[1]=="forcing":
                    actual[i*n:(i+1)*n] = coefficients(f[:n]) @ operators["map"]
        error = (torch.cat(readings)-actual).norm(dim=-1)
        delta = []
        for i, estimate in enumerate(estimates):
            if arms[i][0] in ("state", "contrast"):
                truth = u[(i+1)*n:(i+2)*n].flatten(1)
                delta.append((estimate @ basis.T - truth).norm(dim=-1) / truth.norm(dim=-1).clamp_min(1e-6))
            else:
                delta.append(z.new_full((n,), torch.nan))
        values = torch.cat(hidden)
        bad = ~finite(values) | (values.abs()>100.).any(1)
        bad = bad | torch.cat([~finite(e) | (e.abs()>100.).any(1) for e in estimates])
        # One call per controller on CPU uses the same batch length as the matched MPC.
        u1 = advance(pde, u, action, f, bank["param"], n if match_cpu else None)
        if work_audit:
            check = audit.record(pde, u[n:], torch.cat(readings), action[n:], u1[n:],
                                 None if f is None else f[n:], bank["param"])
            for key, val in check.items():
                decomposition.setdefault(key, []).append(val)
        field, fee = energy(u1), effort(action)
        cost = field + fee
        costs = costs + cost
        code = event_codes(None, None, None, action, u1, costs)
        code[n:][~finite(values) | ~finite(torch.cat(readings))] = 3
        row = dict(cost=cost, field=field, effort=fee, action=action, cumulative=costs,
                   action_norm=action.norm(dim=1), action_change=(action-prev).norm(dim=1),
                   saturation=torch.where(finite(action), (action.abs() >= 1.2-1e-5).float().mean(-1), torch.nan),
                   control_error=torch.cat((z[:, 0], error)), rel_l2=torch.cat((z[:, 0], *delta)),
                   physical_flag=~finite(u1) | ~costs.isfinite() | (field > threshold),
                   latent_flag=torch.cat((bad.new_zeros(n), bad)), module=code)
        for key, val in row.items():
            track.setdefault(key, []).append(val)
        prev, u = action, u1
        if k % 50 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            print(k, horizon, time.monotonic()-t0, flush=True)
    tracks = {key: torch.stack(seq, 1).cpu() for key, seq in track.items()}
    cpu_zero = bank["zero"][:, :horizon]
    zero = tracks["field"][:n]
    if match_cpu:
        # Use the native CPU evaluation identity only if the entire untreated
        # trajectory agrees exactly with the cached comparator, including failures.
        if device != "cpu" or sensors != "default" or not torch.all(
                (cpu_zero==zero) | (cpu_zero.isnan() & zero.isnan())):
            raise ValueError("CPU zero trajectory or observation design changed")
    else:
        bank["pair_id"] = ident(dict(parent=bank["pair_id"], zero=tensor_id(zero), backend=device, sensors=sensors))
    bank["zero"] = zero
    if sensors in NAMES:
        bank["pair_id"] = ident(dict(parent=bank["pair_id"], coordinates=tensor_id(sensors_at)))
    rows = {}
    for i, label in enumerate(labels):
        t = {key: val[i*n:(i+1)*n] for key, val in tracks.items()}
        if not i:
            for key in ("latent_flag", "rel_l2", "control_error"):
                del t[key]
        rows[label] = summarize(t, bank)
        rows[label]["action_sha256"] = tensor_id(t["action"])
    if work_audit:
        from .telemetry import describe, list_finite
        terms = {k: torch.stack(v, 1).cpu() for k, v in decomposition.items()}
        for i, label in enumerate(labels[1:]):
            t = {k: v[i*n:(i+1)*n] for k, v in terms.items()}
            rows[label]["audit"] = {key:list_finite(value.mean(1)) for key, value in t.items()}
            rows[label]["audit_max_error"] = describe(t["absolute_residual"].max().reshape(1))
        atomic(out / "work.pt", dict(trace=terms, labels=labels[1:], pair_id=bank["pair_id"]))
    atomic(out / "panel.pt", dict(trace=tracks, labels=labels, pair_id=bank["pair_id"]))
    return dict(device_name=name, evaluation_seed=bank["eval_seed"], rows=rows,
                max_one_step_zero_difference=float((zero[:, 0]-cpu_zero[:, 0]).abs().max()),
                zero_id=tensor_id(zero), input_id=bank["input_id"], observer=sources,
                coordinate_id=tensor_id(sensors_at), geometry=geometry_info,
                max_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0)
