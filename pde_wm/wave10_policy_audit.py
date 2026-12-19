"""Reconstruct the four primary policies from their declared information sets.

No simulator, observer, panel or telemetry imports. The input at time t is the
previously executed command at t-1. Do not feed predicted commands into the
plant. The wide implementation uses explicit gates and FIR sums.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


LIMITS = (6, 5, 4, 3)
ARMS = ("contrast", "state", "direct", "fir")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def coordinates(width, sensors, spatial_dim):
    """Independent description of the integer endpoint grid in the publication."""
    require(spatial_dim in (1, 2), "Only the main 1D and 2D grids are supported")
    side = sensors if spatial_dim == 1 else math.isqrt(sensors)
    require(side >= 2 and side ** spatial_dim == sensors and width >= side, "Bad sensor array")
    axis = [(width - 1) * j // (side - 1) for j in range(side)]
    if spatial_dim == 1:
        return torch.tensor(axis, dtype=torch.long)
    return torch.tensor([(i, j) for i in axis for j in axis], dtype=torch.long)


def sample(state, indices, noise):
    """One channel, current time, all sensors present."""
    require(state.ndim in (3, 4) and state.shape[1] == 1, "Unexpected field")
    if state.ndim == 4:
        require(indices.ndim == 2 and indices.shape[1] == 2 and state.shape[2] == state.shape[3],
                "Bad flow grid")
        idx = indices[:, 0] * state.shape[-1] + indices[:, 1]
    else:
        require(indices.ndim == 1, "Bad line grid")
        idx = indices
    values = state.flatten(1).index_select(1, idx)
    require(values.shape == noise.shape and values.dtype == noise.dtype, "Noise shape or dtype mismatch")
    return values + noise


def delayed(actions):
    """One-step delay with a zero initial command, for time-major data."""
    require(actions.ndim == 3 and actions.shape[-1] == 8 and len(actions) > 0, "Bad action trace")
    return torch.cat((torch.zeros_like(actions[:1]), actions[:-1]), 0)


def _wide_step(w, features, memory):
    # Gate order in the stored parameters is reset, update, proposal.
    ir, iz, inc = (features @ w["core.weight_ih_l0"].T + w["core.bias_ih_l0"]).chunk(3, -1)
    hr, hz, hnc = (memory @ w["core.weight_hh_l0"].T + w["core.bias_hh_l0"]).chunk(3, -1)
    reset = torch.sigmoid(hr + ir)
    retain = torch.sigmoid(hz + iz)
    proposed = torch.tanh(inc + reset * hnc)
    return retain * memory + (1. - retain) * proposed


def _native_gru(w, width):
    model = torch.nn.GRU(width, 128, batch_first=True)
    model.load_state_dict({k[5:]: v for k, v in w.items() if k.startswith("core.")}, strict=True)
    return model.to(w["level"].device).eval().requires_grad_(False)


def _neural(w, width, wide):
    core = None if wide else _native_gru(w, 3 * width + 8)
    memory = None
    previous = None

    def output(y, past):
        nonlocal memory, previous
        increment = torch.zeros_like(y) if previous is None else (y - previous) / w["increment"]
        previous = y
        x = torch.cat(((y / w["level"]).clamp(-8, 8), increment.clamp(-8, 8), 3. * past), dim=1)
        features = torch.cat((x, torch.ones_like(y)), dim=1)
        if wide:
            if memory is None:
                memory = y.new_zeros((len(y), 128))
            memory = _wide_step(w, features, memory)
            prediction = memory @ w["head.weight"].T + w["head.bias"] + x @ w["skip.weight"].T
        else:
            h, memory = core(features[:, None, :], memory)
            prediction = (F.linear(h, w["head.weight"], w["head.bias"]) +
                          F.linear(x[:, None, :], w["skip.weight"]))[:, 0]
        return (prediction * w["target"]) @ w["direction"]

    return output


def _fir(w, width, wide):
    taps = w["weight"].reshape(8, 2 * width + 8, 8)
    frames = []

    def output(y, past):
        frame = torch.cat((y / w["level"], torch.ones_like(y), 3. * past), dim=1)
        if not frames:
            frames.extend([torch.zeros_like(frame)] * 7)
        frames.append(frame)
        if wide:
            out = w["bias"]
            for i, value in enumerate(frames):
                out = out + value @ taps[i]
        else:
            out = torch.cat(frames, dim=1) @ w["weight"] + w["bias"]
        del frames[0]
        return out

    return output


@torch.no_grad()
def commands(model, arm, readings, previous, scale, *, wide):
    """Read T x N x sensors, T x N x 8, return T x N x 8. No state input."""
    require(arm in ARMS and scale in (.25, .5), "Unsupported primary policy")
    require(readings.ndim == 3 and len(readings) > 0 and min(readings.shape[1:]) > 0 and
            previous.shape == (*readings.shape[:2], 8) and readings.device == previous.device and
            readings.dtype == previous.dtype == torch.float32, "Mismatched histories")
    require(not torch.count_nonzero(previous[0]), "Initial command is not zero")
    dtype = torch.float64 if wide else torch.float32
    w = {k: v.to(device=readings.device, dtype=dtype) for k, v in model.items()}
    build = _fir if arm == "fir" else _neural
    apply = build(w, readings.shape[2], wide)
    out = []
    for y, past in zip(readings.to(dtype), previous.to(dtype), strict=True):
        score = apply(y.contiguous(), past.contiguous())
        out.append((-scale) * torch.clamp(score, -1.2, 1.2))
    return torch.stack(out)


def identical_class(x, y):
    """Equal values including the infinity sign, or two NaNs."""
    return (x == y) | (x.isnan() & y.isnan())


def differences(prediction, logged):
    """No exclusion of a decision because another coordinate or time failed."""
    require(prediction.ndim == 3 and prediction.shape == logged.shape and prediction.shape[2] == 8
            and prediction.device == logged.device and prediction.numel() > 0, "Unequal action arrays")
    a, b = prediction.double(), logged.double()
    finite = a.isfinite() & b.isfinite()
    same = identical_class(a, b)
    error = torch.where(finite, (a - b).abs(), 0.)
    joint = finite.all(-1)
    count = lambda x: int(x.count_nonzero())
    result = dict(decisions=joint.numel(), jointly_finite=count(joint),
                  finite_equal=count(joint & same.all(-1)),
                  finite_different=count(joint & ~same.all(-1)),
                  nonfinite_equal=count(~joint & same.all(-1)),
                  nonfinite_different=count(~joint & ~same.all(-1)),
                  class_changed=count(((~finite) & ~same).any(-1)),
                  nan_pairs=count(a.isnan() & b.isnan()),
                  inf_pairs=count(a.isinf() & same),
                  finite_entries=count(finite),
                  max_abs=float(error.max()) if finite.any() else None,
                  abs_sum=float(error.sum()))
    for p in LIMITS:
        result[f"over_1e{p}"] = count((error > 10. ** (-p)).any(-1))
    return result
