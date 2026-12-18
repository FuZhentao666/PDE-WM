"""Fixed, causal FIR ridge baseline for the Wave-10 direct observer.

Fit p from eight sensor frames and available past controls on the same teacher
streams as observer.direct. Integrate training dropout and observation noise
in the sufficient statistics. This gives one deterministic fit per stream.
"""
from __future__ import annotations

import math
import time

import torch
from torch import nn

from .common import atomic, hashes, ident, load
from .observer import labels, observer_path


FIXED_SEED = 42  # Checkpoint label only. The fit draws no random numbers.
TAPS = 8
RIDGE = 1.e-3
ACTION_SCALE = 3.
COVERAGES = ("offline", "extended", "noact")
# As in observer.train, 25% of sequences have a per-sensor dropout probability of .35.
KEEP = .75 + .25 * .65
KEEP_PAIR = .75 + .25 * .65**2


def _windows(x, taps, memory=None):
    """Oldest to newest, padding the start of each episode with empty frames."""
    n, t, f = x.shape
    history = (taps-1)*f
    if memory is None:
        past = x.new_zeros(n, taps-1, f)
    else:
        if memory.shape != (1, n, history):
            raise ValueError("Inconsistent FIR memory or batch size")
        past = memory.reshape(n, taps-1, f)
    frames = torch.cat((past, x), dim=1)
    lagged = frames.unfold(1, taps, 1).transpose(-1, -2).reshape(n, t, taps*f)
    # Keep only the last taps-1 frames, with the same outer axes as GRU memory.
    return lagged, frames[:, t:].reshape(1, n, history).clone()


class FIR(nn.Module):
    """Drop-in direct observer for observer.Causal, including mixed-arm panels."""

    def __init__(self, sensors, actions=8, no_action=False, taps=TAPS):
        super().__init__()
        if min(sensors, actions, taps) <= 0:
            raise ValueError("Invalid sensor, control or history dimension")
        self.sensors, self.actions = sensors, actions
        self.taps, self.no_action = taps, no_action
        self.width = 2*sensors + (0 if no_action else actions)
        self.register_buffer("weight", torch.zeros(taps*self.width, actions))
        self.register_buffer("bias", torch.zeros(actions))
        self.register_buffer("level", torch.ones(1))

    def forward(self, y, prev_y, mask, prev_mask, previous, memory=None):
        """Use the current sensor frame and a_{t-1}. No recurrent state is shared between arms."""
        if y.ndim != 3 or y.shape[-1] != self.sensors or mask.shape != y.shape:
            raise ValueError("Expected matching batch, time and sensor dimensions")
        if previous.shape != (*y.shape[:2], self.actions):
            raise ValueError("Expected a previous control for each time index")
        mask = mask.to(dtype=y.dtype)
        observed = torch.where(mask == 0, 0., y * mask / self.level)
        inputs = [observed, mask]
        if not self.no_action:
            if memory is None:
                previous = torch.cat((torch.zeros_like(previous[:, :1]), previous[:, 1:]), 1)
            inputs.append(ACTION_SCALE*previous)
        design, state = _windows(torch.cat(inputs, dim=-1), self.taps, memory)
        p = design @ self.weight + self.bias
        # Both outputs are the same task coordinate, with no field decoder.
        return p, p, state


def _augment(xx, xy, xm, sensors, actions, taps, sigma):
    """Lift compact raw moments and exactly average the observer's corruption law.

    The compact clean design has one availability column per lag. Expand it
    to one mask per sensor here, after the expensive Gram matrix product.
    Different sensor-time pairs are independent only *conditional* on the
    sequence's missingness probability. A sensor and its own mask always
    share the same Bernoulli draw.
    """
    per_frame = sensors + 1 + actions
    frame = torch.arange(taps)[:, None]*per_frame
    compact = torch.cat((torch.arange(sensors), torch.full((sensors,), sensors),
                         torch.arange(sensors+1, per_frame)))
    index = (frame + compact).flatten()
    s = 2*sensors+actions
    y = (torch.arange(taps)[:, None]*s + torch.arange(sensors)).flatten()
    mask = y+sensors
    masked = torch.zeros(taps*s, dtype=torch.bool)
    masked[y] = masked[mask] = True
    mean_factor = torch.where(masked, xx.new_tensor(KEEP), xx.new_tensor(1.))
    pair_factor = mean_factor[:, None] * mean_factor[None, :]
    pair_factor[masked[:, None] & masked[None, :]] = KEEP_PAIR
    pair_factor[y, y] = pair_factor[mask, mask] = KEEP
    pair_factor[y, mask] = pair_factor[mask, y] = KEEP
    gram = xx[index][:, index] * pair_factor
    # E[m (v + noise)^2] = E[m] (v^2 + sigma^2) on a real frame. The mask
    # second moment is zero for zero-padded lags, including at initialization.
    gram[y, y] += sigma**2 * gram[mask, mask]
    return gram, xy[index] * mean_factor[:, None], xm[index] * mean_factor


def _moments(data, *, no_action, taps, noise, block_frames=4096):
    """Accumulate train-only sufficient statistics on CPU with bounded workspace."""
    clean, work, actions = (data[k] for k in ("clean", "work", "action"))
    valid = data["valid"]
    if any(x.device.type != "cpu" for x in (clean, work, actions, valid)):
        raise ValueError("FIR training uses CPU tensors")
    n, t, sensors = clean.shape
    m = work.shape[-1]
    if (min(n, t, sensors, m, taps, block_frames) < 1 or work.shape != (n, t, m)
            or actions.shape != (n, t-1, m) or valid.shape != (n, t) or valid.dtype != torch.bool):
        raise ValueError("Inconsistent teacher dimensions or validity mask")
    if not math.isfinite(noise) or noise < 0:
        raise ValueError("Invalid sensor noise")
    if (~valid[:, :-1] & valid[:, 1:]).any():
        raise ValueError("Training validity must be a prefix in each episode")
    count = int(valid.sum())
    if count == 0:
        raise ValueError("No usable teacher samples")
    level = clean[valid].square().mean().sqrt().clamp_min(.01)
    if not torch.isfinite(level):
        raise FloatingPointError("Nonfinite observation in valid training prefix")
    active = 0 if no_action else m
    d = taps * (sensors + 1 + active)
    # Unnormalized feature covariance, feature/label cross-moment and means.
    xx = torch.zeros(d, d, dtype=torch.float64)
    xy, yy = xx.new_zeros(d, m), xx.new_zeros(m, m)
    xm, ym = xx.new_zeros(d), xx.new_zeros(m)
    size = max(1, block_frames//t)
    for start in range(0, n, size):
        block = slice(start, start+size)
        ok = valid[block]
        obs = clean[block].double()/level.double()
        fields = [obs, torch.ones_like(obs[..., :1])]
        if active:
            u = actions[block].double()
            # Each training label at t has access to a[t-1], never a[t].
            fields.append(ACTION_SCALE * torch.cat((u.new_zeros(len(u), 1, m), u), 1))
        design, _ = _windows(torch.cat(fields, dim=-1), taps)
        x, y = design[ok], work[block][ok].double()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise FloatingPointError("Nonfinite feature or task target in valid training prefix")
        xx.addmm_(x.T, x)
        xy.addmm_(x.T, y)
        yy.addmm_(y.T, y)
        xm += x.sum(0)
        ym += y.sum(0)
    a, b, mean = _augment(xx/count, xy/count, xm/count, sensors, active, taps, noise/float(level))
    return a, b, mean, yy/count, ym/count, level, count


@torch.no_grad()
def fit(data, noise, *, no_action=False, block_frames=4096):
    """Solve the ridge system with an unpenalized intercept. Return a frozen CPU module."""
    a, b, mean, yy, target, level, count = _moments(
        data, no_action=no_action, taps=TAPS, noise=noise, block_frames=block_frames)
    cov = a - torch.outer(mean, mean)
    cov = .5*(cov+cov.T)
    cross = b-torch.outer(mean, target)
    system = cov.clone()
    system.diagonal().add_(RIDGE)
    weight = torch.cholesky_solve(cross, torch.linalg.cholesky(system))
    bias = target - mean @ weight
    net = FIR(data["clean"].shape[-1], len(target), no_action)
    net.weight.copy_(weight)
    net.bias.copy_(bias)
    net.level.copy_(level)
    if not all(torch.isfinite(x).all() for x in net.buffers()):
        raise FloatingPointError("Nonfinite FIR coefficients")
    err = yy - torch.outer(target, target) - 2.*cross.T @ weight + weight.T @ cov @ weight
    mse = float(err.diagonal().mean())
    residual = float((system @ weight-cross).abs().max())
    if not math.isfinite(mse) or not math.isfinite(residual):
        raise FloatingPointError("Nonfinite FIR objective")
    report = dict(rows=count, features=len(mean), target_dim=len(target), level=float(level),
                  coefficients=weight.numel()+bias.numel(), expected_train_mse=mse,
                  normal_equation_residual=residual)
    return net.eval().requires_grad_(False), report


def _protocol(env, ds, coverage, sensors):
    if coverage not in COVERAGES:
        raise ValueError("Unsupported FIR coverage")
    return dict(env=env, ds=ds, seed=FIXED_SEED, objective="fir", coverage=coverage, sensors=sensors,
                protocol=1, device="cpu", deterministic=True, taps=TAPS, ridge=RIDGE,
                action_scale=ACTION_SCALE, keep=KEEP, keep_pair=KEEP_PAIR, no_action=coverage == "noact")


def _read(path, spec):
    obj = load(path)
    info = obj["summary"]
    if any(info.get(k) != v for k, v in spec.items()):
        raise ValueError("FIR checkpoint protocol mismatch")
    net = FIR(*obj["sizes"], no_action=spec["no_action"])
    net.load_state_dict(obj["model"], strict=True)
    if ident(hashes(net.state_dict())) != info["state_id"]:
        raise ValueError("FIR checkpoint content mismatch")
    return net.eval().requires_grad_(False), info


def train(out, *, env, ds, seed=FIXED_SEED, objective="fir", coverage="extended",
          sensors="default", device="cpu", protocol=1):
    """Fit one deterministic baseline per teacher stream using only observer.labels."""
    if (objective, seed, device, protocol) != ("fir", FIXED_SEED, "cpu", 1):
        raise ValueError("Fit FIR once with objective=fir, seed=42, device=cpu and protocol=1")
    torch.set_num_threads(1)
    start = time.monotonic()
    spec = _protocol(env, ds, coverage, sensors)
    data, _, _, gid, aid, noise = labels(env, ds, coverage, sensors)
    if data["work"].shape[-1] != 8:
        raise ValueError("Expected the shared eight-dimensional task label")
    spec.update(stream_id=gid, anchor_id=aid, noise_std=float(noise))
    dest = observer_path(env, ds, seed, objective, coverage, sensors)
    if dest.exists():
        return _read(dest, spec)[1]
    net, metrics = fit(data, noise, no_action=spec["no_action"])
    n, horizon = data["valid"].shape
    model = net.state_dict()
    info = dict(**spec, **metrics, state_id=ident(hashes(model)), n=n, horizon=horizon-1,
                invalid_rows=n*horizon-metrics["rows"], hardware="cpu", fit_seconds=time.monotonic()-start,
                path=str(dest), final={"expected_train_mse": metrics["expected_train_mse"]})
    atomic(dest, dict(model=model, summary=info, sizes=(net.sensors, net.actions)))
    return info


def restore_observer(env, ds, seed, objective, coverage, sensors="default", device="cpu"):
    """A panel's training label selects other models. FIR is fixed across those labels."""
    if objective != "fir":
        raise ValueError("Unknown FIR objective")
    spec = _protocol(env, ds, coverage, sensors)
    dest = observer_path(env, ds, FIXED_SEED, objective, coverage, sensors)
    net, info = _read(dest, spec)
    return net.to(device), info


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True)
    parser.add_argument("--ds", type=int, required=True)
    parser.add_argument("--coverage", choices=COVERAGES, default="extended")
    parser.add_argument("--sensors", default="default")
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    print(json.dumps(train(None, **vars(args)), allow_nan=False))
