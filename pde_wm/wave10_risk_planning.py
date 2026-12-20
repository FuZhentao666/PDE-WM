"""Finite-horizon affine controllers and matched pulse / joint planning.

The policy consumes only a supplied start estimate and a fitted intercept.
Supplying a true initial field, a known future load or a true objective changes
the information set and must be reported separately. All costs are SUMS.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from numbers import Integral
from typing import Callable

import numpy as np
import torch


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _count(x, name, lower=1):
    _check(isinstance(x, Integral) and not isinstance(x, bool) and x >= lower,
           f"{name} must be an integer >= {lower}")
    return int(x)


def _positive(x, name):
    x = float(x)
    _check(math.isfinite(x) and x > 0, f"{name} must be positive and finite")
    return x


def _array(x, name):
    if isinstance(x, torch.Tensor):
        _check(not x.is_complex(), f"Complex {name}")
        x = x.detach().cpu().double().numpy()
    _check(not np.iscomplexobj(x), f"Complex {name}")
    result = np.array(x, dtype=np.float64, copy=True)
    _check(np.isfinite(result).all(), f"Nonfinite {name}")
    return result


def _sym(x):
    return .5 * x + .5 * x.T


def _spectrum(x, name):
    if not np.isfinite(x).all():
        raise FloatingPointError(f"{name} is not finite")
    lo, hi = np.linalg.eigvalsh(x)[[0, -1]]
    if not np.isfinite([lo, hi]).all():
        raise FloatingPointError(f"Nonfinite eigenvalues of {name}")
    return float(lo), float(hi)


def _positive_definite(x, name):
    lo, hi = _spectrum(x, name)
    if lo <= 1.e-12 * hi or lo <= 0:
        raise FloatingPointError(f"Singular or ill-conditioned {name}: {lo:g} to {hi:g}")
    return lo, hi


def _radius(a):
    return float(np.abs(np.linalg.eigvals(a)).max())


def _quadratic(x, matrix):
    return ((x @ matrix) * x).sum(-1)


def _augment(x):
    return torch.cat((x, torch.ones_like(x[..., :1])), dim=-1)


def _mask(value, valid):
    return torch.where(valid, value, torch.full_like(value, torch.nan))


@dataclass
class PlanResult:
    """One result per batch member. Invalid actions are zero placeholders.

    Costs of invalid solves are NaN. first_bad is zero based, -1 on success.
    The convex objective gap bound is unavailable for generic nonlinear plans.
    """
    actions: torch.Tensor
    cost: torch.Tensor
    valid: torch.Tensor
    residual: torch.Tensor
    initial: torch.Tensor
    gap: torch.Tensor | None
    steps: int
    first_bad: torch.Tensor


class LQPlan:
    """Column dynamics z' = A z + B u + f, real physical commands.

    P[h] acts on [z, 1] with h decisions remaining. K[h] is the positive
    gain matrix, including the bias. The unconstrained command is -K[h][z,1].
    A [horizon,d] intercept is a *known chronological* schedule, a privileged
    input unless independently available. A single [d] intercept is fixed.
    """

    def __init__(self, A, B, f, horizon=500, state_weight=.5, action_weight=.01,
                 limit=.3, timing="post", device=None):
        self.horizon = _count(horizon, "horizon")
        self.state_weight = _positive(state_weight, "state_weight")
        self.action_weight = _positive(action_weight, "action_weight")
        self.limit = _positive(limit, "limit")
        _check(timing in ("pre", "post"), "Choose pre- or post-transition state cost")
        self.timing = timing
        if device is None:
            device = A.device if isinstance(A, torch.Tensor) else "cpu"
        self.device = torch.empty(0, device=device).device
        a, b, bias = _array(A, "A"), _array(B, "B"), _array(f, "f")
        _check(a.ndim == 2 and a.shape[0] == a.shape[1] > 0, "A must be square")
        self.d = len(a)
        _check(b.ndim == 2 and b.shape[0] == self.d and b.shape[1] > 0, "Wrong shape of B")
        self.adim = b.shape[1]
        _check(bias.shape in ((self.d,), (self.horizon, self.d)), "Wrong affine offset or schedule")
        self.scheduled = bias.ndim == 2
        self.r = self.action_weight / self.adim
        self._a, self._b, self._bias = a, b, bias
        self.A, self.B, self.f = map(self._tensor, (a, b, bias))
        self._cache = OrderedDict()
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            self._riccati()

    @classmethod
    def from_anchor(cls, anchor, env, horizon=500, device=None, *, limit=None, native=None):
        """Build on the anchor that produced the C or S observer targets.

        Pass either the anchor dictionary itself or its outer cache record.
        The native choice must be explicit for ControlGym.
        """
        anchor = anchor.get("anchor", anchor)
        a, b, f = (anchor[k] for k in ("a_lin", "b_lin", "f_lin"))
        flow = env in ("turb", "jets", "legacy", "ns2d_turb_switch", "ns2d_jets_switch", "ns2d_jets")
        external = env in ("cg_burgers", "cg_ac", "cg_ks")
        _check(flow or external or env in ("ks", "ks1d_burnin"), "Unknown anchor environment")
        _check(isinstance(native, bool) if external else native in (None, False),
               "Explicit native=True or False required for ControlGym only")
        if limit is None:
            limit = .3 if flow else .6
        # D=sqrt(n)U so xD/n has squared norm equal to the projected mean square.
        if "pod_basis" in anchor:
            basis = _array(anchor["pod_basis"], "POD basis")
            _check(basis.ndim == 2 and basis.shape[0] > 0 and basis.shape[1] == len(a)
                   and np.allclose(basis.T @ basis / len(basis), np.eye(len(a)), atol=1.e-5, rtol=1.e-5),
                   "Incompatible POD scaling, rank or padding")
        if native:
            _check("pod_basis" in anchor, "Native scoring needs the physical field dimension")
        q = len(anchor["pod_basis"]) if native else (.5 if flow else 1.)
        return cls(a, b, f, horizon=horizon, state_weight=q,
                   action_weight=b.shape[1] if native else .01, limit=limit,
                   timing="pre" if native else "post", device=device)

    def _tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float64, device=self.device)

    def _riccati(self):
        # Include a homogeneous coordinate. The intercept contributes both a
        # linear and a constant term to the value, including for a zero command.
        h, d, a = self.horizon, self.d, self.adim
        F = np.eye(d+1)
        F[:d, :d] = self._a
        G = np.zeros((d+1, a))
        G[:d] = self._b
        Q = self.state_weight * np.eye(d+1)
        Q[-1, -1] = 0.
        R = self.r * np.eye(a)
        P = np.zeros((h+1, d+1, d+1))
        K = np.zeros((h+1, a, d+1))
        max_cond, min_eval, max_radius = 0., math.inf, 0.
        for left in range(1, h+1):
            F[:d, -1] = self._bias[h-left] if self.scheduled else self._bias
            W = P[left-1] + Q if self.timing == "post" else P[left-1]
            H = _sym(R + G.T @ W @ G)
            lo, hi = _positive_definite(H, f"Riccati input Hessian at {left}")
            max_cond = max(max_cond, hi/lo)
            min_eval = min(min_eval, lo)
            K[left] = np.linalg.solve(H, G.T @ W @ F)
            closed = F - G @ K[left]
            max_radius = max(max_radius, _radius(closed[:-1, :-1]))
            # Closed-loop form avoids cancellation of two large PSD matrices.
            value = closed.T @ W @ closed + K[left].T @ R @ K[left]
            if self.timing == "pre":
                value += Q
            P[left] = _sym(value)
            low, high = _spectrum(P[left], f"Riccati value at {left}")
            if low < -1.e-10 * max(1., high):
                raise FloatingPointError(f"Indefinite value matrix at {left}")
        self.diagnostics = dict(horizon=h, timing=self.timing, scheduled_offset=self.scheduled,
                                state_weight=self.state_weight, action_weight=self.action_weight,
                                limit=self.limit, open_radius=_radius(self._a),
                                feedback_radius_first=_radius(closed[:-1, :-1]),
                                feedback_radius_max=max_radius, max_input_condition=max_cond,
                                min_input_eigenvalue=min_eval, max_value_coefficient=float(abs(P).max()),
                                max_gain_coefficient=float(abs(K).max()))
        self._p, self.P, self.K = P, self._tensor(P), self._tensor(K)

    def _remaining(self, left, lower=1):
        left = _count(left, "remaining", lower)
        _check(left <= self.horizon, "Remaining horizon outside fitted schedule")
        return left

    def _state(self, z):
        _check(isinstance(z, torch.Tensor) and z.ndim >= 1 and z.shape[-1] == self.d
               and z.is_floating_point(), "Expected floating POD state")
        _check(z.device == self.device, "Move the planner to the state device before use")
        return z.double()

    def value(self, z, remaining):
        """Unconstrained optimal remaining cost in fitted coordinates."""
        x = _augment(self._state(z))
        return _quadratic(x, self.P[self._remaining(remaining, 0)])

    def action(self, z, remaining):
        """Clipped first unconstrained action. This does not solve the box QP."""
        x = _augment(self._state(z))
        raw = -(x @ self.K[self._remaining(remaining)].T)
        return _mask(raw.clamp(-self.limit, self.limit), torch.isfinite(raw).all(-1, keepdim=True))

    def menu(self, estimate, direction, *, source="contrast"):
        """Accept one Causal.update output without stepping its memory twice.

        Only C and S supply POD estimates. Use the *executed* previous command
        in the caller's next update, whichever selection rule was applied.
        """
        _check(source in ("contrast", "state"), "A direct readout does not identify a POD state")
        z = self._state(estimate)
        _check(direction.shape == (*z.shape[:-1], self.adim) and direction.device == z.device
               and direction.is_floating_point(), "Incompatible command coordinates")
        bounded = -(self.limit / 1.2)*direction.clamp(-1.2, 1.2)
        proposal = _mask(bounded, torch.isfinite(direction).all(-1, keepdim=True))
        scales = torch.arange(5, device=z.device, dtype=z.dtype)[:, None]*.25
        return z, proposal.double().unsqueeze(-2)*scales

    def score(self, z, candidates, remaining, window=1, terminal="riccati"):
        """Score one supplied move then zeros up to a truncated terminal value.

        candidates has shape [*batch,candidates,action]. A callable terminal
        receives (predicted_state, periods_left) and returns one scalar per
        candidate. One invalid alternative invalidates that decision's panel.
        """
        left = self._remaining(remaining)
        length = min(_count(window, "window"), left)
        _check(terminal in ("riccati", "zero") or callable(terminal), "Unknown terminal")
        z = self._state(z)
        _check(candidates.ndim == z.ndim+1 and candidates.shape[:-2] == z.shape[:-1]
               and candidates.shape[-2] > 0 and candidates.shape[-1] == self.adim
               and candidates.device == z.device and candidates.is_floating_point(),
               "Expected a matching batch of candidate commands")
        u = candidates.double()
        # A float32 observer may clip to .3 and then promote to a float64
        # physics batch. Preserve that exact command without accepting .301.
        cap = max(self.limit, float(np.float32(self.limit)))
        valid = (u.abs() <= cap).all((-2, -1))
        x = z.unsqueeze(-2)
        cost = self.r * u.square().sum(-1)
        for j in range(length):
            f = self.f[self.horizon-left+j] if self.scheduled else self.f
            y = x @ self.A.T + f
            if j == 0:
                y = y + u @ self.B.T
            charge = y if self.timing == "post" else x
            cost = cost + self.state_weight * charge.square().sum(-1)
            x = y
        if left > length:
            if terminal == "riccati":
                cost = cost + self.value(x, left-length)
            elif callable(terminal):
                tail = terminal(x, left-length)
                _check(tail.shape == cost.shape, "Mismatched terminal value shape")
                cost = cost + tail
        valid = valid & torch.isfinite(cost).all(-1)
        return _mask(cost, valid[..., None])

    def _condense(self, left, length, pulse, terminal):
        """Exact quadratic in [z;1;u_0;...]. No relinearization inside the solve."""
        use_tail = terminal == "riccati" and left > length
        key = (length, pulse, left if use_tail or self.scheduled else 0, use_tail)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        n, a, dim = self.d+1, self.adim, self.adim*(1 if pulse else length)
        # Map the initial homogeneous state and planned controls to future states.
        X = np.eye(n, n+dim)
        objective = np.zeros((n+dim, n+dim))
        objective[n:, n:] = self.r * np.eye(dim)
        F = np.eye(n)
        F[:-1, :-1] = self._a
        for j in range(length):
            F[:-1, -1] = self._bias[self.horizon-left+j] if self.scheduled else self._bias
            Y = F @ X
            if j == 0 or not pulse:
                Y[:-1, n+j*a:n+(j+1)*a] += self._b
            charge = Y[:-1] if self.timing == "post" else X[:-1]
            objective += self.state_weight * (charge.T @ charge)
            X = Y
        if use_tail:
            objective += X.T @ self._p[left-length] @ X
        objective = _sym(objective)
        if not np.isfinite(objective).all():
            raise FloatingPointError("Nonfinite condensed cost")
        D, E, H = objective[:n, :n], objective[:n, n:], objective[n:, n:]
        mu, L = _positive_definite(H, "condensed input Hessian")
        # Solve the linear system once, with one RHS for each augmented state.
        free = -np.linalg.solve(H, E.T).T
        beta = (math.sqrt(L)-math.sqrt(mu))/(math.sqrt(L)+math.sqrt(mu))
        entry = (*(self._tensor(v.copy()) for v in (D, E, H, free)), L, beta)
        if len(self._cache) >= 32:
            self._cache.popitem(last=False)
        self._cache[key] = entry
        return entry

    @torch.no_grad()
    def joint(self, z, remaining, window=4, terminal="zero", steps=24, pulse=False):
        """Bounded linear planning with a projected accelerated solve.

        For pulse=True only the first move is optimized, all others are zero.
        gap bounds suboptimality over the optimized box for the fitted problem.
        """
        left = self._remaining(remaining)
        length = min(_count(window, "window"), left)
        steps = _count(steps, "steps", 0)
        _check(terminal in ("zero", "riccati"), "Use zero or Riccati terminal in a convex plan")
        x = _augment(self._state(z))
        D, E, H, free, L, beta = self._condense(left, length, pulse, terminal)
        constant = _quadratic(x, D)
        b = x @ E
        cap = self.limit
        candidate = (x @ free).clamp(-cap, cap)
        prev = candidate
        best = torch.zeros_like(candidate)
        # Use the improvement over zero when tracking the best iterate, to
        # avoid subtracting nearly equal terminal values in a common state.
        best_delta = torch.zeros_like(constant)
        valid = torch.isfinite(constant) & torch.isfinite(b).all(-1)
        first_bad = torch.where(valid, -1, 0)
        for i in range(steps+1):
            delta = (candidate * (candidate @ H + 2*b)).sum(-1)
            ok = torch.isfinite(delta)
            first_bad = torch.where(valid & ~ok, i, first_bad)
            valid = valid & ok
            better = delta < best_delta
            best = torch.where(better[..., None], candidate, best)
            best_delta = torch.where(better, delta, best_delta)
            if i < steps:
                y = candidate + beta*(candidate-prev)
                prev = candidate
                candidate = (y - (y @ H + b)/L).clamp(-cap, cap)
        cost = constant + best_delta
        grad = 2 * (best @ H + b)
        residual = 2*L*(best-(best-grad/(2*L)).clamp(-cap, cap)).abs().amax(-1)
        # max_{|v|<=cap} grad^T(best-v) is a certificate by convexity.
        gap = (grad * (best + cap*grad.sign())).sum(-1)
        finish = torch.isfinite(gap) & torch.isfinite(residual) & torch.isfinite(cost)
        first_bad = torch.where(valid & ~finish, steps, first_bad)
        valid = valid & finish
        actions = best.unflatten(-1, (-1, self.adim))
        if pulse and length > 1:
            actions = torch.cat((actions, x.new_zeros((*x.shape[:-1], length-1, self.adim))), dim=-2)
        return PlanResult(torch.where(valid[..., None, None], actions, 0.), _mask(cost, valid),
                          valid, _mask(residual, valid), _mask(constant, torch.isfinite(constant)),
                          _mask(gap, valid), steps, first_bad)


def optimize_true(objective: Callable[[torch.Tensor], torch.Tensor], initial: torch.Tensor,
                  limit, steps=6, lr=.1, pulse=False):
    """Local projected Adam for differentiable short simulator rollouts.

    objective([*batch, length, actions]) must return uncoupled SUM costs
    [*batch]. There are steps+1 objective and gradient evaluations, including
    the initial and final plans. Use identical objectives, limits, starts,
    windows and budgets when comparing a pulse to a joint plan. No global
    certificate. Pass an explicit feasible warm start, e.g. zero.
    """
    steps = _count(steps, "steps", 0)
    lr, cap = _positive(lr, "lr"), _positive(limit, "limit")
    _check(isinstance(initial, torch.Tensor) and initial.ndim >= 2 and min(initial.shape) > 0
           and initial.dtype in (torch.float32, torch.float64), "Expected a nonempty real control trajectory")
    seed = initial.detach()
    if pulse:
        seed = seed[..., :1, :]
    valid = torch.isfinite(seed).all((-1, -2))
    first_bad = torch.where(valid, -1, 0)
    current = torch.where(valid[..., None, None], seed.clamp(-cap, cap), 0.)
    m, v = torch.zeros_like(current), torch.zeros_like(current)
    best = torch.zeros_like(current)
    minimum = residual = None
    with torch.enable_grad():
        for i in range(steps+1):
            u = current.detach().requires_grad_(True)
            planned = torch.cat((u, torch.zeros_like(initial[..., 1:, :])), -2) if pulse else u
            cost = objective(planned)
            _check(cost.is_floating_point() and cost.shape == initial.shape[:-2]
                   and cost.device == initial.device, "Objective must return one cost per independent trajectory")
            g = torch.autograd.grad(cost.sum(), u)[0]
            cost = cost.detach()
            if i == 0:
                start = _mask(cost, valid & torch.isfinite(cost))
                minimum = torch.full_like(cost, torch.inf)
                residual = torch.full_like(cost, torch.nan)
            projected = (current - (current-g).clamp(-cap, cap)).abs().amax((-1,-2))
            ok = torch.isfinite(g).all((-1,-2)) & torch.isfinite(cost) & torch.isfinite(projected)
            first_bad = torch.where(valid & ~ok, i, first_bad)
            valid = valid & ok
            better = valid & (cost < minimum)
            best = torch.where(better[..., None, None], current, best)
            minimum = torch.where(better, cost, minimum)
            residual = torch.where(better, projected, residual)
            if i < steps:
                g = torch.where(valid[..., None, None], g, 0.)
                m = .9*m + .1*g
                v = .999*v + .001*g.square()
                scale = lr * math.sqrt(1.-.999**(i+1)) / (1.-.9**(i+1))
                raw = current - scale*m/(v.sqrt()+1.e-8)
                ok = torch.isfinite(raw).all((-1,-2)) & torch.isfinite(v).all((-1,-2))
                first_bad = torch.where(valid & ~ok, i+1, first_bad)
                valid = valid & ok
                current = torch.where(valid[..., None, None], raw.clamp(-cap, cap), 0.)
    if pulse:
        best = torch.cat((best, torch.zeros_like(initial[..., 1:, :])), dim=-2)
    return PlanResult(torch.where(valid[..., None, None], best, 0.), _mask(minimum, valid),
                      valid, _mask(residual, valid), start, None, steps, first_bad)


@torch.no_grad()
def shear_check(horizon=500, windows=(1, 2), steps=24, reference_steps=1024):
    """Deterministic, fully informed scalar experiment on the earlier shear.

    The model, forcing phase and exact current amplitude are known. Menu means
    five fractions of the exact box-constrained one-step optimum at the
    reached state. This is an engineering check of timing and constraints.
    """
    from pde_wm.wave10_forced import Q, R, LOAD, BOX

    h = _count(horizon, "horizon")
    _check(max(windows) <= h and len(windows) == len(set(windows)), "Invalid preview lengths")
    q, r, cap = map(float, (Q, R, BOX))
    loads = np.resize(np.array(LOAD, float), h)
    planner = LQPlan([[q]], [[1.]], loads[:, None], horizon=h, limit=cap,
                     state_weight=.5, action_weight=r)
    origin = torch.zeros(1, dtype=torch.float64)

    def evaluate(actions):
        # Separate scalar recurrence and costate. Includes the final debit.
        x, cost = 0., 0.
        states = []
        for a, load in zip(actions, loads, strict=True):
            x = q*x + load + a
            states.append(x)
            cost += .5*x*x + r*a*a
        adjoint, gap = 0., 0.
        for x, a in zip(reversed(states), reversed(actions), strict=True):
            adjoint = x + q*adjoint
            grad = 2*r*a + adjoint
            gap += grad*a + cap*abs(grad)
        return float(cost), float(gap)

    zero, _ = evaluate(np.zeros(h))
    ref = planner.joint(origin, h, h, terminal="zero", steps=reference_steps)
    ref_cost, ref_gap = evaluate(ref.actions[:, 0].numpy())
    if (not ref.valid or not math.isclose(ref_cost, float(ref.cost), abs_tol=1.e-9)
            or not math.isclose(ref_gap, float(ref.gap), abs_tol=1.e-8)):
        raise FloatingPointError("Reference and adjoint certificate disagree")
    entries = []
    for m in windows:
        for tail in ("zero", "riccati"):
            # At m=1 the continuous pulse and joint decision coincide.
            for kind in (("menu", "joint") if m == 1 else ("menu", "pulse", "joint")):
                controls, gaps = [], []
                x = origin
                for i in range(h):
                    left = h-i
                    if kind == "menu":
                        greedy = (-(q*x+loads[i])/(1+2*r)).clamp(-cap, cap)
                        candidates = torch.arange(5, dtype=x.dtype)[:, None]*.25*greedy
                        score = planner.score(x, candidates, left, window=m, terminal=tail)
                        if not score.isfinite().all():
                            raise FloatingPointError("Invalid shear candidate")
                        u = candidates[score.argmin()]
                    else:
                        result = planner.joint(x, left, m, tail, steps=steps, pulse=kind=="pulse")
                        if not result.valid:
                            raise FloatingPointError("Invalid constrained plan")
                        u = result.actions[0]
                        gaps.append(float(result.gap))
                    controls.append(float(u[0]))
                    x = q*x + loads[i] + u
                cost, _ = evaluate(controls)
                entries.append(dict(window=m, terminal=tail, mode=kind, cost=cost,
                                    gain=100*(1-cost/zero), mean_abs=float(np.mean(np.abs(controls))),
                                    max_inner_gap=max(gaps) if gaps else None))
    return dict(horizon=h, steps=steps, reference_steps=reference_steps, reference_cost=ref_cost,
                reference_gap=ref_gap, reference_gain=100*(1-ref_cost/zero), zero_cost=zero,
                policies=entries)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Check the known-load scalar control case.")
    parser.add_argument("--windows", nargs="+", type=int, default=[1,2])
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(shear_check(windows=args.windows, steps=args.steps), indent=2, allow_nan=False))
