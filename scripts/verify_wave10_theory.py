"""Independent CPU checks for W10-F. No datasets or trained weights are required.

The model's FP32 forward path is the subject of the check. Double precision
references reconstruct its equations from parameter tensors, without reusing
the model's operator, predictor, or linear solver helpers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pde_wm.models.route_b_ph_wm import (  # noqa: E402
    DissipativePortHamiltonianCell,
    NeuralKalmanBeliefFilter,
    fit_pod_dmdc_anchor,
)

F64 = torch.float64


def _mv(a, v):
    return (a @ v.unsqueeze(-1)).squeeze(-1)


def _solve(a, v):
    return torch.linalg.solve(a, v.unsqueeze(-1)).squeeze(-1)


def _energy(z):
    return 0.5 * z.square().sum(-1)


def _max_error(x, y):
    return float((x - y).detach().abs().max())


def _check(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def _make_cell(anchored):
    d, p, h = 11, 3, 0.2
    cell = DissipativePortHamiltonianCell(
        latent_dim=d, action_dim=p, dt_default=h, hidden_dim=16, rank=2,
        pod_anchored=anchored, gal_kj=2, gal_kr=1, track_cond=True,
    ).eval()
    if anchored:
        # Consistent inverse Cayley anchor with a nonzero explicit S_+ port.
        eye = torch.eye(d, dtype=F64)
        j = 0.12 * torch.randn(d, d, dtype=F64)
        j = j - j.T
        r = torch.diag(torch.linspace(cell.alpha_diss, 0.5, d, dtype=F64))
        s = torch.zeros_like(r)
        s[0, 0] = 0.63
        m = j - r + s
        g = 0.3 * torch.randn(d, p, dtype=F64)
        f = 0.1 * torch.randn(d, dtype=F64)
        den = eye - h * m / 2
        cell.set_linear_anchor({
            "a_lin": torch.linalg.solve(den, eye + h * m / 2),
            "b_lin": torch.linalg.solve(den, h * g),
            "f_lin": torch.linalg.solve(den, h * f),
            "j_base": j, "r_base": r, "s_pos": s, "g_base": g, "f_base": f,
            "z_norm_scale": torch.tensor(1.1), "z_scale": torch.tensor(2.5),
        })
        with torch.no_grad():
            # The default gal_wj is identically zero. Activate both residuals.
            cell.gal_wj.normal_(std=0.42)
            cell.gal_l1.normal_(std=0.08)
            cell.gal_l2.normal_(std=0.12)
    return cell.requires_grad_(False)


def _operators64(cell, anchor, u, w):
    """Return M0, U, V, R and b so M = M0 + U V^T, with batched U, V."""
    d = cell.latent_dim
    eye = torch.eye(d, dtype=F64)
    if cell.pod_anchored:
        m0 = cell.j_base.double() - cell.r_base.double()
        r = cell.r_base.double().expand(len(anchor), -1, -1)
        z = anchor / max(float(cell.z_norm_scale), 0.5)
        left, right = [], []
        for weight, p, q in zip(cell.gal_wj.double(), cell.gal_pj.double(), cell.gal_qj.double()):
            amp = (z @ weight)[:, None]
            left.extend([amp * p, -amp * q])
            right.extend([q, p])
        for weight, l1, l2 in zip(cell.gal_wr.double(), cell.gal_l1.double(), cell.gal_l2.double()):
            amp = (z @ weight).square()[:, None]
            left.extend([-amp * l1, -amp * l2])
            right.extend([l1, l2])
            r = r + amp[:, :, None] * (torch.outer(l1, l1) + torch.outer(l2, l2))
        left = torch.stack(left, -1)
        right = torch.stack(right, -1).expand(len(z), -1, -1)
        scale = max(float(cell.z_scale), 1.0)
        sat = (1 + anchor.square().sum(-1, keepdim=True).square() / scale**4) ** -0.25
        b = u @ cell.g_base.double().T + cell.f_base.double() + (sat * anchor) @ cell.s_pos.double().T
    else:
        # Legacy branch. Evaluate the network in FP64, outside _low_rank_factors.
        v = anchor
        for module in cell.op_net:
            if isinstance(module, torch.nn.LayerNorm):
                v = torch.nn.functional.layer_norm(
                    v, module.normalized_shape, module.weight.double(), module.bias.double(), module.eps,
                )
            elif isinstance(module, torch.nn.Linear):
                v = v @ module.weight.double().T + module.bias.double()
            else:
                _check(isinstance(module, torch.nn.SiLU), "Unexpected operator layer")
                v = v * v.sigmoid()
        rank = cell.rank
        k = d * rank
        a, b_, l, g, f = v.split([k, k, k, d * cell.action_dim, d], -1)
        a, b_, l = [0.5 * x.tanh().view(-1, d, rank) / math.sqrt(rank) for x in (a, b_, l)]
        left = torch.cat([a, -b_, -l], -1)
        right = torch.cat([b_, a, l], -1)
        m0 = -cell.alpha_diss * eye
        r = -m0 + l @ l.mT
        b = _mv(g.view(-1, d, cell.action_dim), u) + cell.m_env * f.tanh()
    return m0, left, right, r, b + cell.m_env * w.tanh()


def _step64(cell, z, u, w, h):
    if cell.pod_anchored:
        pred = z @ cell.a_lin.double().T + u @ cell.b_lin.double().T + cell.f_lin.double()
        pred = pred + h * cell.m_env * w.tanh()
        if abs(h - cell.dt_default) > 1e-6:
            pred = z + (h / max(cell.dt_default, 1e-6)) * (pred - z)
    else:
        m0, left, right, _, b = _operators64(cell, z, u, w)
        pred = z + h * (_mv(m0 + left @ right.mT, z) + b)
    anchor = (z + pred) / 2
    m0, left, right, r, b = _operators64(cell, anchor, u, w)
    m = m0 + left @ right.mT
    eye = torch.eye(cell.latent_dim, dtype=F64)
    t = h / 2
    rhs = z + t * _mv(m, z) + h * b
    direct = _solve(eye - t * m, rhs)
    # General Woodbury version. The base matrix need not be a scalar.
    base = eye - t * m0
    x0 = _solve(base, rhs)
    x1 = torch.linalg.solve(base, left)
    schur = torch.eye(left.shape[-1], dtype=F64) - t * right.mT @ x1
    woodbury = x0 + t * _mv(x1, _solve(schur, _mv(right.mT, x0)))
    return direct, woodbury, anchor, m, r, b


def verify_solvers(seed=1042, anchored=True, h=0.2):
    """Check the actual solver, including action derivatives, against two independent solves."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cell = _make_cell(anchored)
        z = torch.randn(7, cell.latent_dim) * torch.linspace(0.1, 2.0, 7)[:, None]
        u = torch.empty(7, cell.action_dim).uniform_(-1.2, 1.2).requires_grad_()
        w = torch.randn_like(z) * 0.3
        observed, aux = cell.forward_step(z, u, dt=h, w_dist=w, return_aux=True)
        plain, _ = cell.forward_step(z, u, dt=h, w_dist=w, return_aux=False)
        z64, u64, w64 = z.double(), u.detach().double().requires_grad_(), w.double()
        ref, wb, za, m, r, b = _step64(cell, z64, u64, w64, h)
        bar = (ref + z64) / 2
        dh = _energy(ref) - _energy(z64)
        rhs = h * (bar * (b - _mv(r, bar))).sum(-1)
        obs_bar = (observed.double() + z64) / 2
        obs_dh = _energy(observed.double()) - _energy(z64)
        obs_rhs = h * (obs_bar * (b - _mv(r, obs_bar))).sum(-1)
        # Negative control: the operator evaluated at the true midpoint is a different equation.
        mb, lb, rb, _, bb = _operators64(cell, bar, u64, w64)
        wrong = ref - z64 - h * (_mv(mb + lb @ rb.mT, bar) + bb)
        grad = torch.autograd.grad(_energy(observed).sum(), u)[0]
        grad64 = torch.autograd.grad(_energy(ref).sum(), u64, retain_graph=True)[0]
        grad_wb = torch.autograd.grad(_energy(wb).sum(), u64)[0]
        torch.testing.assert_close(plain, observed, atol=0, rtol=0)
        torch.testing.assert_close(ref, wb, atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(ref - z64, h * (_mv(m, bar) + b), atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(dh, rhs, atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(grad64, grad_wb, atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(observed.double(), ref, atol=3e-6, rtol=4e-6)
        torch.testing.assert_close(grad.double(), grad64, atol=5e-6, rtol=5e-6)
        torch.testing.assert_close(obs_dh, obs_rhs, atol=2e-5, rtol=5e-6)
        if anchored:
            torch.testing.assert_close(aux["b_norm_sq_sample"].double(), b.square().sum(-1), rtol=3e-6, atol=3e-6)
        _check(float(aux["singular_fallback"]) == 0, "Unexpected regularized solve")
        _check(_max_error(wrong, 0) > 1e-7, "Inactive anchor negative control")
        _check((torch.linalg.eigvalsh(r) >= cell.alpha_diss - 1e-7).all(), "Loss of coercivity")
        _check((obs_dh <= h * b.square().sum(-1) / (4 * cell.alpha_diss) + 2e-5).all(), "Bound failed")
        return {
            "seed": seed, "h": h, "batch": len(z),
            "production": "anchored_dense" if anchored else "unanchored_woodbury",
            "state_direct_vs_woodbury_fp64": _max_error(ref, wb),
            "state_actual_vs_direct": _max_error(observed, ref),
            "gradient_actual_vs_direct": _max_error(grad, grad64),
            "power_direct_fp64": _max_error(dh, rhs),
            "power_actual_vs_reference": _max_error(obs_dh, obs_rhs),
            "operator_at_midpoint_wrong_residual": _max_error(wrong, 0),
            "anchor_minus_midpoint": _max_error(za, bar),
            "aux_power_residual_batch_mean": float(aux["power_residual"].detach()),
        }


def _fit_counterexample(h, alpha):
    """Construct the two-mode anchor by the production ridge fit, including POD scaling."""
    d = 1 + h * alpha / 2
    a, b = (2 - d) / d, h / d
    # Orthogonal, centered columns with distinct squared norms avoid a POD tie.
    norm2 = torch.tensor([4.0, 2.0], dtype=F64)
    z = torch.zeros(8, 2, dtype=F64)
    z[:4] = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1]]) * (norm2 / 2).sqrt()
    u = z.roll(4, 0)
    ridge = 1e-4
    z_next = (1 + ridge / norm2) * (a * z + b * u)
    fields = math.sqrt(2) * torch.stack((z, z_next), 1).unsqueeze(2)
    anchor = fit_pod_dmdc_anchor(
        fields, u[:, None], lambda x: x.flatten(1), latent_dim=2, noise_std=0.02,
        dt_default=h, alpha_diss=alpha, ridge=ridge,
    )
    # Eigenvector signs are arbitrary. Compensate for any sign in the action basis.
    signs = anchor["pod_basis"].diagonal().sign()
    eye = torch.eye(2)
    torch.testing.assert_close(anchor["a_lin"], a * eye)
    torch.testing.assert_close(anchor["b_lin"], b * signs.diag())
    torch.testing.assert_close(anchor["g_base"], signs.diag())
    torch.testing.assert_close(anchor["r_base"], alpha * eye)
    for name in ("j_base", "s_pos", "f_lin", "f_base"):
        torch.testing.assert_close(anchor[name], torch.zeros_like(anchor[name]), atol=1e-7, rtol=0)
    cell = DissipativePortHamiltonianCell(
        latent_dim=2, action_dim=2, dt_default=h, alpha_diss=alpha, pod_anchored=True,
        gal_kj=1, gal_kr=1, s_pos_placement="explicit", s_pos_saturate=True,
    ).eval().requires_grad_(False)
    cell.set_linear_anchor(anchor)
    for param in cell.parameters():
        param.zero_()
    cell.gal_wj[0, 0] = d * cell.z_norm_scale / (h / 2)
    cell.gal_pj[0, 1] = 1
    cell.gal_qj[0, 0] = 1
    return cell, signs


def theta_bound(theta, c):
    """Sharp frozen-operator norm bound for h * alpha = c > 0."""
    return max(abs(1 - (1 - theta) * c) / (1 + theta * c), (1 - theta) / theta)


def verify_counterexample(steps=4096):
    """Bounded constant input, increasing energy in the actual anchored pH cell."""
    h, alpha, amp = 0.2, 0.02, 0.52
    t, d = h / 2, 1 + h * alpha / 2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1042)
        cell, signs = _fit_counterexample(h, alpha)
    amplitudes = (amp, 2*alpha)
    u = torch.tensor([[0.0, value] for value in amplitudes]) * signs
    z = torch.tensor([[3.0, 1.0]] * 2)
    trajectories = [(3.0, t*(value-alpha)) for value in amplitudes]
    signed_defect = [0.0, 0.0]
    absolute_defect = [0.0, 0.0]
    max_raw_excess = [0.0, 0.0]
    max_scaled_defect = [0.0, 0.0]
    theta = 0.501
    q = theta_bound(theta, h * alpha)
    modified = complex(3, 1)
    max_power = max_state_error = max_theta_power = 0.0
    rows = []
    for k in range(1, steps + 1):
        previous = z.tolist()
        z, aux = cell.forward_step(z, u)
        line = {"step": k}
        for i, value in enumerate(amplitudes):
            g = t * (value - alpha)
            x, s = trajectories[i]
            den = d**2 + x**2
            x, s = -x * (1 + 2*s / den), 2*g - (1 - 2*d / den) * s
            trajectories[i] = x, s
            lower = 9 + 8*g * 9 / (d**2 + 9) * (k // 2)
            _check(0 <= s <= 2*g and x*x >= lower, "Counterexample invariant failed")
            y = s + 1 - g
            upper = 5 + k * h * value**2 / (4*alpha)
            x_obs, y_obs = z[i].tolist()
            observed_h = (x_obs**2 + y_obs**2)/2
            exact_h = (x*x + y*y)/2
            _check(exact_h <= upper + 1e-10, "Analytic finite-time bound")
            # Near the sharp case, rounding can put an FP32 trajectory *above* the
            # exact-real-arithmetic bound. Account for each signed power defect.
            x0, y0 = previous[i]
            bx, by = (x0+x_obs)/2, (y0+y_obs)/2
            h0 = (x0**2 + y0**2)/2
            defect = observed_h - h0 - h * (-alpha*(bx*bx + by*by) + value*by)
            signed_defect[i] += defect
            absolute_defect[i] += abs(defect)
            max_raw_excess[i] = max(max_raw_excess[i], observed_h - upper)
            max_scaled_defect[i] = max(max_scaled_defect[i], abs(defect)/max(1, h0, observed_h))
            _check(math.isfinite(observed_h) and observed_h <= upper + signed_defect[i] + 1e-9,
                   "FP32 residual-adjusted bound")
            _check(x_obs**2 >= lower - 1e-4, "Production trajectory lost predicted growth")
            max_state_error = max(max_state_error, abs(x_obs-x), abs(y_obs-y))
            line[f"B={value}"] = {
                "H_lower": lower / 2, "H_actual_fp32": observed_h, "H_recurrence_fp64": exact_h,
                "H_upper_exact_arithmetic": upper, "fraction_of_allowed_growth_fp64": (exact_h-5)/(upper-5),
                "cumulative_signed_power_defect_fp32": signed_defect[i],
            }
        max_power = max(max_power, float(aux["power_residual"]))
        # Alternate theta solve against exactly the same frozen-coefficient prescription.
        old = modified
        m = complex(-alpha, old.real / t)
        modified = ((1 + (1-theta)*h*m) * old + h*amp*1j) / (1 - theta*h*m)
        stage = (1-theta)*old + theta*modified
        predicted = h * (-alpha * abs(stage)**2 + amp * stage.imag) - (theta-0.5)*abs(modified-old)**2
        max_theta_power = max(max_theta_power, abs((abs(modified)**2 - abs(old)**2)/2 - predicted))
        _check(abs(modified) <= q * abs(old) + h * amp / (1 + theta*h*alpha) + 1e-12, "Theta bound")
        if k in {1, 2, 20, 50, 100, 200, 500, 1000, 2000, 4000, steps}:
            line[f"B={amp}"]["H_theta_fp64"] = abs(modified)**2 / 2
            rows.append(line)
    _check(max_state_error < 0.01, "Production recurrence differs from analytic example")
    _check(max(max_scaled_defect) < 32 * torch.finfo(torch.float32).eps, "Large relative power defect")
    _check(max_theta_power < 1e-10, "Theta power balance")
    return {
        "fixture": "synthetic ridge fit, hand-set Galerkin parameters", "h": h, "alpha": alpha,
        "constant_actions_in_reference_basis": [[0.0, v] for v in amplitudes], "steps": steps,
        "max_abs_fp32_vs_scalar_recurrence": max_state_error,
        "max_fp32_excess_above_unadjusted_bound": max_raw_excess,
        "sum_abs_fp32_power_defect": absolute_defect,
        "max_scaled_fp32_power_defect": max_scaled_defect,
        "max_fp32_aux_batch_mean_power_residual": max_power,
        "theta_intervention": theta, "theta_q": q, "max_fp64_theta_power_residual": max_theta_power,
        "checkpoints": rows,
    }


def verify_contraction(seed=1042):
    """Nonnormal matrices and scale variation test the bounds without eigenvalue shortcuts."""
    rng = torch.Generator().manual_seed(seed)
    eye = torch.eye(5, dtype=F64)
    largest_excess = -math.inf
    cases = 0
    for h in (0.02, 0.2, 1.0, 4.0):
        for alpha in (0.02, 1.0):
            for theta in (0.5, 0.501, 0.7, 1.0):
                for scale in (0.0, 0.1, 2.0, 1e3):
                    j, l = torch.randn((2, 5, 5), generator=rng, dtype=F64)
                    m = scale * (j - j.T - l @ l.T) - alpha * eye
                    cmat = torch.linalg.solve(eye - theta*h*m, eye + (1-theta)*h*m)
                    q = theta_bound(theta, h*alpha)
                    if theta == 0.5:
                        cap = float(torch.linalg.matrix_norm(m, ord=2))
                        q = math.sqrt(max(0.0, 1 - 2*h*alpha/(1+h*cap/2)**2))
                    largest_excess = max(largest_excess, float(torch.linalg.matrix_norm(cmat, ord=2)) - q)
                    cases += 1
    _check(largest_excess < 1e-11, "Contraction bound failed")
    return {"seed": seed, "cases": cases, "largest_spectral_norm_minus_bound": largest_excess}


def verify_assimilation():
    """Compare masked filter means and covariances to visible-coordinate calculations."""
    filt = NeuralKalmanBeliefFilter(obs_dim=2, latent_dim=3, pod_anchored=True, huber_innov=True)
    a = torch.tensor([[0.9, 0.1, 0.0], [0.0, 0.8, 0.1], [0.1, 0.0, 0.7]], dtype=F64)
    eye = torch.eye(3, dtype=F64)
    c = torch.tensor([[1.0, 0.3, 0.0], [0.2, -0.4, 0.9]], dtype=F64)
    q = 0.01 * eye
    r = torch.tensor([[0.1, 0.04], [0.04, 0.3]], dtype=F64)
    p0 = torch.diag(torch.tensor([0.8, 0.4, 0.3], dtype=F64))
    filt.set_linear_anchor({
        "c_site": c, "a_lin": a, "r_obs_cov": r, "r_obs_var": r.diagonal(), "q_cov": q, "p0_cov": p0,
    })
    z = torch.tensor([[1.0, 0.0, 0.1]] * 4, dtype=F64)
    p = (a @ p0 @ a.T) + q
    y = torch.tensor([[4., 3.], [0., 0.], [0., 1.], [0., 0.]], dtype=F64)
    masks = torch.tensor([[1, 1], [1, 0], [0, 1], [0, 0]], dtype=torch.bool)
    max_mu = max_cov = max_power = 0.0
    signs = []
    for mode in ("kalman", "diag_r_kalman", "fixed_gain_anchored"):
        filt.filter_mode = mode
        mu, cov = filt.assimilate_step_anchored(
            z.float(), p0.expand(4, -1, -1).float(), torch.zeros(4, 1), y.float(), masks.float(),
        )
        for i, mask in enumerate(masks):
            cv = c[mask]
            rv = (r.diag().diag() if mode == "diag_r_kalman" else r)[mask][:, mask]
            if mode == "fixed_gain_anchored":
                k = filt.k_fixed.double()[:, mask]
                expected_p = p0
            else:
                k = torch.linalg.solve(cv @ p @ cv.T + rv, cv @ p).T
                expected_p = p - k @ cv @ p
            delta = k @ (y[i, mask] - cv @ z[i])
            max_mu = max(max_mu, _max_error(mu[i], z[i] + delta))
            max_cov = max(max_cov, _max_error(cov[i], expected_p))
            dh = _energy(mu[i].double()) - _energy(z[i])
            max_power = max(max_power, _max_error(dh, z[i] @ delta + _energy(delta)))
            if mode == "kalman":
                signs.append(float(dh))
        torch.testing.assert_close(mu[-1], z[-1].float(), rtol=0, atol=0)
        _check((torch.linalg.eigvalsh(cov) >= -1e-7).all(), "Joseph update lost PSD")
    _check(max_mu < 2e-6 and max_cov < 2e-6 and max_power < 5e-6, "Filter mismatch")
    _check(min(signs) < 0 < max(signs), "Both signs of energy transfer should occur")
    return {
        "cases": 12, "max_mean_error": max_mu, "max_cov_error": max_cov,
        "max_power_error": max_power, "adaptive_dH_full_first_second_blackout": signs,
    }


def verify_estimation_reversal():
    """Same linear model, observations and planner. Evaluate a single synthetic realization."""
    filt = NeuralKalmanBeliefFilter(obs_dim=1, latent_dim=2, pod_anchored=True)
    a = 0.9 * torch.eye(2, dtype=F64)
    c = torch.tensor([[0., 1.]], dtype=F64)
    r = torch.tensor([[0.05]], dtype=F64)
    p0 = torch.tensor([[0.5, -0.1], [-0.1, 0.95]], dtype=F64)
    p_ss = torch.tensor([[0.1, 0.1/19], [0.1/19, 0.05/19]], dtype=F64)
    p_post = p_ss - p_ss @ c.T @ torch.linalg.solve(c @ p_ss @ c.T + r, c @ p_ss)
    q = p_ss - a @ p_post @ a.T
    _check((torch.linalg.eigvalsh(q) > 0).all(), "Invalid process covariance")
    filt.set_linear_anchor({"c_site": c, "a_lin": a, "r_obs_cov": r, "q_cov": q, "p0_cov": p0})
    z_star = torch.tensor([0.1, 1.0], dtype=F64)
    y = (c @ z_star).view(1, 1).float()
    rec = {}
    estimates = []
    for mode in ("kalman", "fixed_gain_anchored"):
        filt.filter_mode = mode
        mu, _ = filt.init_belief_anchored(y, torch.ones_like(y))
        estimate = mu[0].double()
        estimates.append(estimate)
        control = -0.9 * estimate[0] / 1.01
        predicted_next = a @ z_star
        j0 = predicted_next.square().sum()
        cost = (predicted_next[0]+control)**2 + predicted_next[1]**2 + 0.01*control**2
        j_opt = j0 - (0.9*z_star[0])**2 / 1.01
        regret = cost - j_opt
        expected = (0.9*(estimate[0]-z_star[0]))**2 / 1.01
        torch.testing.assert_close(regret, expected, atol=1e-14, rtol=1e-13)
        rec[mode] = {
            "posterior": estimate.tolist(), "l2": float((estimate-z_star).norm()),
            "control": float(control), "gain_pct": float(100 * (j0-cost) / j0), "regret": float(regret),
        }
    adaptive, fixed = estimates
    torch.testing.assert_close(adaptive, torch.tensor([-0.1, 0.95], dtype=F64))
    torch.testing.assert_close(fixed, torch.tensor([0.1, 0.05], dtype=F64))
    _check(rec["kalman"]["l2"] < rec["fixed_gain_anchored"]["l2"], "Reversal missing")
    _check(rec["kalman"]["gain_pct"] < 0 < rec["fixed_gain_anchored"]["gain_pct"], "Reversal missing")
    # The conditional covariance comparison is over the assumed population, unlike this realization.
    s = c @ p0 @ c.T + r
    k_star = torch.linalg.solve(s, c @ p0).T
    decision_weight = torch.diag(torch.tensor([0.9**2/1.01, 0.0], dtype=F64))
    def risk(k):
        residual = torch.eye(2, dtype=F64) - k @ c
        return torch.trace(decision_weight @ (residual @ p0 @ residual.T + k @ r @ k.T))
    diff = filt.k_fixed.double() - k_star
    excess = risk(filt.k_fixed.double()) - risk(k_star)
    torch.testing.assert_close(excess, torch.trace(decision_weight @ diff @ s @ diff.T), atol=1e-14, rtol=1e-13)
    _check(excess > 0, "Correctly specified adaptive moments should minimize expected risk")
    rec["fixed_minus_kalman_expected_weighted_risk_under_assumed_moments"] = float(excess)
    return rec


def verify_overoptimization():
    """Exact stable scalar pH predictor with deliberately wrong input sign, real MPC implementation."""
    from pde_wm.planners.latent_mpc import GradientHybridLatentMPC

    cell = DissipativePortHamiltonianCell(
        latent_dim=1, action_dim=1, dt_default=0.2, pod_anchored=True, zero_residual=True,
    ).eval().requires_grad_(False)
    cell.set_linear_anchor({
        "a_lin": torch.tensor([[0.9]]), "b_lin": torch.tensor([[-1.0]]),
        "r_base": torch.tensor([[10.0/19]]), "g_base": torch.tensor([[-100.0/19]]),
    })
    def rollout(z, actions):
        return cell.forward_step(z, actions[:, 0], return_aux=False)[0][:, None]
    rows = []
    initial = torch.ones(1, 1)
    for steps in (1, 2, 5, 10, 20, 40):
        planner = GradientHybridLatentMPC(
            action_dim=1, horizon=1, cem_samples=0, cem_iters=0,
            grad_steps=steps, grad_lr=0.02, action_bound=1.2, action_weight=0.01,
        )
        act, _ = planner.plan_step(initial, rollout_fn=rollout)
        u = float(act.item())
        estimated = float(rollout(initial, act[:, None]).square().item()) + 0.01*u*u
        realized = (0.9+u)**2 + 0.01*u*u
        _check(abs(estimated - ((0.9-u)**2 + 0.01*u*u)) < 3e-7, "Scalar model mismatch")
        if rows:
            _check(estimated < rows[-1]["predicted"] and realized > rows[-1]["true"], "Trend changed")
        rows.append({"steps": steps, "action": u, "predicted": estimated, "true": realized})
    return rows


def run_verification():
    hashes = {}
    for rel in ("pde_wm/models/route_b_ph_wm.py", "pde_wm/planners/latent_mpc.py",
                "scripts/verify_wave10_theory.py"):
        hashes[rel] = hashlib.sha256((ROOT / rel).read_text(encoding="utf-8").encode()).hexdigest()
    return {
        "scope": "synthetic numerical verification only", "torch": str(torch.__version__),
        "device": "cpu", "source_sha256_lf": hashes,
        "solves": [
            verify_solvers(seed, anchored, h)
            for seed in (1042, 1043, 1044) for anchored in (True, False) for h in (0.2, 0.08)
        ],
        "counterexample": verify_counterexample(), "contraction": verify_contraction(),
        "assimilation": verify_assimilation(), "reversal": verify_estimation_reversal(),
        "scalar_wrong_input_sign": verify_overoptimization(),
    }


def write_figure(result, path):
    """Plot only the synthetic checks. Each dot is an archived observation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    fig.subplots_adjust(left=0.076, right=0.98, bottom=0.19, top=0.78, wspace=0.26)
    ink, slate, blue, rust = "#152E42", "#516474", "#007B83", "#B34421"
    fig.text(0.03, 0.935, "Synthetic checks  /  two limits of latent guarantees",
             fontsize=15, weight="bold", color=ink)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B7C5CD")
        ax.tick_params(colors=slate, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2EAED", linewidth=0.7)
    rows = result["counterexample"]["checkpoints"]
    steps = [r["step"] for r in rows]
    left.set_title("A   Constant input, growing latent energy", color=ink, loc="left", pad=12, fontsize=12)
    for metric, label, color, style in (
        ("H_upper_exact_arithmetic", "Finite-time upper bound", slate, "--"),
        ("H_actual_fp32", "Cayley, production FP32", rust, "o-"),
        ("H_theta_fp64", r"Modified $\theta=0.501$, FP64", blue, "s-"),
    ):
        left.plot(steps, [r["B=0.52"][metric] for r in rows], style,
                  lw=1.9, ms=3.7, label=label, color=color)
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set_xticks([1, 4, 16, 64, 256, 1024, 4096], ["1", "4", "16", "64", "256", "1024", "4096"])
    left.set_xlabel("Transition count", color=ink)
    left.set_ylabel(r"$H(z)$  (log scale)", color=ink)
    left.legend(loc="upper left", frameon=False, fontsize=9)
    rows = result["scalar_wrong_input_sign"]
    right.set_title("B   MPC with a reversed input sign", color=ink, loc="left", pad=12, fontsize=12)
    for metric, label, color, style in (
        ("true", "Plant", rust, "o-"), ("predicted", "World model", blue, "s-"),
    ):
        right.plot([r["steps"] for r in rows], [r[metric] for r in rows], style,
                   lw=1.9, ms=4.4, label=label, color=color)
    right.axhline(0.81, color=slate, ls="--", lw=1.1, label="Zero action")
    right.set_xticks([1, 5, 10, 20, 30, 40])
    right.set_ylim(0, 2.45)
    right.set_xlabel("Gradient steps per plan", color=ink)
    right.set_ylabel("One-step cost", color=ink)
    right.legend(loc="upper left", frameon=False, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write JSON instead of printing to stdout")
    parser.add_argument("--figure", type=Path, help="Optional synthetic diagnostic plot (matplotlib)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    verification = run_verification()
    result = json.dumps(verification, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
        print(f"Verified. Wrote {args.output}")
    else:
        print(result)
    if args.figure:
        write_figure(verification, args.figure)
