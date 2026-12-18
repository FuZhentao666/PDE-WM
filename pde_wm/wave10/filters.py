"""Frozen anchored filter interventions and the classical comparator."""
from __future__ import annotations

import torch

from .bank import finite


def norm(x):
    return x.flatten(1).norm(dim=-1)


def trace(p):
    return p.diagonal(dim1=-2, dim2=-1).sum(-1)


def projections(anc, horizon=6):
    """Map initial state errors to action-dependent cost errors for the linear anchor."""
    a, b = anc["a_lin"], anc["b_lin"]
    d, m = b.shape
    f, g = torch.eye(d, dtype=a.dtype, device=a.device), a.new_zeros(d, m*horizon)
    weight = g.T.contiguous().clone()
    for t in range(horizon):
        f, g = a @ f, a @ g
        g[:, t*m:(t+1)*m] += b
        weight += g.T @ f
    return weight


def kalman(prior, p, y, mask, c, r, eye):
    cm = mask.unsqueeze(-1) * c.unsqueeze(0)
    pc = torch.bmm(p, cm.transpose(-1, -2))
    rm = r.unsqueeze(0) * (mask[:, :, None] * mask[:, None, :])
    s = torch.bmm(cm, pc) + rm + torch.diag_embed(1. - mask)
    innov = (y - prior @ c.T) * mask
    rhs = torch.cat([pc.transpose(-1, -2), innov.unsqueeze(-1)], -1)
    sol = torch.linalg.solve(s, rhs)
    gain = sol[:, :, :-1].transpose(-1, -2)
    ikc = eye.unsqueeze(0) - torch.bmm(gain, cm)
    post = torch.bmm(torch.bmm(ikc, p), ikc.transpose(-1, -2)) + torch.bmm(
        torch.bmm(gain, rm), gain.transpose(-1, -2))
    return gain, .5 * (post + post.transpose(-1, -2)), innov, sol[:, :, -1], s


class FrozenFilter:
    """An adaptive shadow covariance, identical for every interpolation coefficient.

    K_fixed is the trained anchor's cached 200-iteration DARE gain. For partial
    masks its missing columns are set to zero, as in the original update.
    The shadow P is a design quantity, not a calibrated posterior under mixing.
    """
    def __init__(self, model, mode="adaptive", calibrated=None, observer=None):
        if model.use_disturbance_port or model.obs_pred_head is not None or not model.pod_anchored:
            raise ValueError("Only anchored comparisons without a disturbance network")
        self.net, self.f, self.mode = model, model.belief_filter, mode
        self.calibrated = calibrated
        self.observer = observer
        if observer is not None:
            # Minimum norm change that replaces the actuator coordinates only.
            direction = observer.observer.direction.double()
            if direction.shape[0] != self.f.a_lin.shape[0]:
                raise ValueError("A model update requires a POD observer")
            self.embed = torch.linalg.pinv(direction).float()
        self.z = self.p = None
        self.W = projections(dict(a_lin=self.f.a_lin, b_lin=self.f.b_lin))

    @torch.no_grad()
    def update(self, k, y, m, previous, true=None):
        b, f = len(y), self.f
        init = k == 0 or self.mode == "no_history"
        if init:
            prior = f.mu0_prior.expand(b, -1)
            p = f.p0_cov.expand(b, -1, -1)
        else:
            prior = self.net.dynamics.forward_step(self.z, previous, return_aux=False)[0]
            p = f.a_lin @ self.p @ f.a_lin.T + f.q_cov.unsqueeze(0)
            p = .5 * (p + p.transpose(-1, -2))
        gain, p2, nu, whitened, s = kalman(prior, p, y, m, f.c_site, f.r_obs_cov, f.eye_lat)
        kg = f.k_fixed.expand(b, -1, -1) * m[:, None, :]
        ad = torch.bmm(gain, nu.unsqueeze(-1)).squeeze(-1)
        fx = nu @ f.k_fixed.T
        lam = nu.new_ones(b)
        nis = (nu * whitened).sum(-1)
        mode = self.mode
        if mode == "fixed" or (mode == "fixed0" and not k) or (mode == "adaptive0" and k):
            lam.zero_()
        elif mode.startswith("mix"):
            lam.fill_(float(mode[3:]))
        elif mode == "clip":
            # Winsorize mean correction in units of each innovation's predicted std.
            limit = 2.5 * s.diagonal(dim1=-2, dim2=-1).clamp_min(1e-9).sqrt()
            ad = torch.bmm(gain, nu.clamp(-limit, limit).unsqueeze(-1)).squeeze(-1)
        elif mode in ("no_update", "alternate"):
            if k and (mode == "no_update" or k % 2):
                ad.zero_()
                gain.zero_()
                p2 = p
        elif mode == "projection":
            if true is None:
                raise ValueError("The projection oracle requires privileged x_t")
        elif self.calibrated is not None:
            lam = self.calibrated(prior, p, nu, nis, m, gain, ad, fx, k)
        elif mode in ("observer", "subspace"):
            if self.observer is None:
                raise ValueError("The causal observer must be trained before use")
        elif mode not in ("adaptive", "fixed0", "adaptive0", "no_history"):
            raise ValueError(mode)
        if not ((lam >= 0.) & (lam <= 1.)).all():
            raise ValueError("Filter weight outside [0, 1]")
        # Explicit endpoints avoid cancellation and keep the original operation order.
        corr = torch.where((lam == 1)[:, None], ad,
                           torch.where((lam == 0)[:, None], fx, lam[:, None]*ad + (1.-lam[:, None])*fx))
        post = prior + corr
        if mode == "projection":
            post = self.net.encode_privileged(true)
        if mode in ("observer", "subspace"):
            estimate, predicted = self.observer.update(k, y, m, previous)
            if mode == "observer":
                post = estimate
            else:
                post = post + (predicted-post @ self.observer.observer.direction) @ self.embed
        effective = lam[:, None, None]*gain + (1.-lam[:, None, None])*kg
        prev_h = .5 * self.z.square().sum(-1) if self.z is not None else .5 * prior.square().sum(-1)
        hp = .5 * prior.square().sum(-1)
        delta = .5 * post.square().sum(-1) - hp
        aux = dict(innovation=norm(nu), nis=nis, gain=norm(effective), gain_difference=norm(gain-kg),
                   covariance_prior=trace(p), covariance=trace(p2), correction=norm(post-prior),
                   prior_norm=norm(prior), posterior_norm=norm(post), dH_prop=hp - prev_h,
                   dH_assim=delta, mixing=lam, prior=prior, posterior=post, mask=m.mean(-1),
                   covariance_finite=finite(p2))
        aux["dH_reset"] = aux["dH_prop"] if init else torch.zeros_like(hp)
        if init:
            aux["dH_prop"] = torch.zeros_like(hp)
        self.z, self.p = post, p2
        return post, aux


class ClassicalFilter:
    """Wave-9 DMDc KF and finite-horizon LQR, aligning states before x_{k+1}."""
    def __init__(self, spec):
        self.c = spec
        self.z = self.p = None

    @torch.no_grad()
    def update(self, k, y, mask, previous):
        spec = self.c
        a, b, c = spec["A"], spec["B"], spec["C"]
        y, mask = y.double(), mask.double()
        if k == 0:
            z = spec["init_mean"].expand(len(y), -1).clone()
            p = spec["prior"].expand(len(y), -1, -1).clone()
        else:
            z = self.z @ a.T + previous.double() @ b.T + spec["f"]
            p = a @ self.p @ a.T + spec["W"]
        cm = mask[:, :, None] * c.unsqueeze(0)
        pc = p @ cm.transpose(1, 2)
        s = cm @ pc + torch.diag(spec["var"]) + torch.diag_embed(1. - mask)
        gain = torch.linalg.solve(s, pc.transpose(1, 2)).transpose(1, 2)
        nu = y - (z @ c.T)*mask
        post = z + (nu[:, None, :] @ gain.transpose(1, 2)).squeeze(1)
        prev = z if self.z is None else self.z
        self.p, self.z = p - gain @ cm @ p, post
        act = (-(post @ spec["K0"].T + spec["bias0"])).clamp(-1.2, 1.2).float()
        aux = dict(innovation=norm(nu), gain=norm(gain), covariance=trace(self.p),
                   covariance_prior=trace(p), prior_norm=norm(z), posterior_norm=norm(post),
                   dH_prop=.5*(z.square()-prev.square()).sum(-1),
                   dH_assim=.5*(post.square()-z.square()).sum(-1), mask=mask.mean(-1),
                   prior=z, posterior=post, covariance_finite=finite(self.p))
        return act, aux
