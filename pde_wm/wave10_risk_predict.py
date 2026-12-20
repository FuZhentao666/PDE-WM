"""Causal sensor forecasts and grouped one-sided residual checks for Wave-10.

The calling protocol owns the split and the time boundaries on feature access.
Training is float64 CPU. Frozen inference has no training or batch statistics.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import torch


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _array(x):
    if torch.is_tensor(x):
        x = x.detach().double().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _finite(x, name):
    _require(np.isfinite(x).all(), name + " contains nonfinite entries")
    return x


def _matrix(x):
    x = _array(x)
    _require(x.ndim == 2 and min(x.shape) > 0, "Expected nonempty (rows, features)")
    return x


def _vector(x, n):
    x = _array(x)
    _require(x.shape == (n,), "Expected one label per row")
    return x


def _actions(a, n):
    a = _array(a)
    _require(a.ndim == 3 and len(a) == n and a.shape[1] >= 2 and a.shape[2] > 0,
             "Expected (rows, candidates, controls) including zero")
    _require(np.all(a[:, 0] == 0), "Candidate zero must be the zero command")
    return a


def causal_stack(readings, lags):
    """Concatenate the latest lags rows ending now, oldest first, zero padded.

    readings is (paths, time, channels) containing *only* currently available
    observations, mask, prior executed action or other lawful features. If a
    padding mask matters, pass an explicit availability channel.
    """
    _require(isinstance(lags, (int, np.integer)) and lags > 0, "Invalid history length")
    tensor = torch.is_tensor(readings)
    x = readings if tensor else np.asarray(readings)
    _require(x.ndim == 3 and min(x.shape) > 0, "Expected (paths, time, channels)")
    t = x.shape[1]
    if tensor:
        padded = torch.nn.functional.pad(x, (0, 0, lags-1, 0))
        return torch.cat([padded[:, j:j+t] for j in range(lags)], dim=-1)
    padded = np.pad(x, ((0, 0), (lags-1, 0), (0, 0)))
    return np.concatenate([padded[:, j:j+t] for j in range(lags)], axis=-1)


def _alpha(alpha):
    _require(np.ndim(alpha) == 0 and np.isfinite(alpha) and alpha > 0, "Ridge alpha must be positive")
    return float(alpha)


def _inverse(x):
    sigma = np.sqrt((x*x).mean(axis=0))
    return np.divide(1., sigma, out=np.zeros_like(sigma), where=sigma > 1.e-12)


def _encode(x, kind, seed, components):
    """Training-only scaling and optional reduction of long lag stacks."""
    _require(kind in ("ridge", "nonlinear", "quadratic"), "Unknown feature map")
    _require(isinstance(components, (int, np.integer)) and components > 0, "Invalid dimension")
    _finite(x, "Training history")
    mu = x.mean(axis=0)
    centered = x-mu
    inv = _inverse(centered)
    if len(mu) <= components:
        basis = np.diag(inv)
    else:
        z = centered*inv
        dual = z.shape[0] < z.shape[1]
        eig, vec = np.linalg.eigh((z @ z.T if dual else z.T @ z)/len(z))
        use = np.where(eig > 1.e-10*max(1., eig[-1]))[0][-components:][::-1]
        if len(use):
            v = vec[:, use]
            if dual:
                v = (z.T @ v)/np.sqrt(len(z)*eig[use])
            v *= np.sign(v[np.argmax(abs(v), axis=0), np.arange(len(use))])
            basis = inv[:, None]*v/np.sqrt(eig[use])
        else:
            basis = np.zeros((len(mu), 1))
    rng = np.random.default_rng(seed)
    width = 16 if kind == "nonlinear" else 0
    hidden = rng.standard_normal((basis.shape[1], width))/np.sqrt(basis.shape[1])
    bias = rng.uniform(-1., 1., width)
    return dict(mean=mu, basis=basis, hidden=hidden, bias=bias)


def _features(s, x):
    _require(x.shape[1] == len(s["mean"]), "Wrong history dimension")
    z = (x-s["mean"]) @ s["basis"]
    if len(s["bias"]):
        z = np.concatenate((z, np.tanh(z @ s["hidden"]+s["bias"])), axis=-1)
    return z


def _quadratic(z):
    i, j = np.triu_indices(z.shape[-1])
    return z[..., i]*z[..., j]


def _qmatrix(beta, d):
    q = np.zeros((d, d))
    q[np.triu_indices(d)] = beta
    return (q+q.T)/2


def _sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


class _TorchHead(torch.nn.Module):
    """Frozen buffers. Gradients through the inputs remain possible."""
    def __init__(self, state, device, dtype):
        super().__init__()
        _require(dtype in (torch.float32, torch.float64), "Use float32 or float64")
        self.tag = int(state["format"])
        for key, v in state.items():
            if key != "format":
                self.register_buffer(key, torch.tensor(v, dtype=dtype, device=device))

    def forward(self, x, actions=None):
        _require(x.shape[-1] == len(self.mean), "Wrong history dimension")
        z = (x.to(self.mean)-self.mean) @ self.basis
        if self.bias.numel():
            z = torch.cat((z, torch.tanh(z @ self.hidden+self.bias)), dim=-1)
        if self.tag == 1:
            _require(actions is not None and actions.ndim == x.ndim+1 and
                     actions.shape[:-2] == x.shape[:-1] and actions.shape[-2] >= 2 and
                     actions.shape[-1] == len(self.inverse), "Invalid candidate action shape")
            u = actions.to(self.mean)*self.inverse
            gradient = z @ self.interaction+self.linear
            return ((gradient.unsqueeze(-2)+u @ self.quadratic)*u).sum(-1)
        _require(actions is None, "Unexpected action argument")
        value = z @ self.linear+self.offset
        if self.quadratic.numel():
            value = value+((z @ self.quadratic)*z).sum(-1)
        if self.tag == 2:
            return value
        score = z @ self.logit+self.intercept
        prob = torch.where(self.constant >= 0., self.constant, torch.sigmoid(score))
        return value, prob


class Predictor:
    """Frozen array model. Save as np.savez(path, **model.state_dict())."""
    def __init__(self, state, tag):
        keys = {1: ("inverse", "interaction", "linear", "quadratic"),
                2: ("offset", "linear", "quadratic"),
                3: ("offset", "linear", "quadratic", "logit", "intercept", "constant")}
        _require(set(state) == {"format", "mean", "basis", "hidden", "bias", *keys[tag]},
                 "Unexpected keys")
        _require(np.shape(state["format"]) == () and state["format"] == tag, "Wrong format")
        self.tag = tag
        s = {k: _finite(_array(v).copy(), k) for k, v in state.items() if k != "format"}
        self._state = s
        _require(s["mean"].ndim == s["bias"].ndim == 1 and s["basis"].ndim == 2 and
                 min(s["basis"].shape) >= 1 and len(s["mean"]) == len(s["basis"]) and
                 s["hidden"].shape == (s["basis"].shape[1], len(s["bias"])), "Invalid frozen encoder")
        d = s["basis"].shape[1]+len(s["bias"])
        q = s["quadratic"]
        _require(np.array_equal(q, q.T), "Invalid quadratic matrix")
        if tag == 1:
            a = s["inverse"].size
            _require(a > 0 and s["inverse"].shape == s["linear"].shape == (a,) and
                     (s["inverse"] >= 0).all() and s["interaction"].shape == (d, a) and
                     q.shape == (a, a), "Invalid candidate head")
        else:
            _require(s["offset"].ndim == 0 and s["linear"].shape == (d,) and
                     q.shape in ((0, 0), (d, d)), "Invalid value head")
        if tag == 3:
            _require(s["logit"].shape == (d,) and s["intercept"].ndim == s["constant"].ndim == 0
                     and s["constant"] in (-1., 0., 1.), "Invalid prefix head")

    def predict(self, x, actions=None):
        s = self._state
        z = _features(s, _matrix(x))
        if self.tag == 1:
            u = _actions(actions, len(z))
            _require(u.shape[-1] == len(s["inverse"]), "Wrong action dimension")
            u = u*s["inverse"]
            gradient = z @ s["interaction"]+s["linear"]
            return ((gradient[:, None, :]+u @ s["quadratic"])*u).sum(-1)
        _require(actions is None, "Unexpected action argument")
        value = z @ s["linear"]+s["offset"]
        if len(s["quadratic"]):
            value += ((z @ s["quadratic"])*z).sum(-1)
        if self.tag == 2:
            return value
        prob = _sigmoid(z @ s["logit"]+s["intercept"])
        if s["constant"] >= 0:
            prob.fill(s["constant"])
        return value, prob

    def state_dict(self):
        return dict(format=np.array(self.tag), **{k: v.copy() for k, v in self._state.items()})

    def to(self, device="cpu", dtype=torch.float64):
        return _TorchHead(self.state_dict(), device, dtype)


def load_net(state):
    return Predictor(state, 1)


def load_value(state):
    return Predictor(state, 2)


def load_prefix(state):
    return Predictor(state, 3)


def fit_net(x, actions, target, *, kind="ridge", alpha=1.e-3, seed=42, components=24):
    """Regress candidate excess cost from training rows, with zero command first.

    History-action products and the symmetric quadratic action basis give a
    model with an exact zero at zero action, including on unseen histories.
    """
    _require(kind in ("ridge", "nonlinear"), "Unknown candidate model")
    x = _matrix(x)
    a = _finite(_actions(actions, len(x)), "Training commands")
    y = _finite(_array(target), "Training excess cost")
    _require(y.shape == a.shape[:2] and (y[:, 0] == 0.).all(), "Expected aligned zero-first labels")
    enc = _encode(x, kind, seed, components)
    z = _features(enc, x)
    n, k, controls = a.shape
    inv = _inverse(a[:, 1:].reshape(-1, controls))
    width = (z.shape[1]+1)*controls+controls*(controls+1)//2
    # Keep peak memory independent of the number of time points when stacking paths.
    gram = np.eye(width)*(_alpha(alpha)*n*(k-1))
    rhs = np.zeros(width)
    for i in range(0, n, 1024):
        features = z[i:i+1024]
        u = a[i:i+1024, 1:]*inv
        xu = (features[:, None, :, None]*u[:, :, None, :]).reshape(*u.shape[:2], -1)
        design = np.concatenate((u, xu, _quadratic(u)), axis=-1).reshape(-1, width)
        gram += design.T @ design
        rhs += design.T @ y[i:i+1024, 1:].ravel()
    coef = np.linalg.solve(gram, rhs)
    end = controls*(z.shape[1]+1)
    return load_net(dict(format=1, **enc, inverse=inv, linear=coef[:controls],
                         interaction=coef[controls:end].reshape(-1, controls),
                         quadratic=_qmatrix(coef[end:], controls)))


def _linear(features, label, alpha, quadratic):
    d = features.shape[1]
    if quadratic:
        features = np.concatenate((features, _quadratic(features)), axis=1)
    ybar, xbar = label.mean(), features.mean(axis=0)
    centered = features-xbar
    gram = centered.T @ centered+np.eye(centered.shape[1])*(_alpha(alpha)*len(label))
    coef = np.linalg.solve(gram, centered.T @ (label-ybar))
    matrix = _qmatrix(coef[d:], d) if quadratic else np.empty((0, 0))
    return dict(linear=coef[:d], offset=ybar-xbar @ coef, quadratic=matrix)


def fit_value(x, cost, *, kind="ridge", alpha=1.e-3, seed=42, components=24):
    """Regress a supplied scalar cost label. The continuation policy is part of the protocol."""
    x = _matrix(x)
    y = _finite(_vector(cost, len(x)), "Training value")
    enc = _encode(x, kind, seed, components)
    head = _linear(_features(enc, x), y, alpha, kind == "quadratic")
    return load_value(dict(format=2, **enc, **head))


def _logistic(z, y, alpha):
    _require(np.isin(y, [0., 1.]).all(), "Expected binary training events")
    n, d = z.shape
    rate = y.mean()
    if rate in (0., 1.):
        return dict(constant=rate, logit=np.zeros(d), intercept=0.)
    x = np.column_stack([np.ones(n), z])
    ridge = np.full(d+1, alpha*n)
    ridge[0] = 0.
    beta = np.zeros(d+1)
    beta[0] = np.log(rate/(1.-rate))

    def objective(b):
        out = x @ b
        return np.sum(np.logaddexp(0., out)-out*y)+.5*np.sum(ridge*b*b)

    for _ in range(60):
        prob = _sigmoid(x @ beta)
        grad = x.T @ (prob-y)+ridge*beta
        if abs(grad).max() <= 1.e-10*n:
            break
        hessian = (x.T*(prob*(1.-prob))) @ x+np.diag(ridge)
        step = np.linalg.solve(hessian, grad)
        before = objective(beta)
        scale = 1.
        while scale > 1.e-9 and objective(beta-scale*step) > before:
            scale *= .5
        beta -= scale*step
    return dict(constant=-1., logit=beta[1:], intercept=beta[0])


def fit_prefix(x, loss, event=None, *, kind="ridge", alpha=1.e-3, seed=42, components=64):
    """Return a predictor for paired loss and event probability, conditional on the supplied prefix."""
    _require(kind in ("ridge", "nonlinear"), "Unknown prefix model")
    x = _matrix(x)
    y = _finite(_vector(loss, len(x)), "Training loss")
    event = (y > 0).astype(float) if event is None else _finite(_vector(event, len(x)), "Training event")
    enc = _encode(x, kind, seed, components)
    z = _features(enc, x)
    return load_prefix(dict(format=3, **enc, **_linear(z, y, alpha, False), **_logistic(z, event, alpha)))


def _upper(pred, margin, scale):
    """Build bounds without assigning uncertainty to the exact zero command."""
    tensor = torch.is_tensor(pred)
    if tensor:
        _require(pred.is_floating_point(), "Expected floating point forecasts")
        def expand(x):
            return torch.broadcast_to(torch.as_tensor(x, dtype=pred.dtype, device=pred.device), pred.shape)
        finite, inf = torch.isfinite, torch.isposinf
    else:
        def expand(x):
            return np.broadcast_to(_array(x), pred.shape)
        finite, inf = np.isfinite, np.isposinf
    q = expand(margin)[..., 1:]
    r = expand(1. if scale is None else scale)[..., 1:]
    ready = finite(pred).all(-1) & (pred[..., 0] == 0.)
    ok = finite(r) & (r > 0.) & ((finite(q) & (q >= 0.)) | inf(q))
    upper = pred[..., 1:]+q*r
    ok = ok & (finite(upper) | inf(q))
    return upper, ready & ok.all(-1)


def select_action(pred, margin=0., *, scale=None, return_valid=False):
    """Take the least strictly negative upper bound, breaking ties by menu order.

    Invalid rows return index zero with valid=False. An infinite positive margin
    is deliberate abstention. Parameter arrays must broadcast to pred's shape.
    """
    if not torch.is_tensor(pred):
        pred = _array(pred)
    _require(pred.ndim >= 1 and pred.shape[-1] >= 2, "Missing candidate menu")
    upper, valid = _upper(pred, margin, scale)
    if torch.is_tensor(pred):
        winner = torch.argmin(upper, dim=-1)
        use = valid & (torch.gather(upper, -1, winner.unsqueeze(-1)).squeeze(-1) < 0)
        chosen = torch.where(use, winner+1, 0)
    else:
        winner = np.argmin(upper, axis=-1)
        use = valid & (np.take_along_axis(upper, winner[..., None], axis=-1)[..., 0] < 0)
        chosen = np.where(use, winner+1, 0)
    return (chosen, valid) if return_valid else chosen


def _responses(truth, pred, start_id):
    y, p = _array(truth), _array(pred)
    _require(y.shape == p.shape and p.ndim >= 2 and min(p.shape) > 0 and p.shape[-1] >= 2,
             "Expected matched (..., candidates) with a leading start axis")
    for label in (y, p):
        zero = label[..., 0]
        _require(np.all((zero == 0.) | ~np.isfinite(zero)), "Nonzero reference excess cost")
    if torch.is_tensor(start_id):
        start_id = start_id.detach().cpu().numpy()
    ids = np.asarray(start_id)
    _require(ids.shape == (len(p),) and ids.dtype.kind in "iuUfS", "Expected one group ID per first-axis row")
    if ids.dtype.kind == "f":
        _require(np.isfinite(ids).all() and (ids == np.floor(ids)).all(), "Invalid group ID")
    keys, ix = np.unique(ids, return_inverse=True)
    return y, p, len(keys), ix.reshape(-1)


def _group_max(x, n, ix):
    maximum = np.full(n, -np.inf)
    np.maximum.at(maximum, ix, x.reshape(len(ix), -1).max(axis=1))
    return maximum


def calibrate(truth, pred, start_id, *, alpha=.1, scale=None):
    """Quantile of the worst normalized upper error per independent calibration unit.

    Repeated IDs intentionally pool all times, candidates and other rows sharing
    that ID. Nonfinite data give the group an infinite score. Use a common fit
    ID when an entire refit and all assigned starts are the calibration unit.
    """
    _require(np.ndim(alpha) == 0 and np.isfinite(alpha) and 0. < alpha < 1., "Invalid tail probability")
    y, p, n, ix = _responses(truth, pred, start_id)
    r = np.broadcast_to(1. if scale is None else _array(scale), p.shape)[..., 1:]
    _require((np.isfinite(r) & (r > 0.)).all(), "Expected positive calibration scales")
    ok = np.isfinite(y).all(-1) & np.isfinite(p).all(-1)
    with np.errstate(invalid="ignore", over="ignore"):
        residual = (y[..., 1:]-p[..., 1:])/r
    scores = np.where(ok[..., None] & np.isfinite(residual), np.maximum(residual, 0.), np.inf)
    # Division and the reverse multiply-add can round in opposite directions.
    # Never certify y <= p + q*r at an empirical rank where reconstruction fails.
    with np.errstate(invalid="ignore", over="ignore"):
        for _ in range(4):
            short = np.isfinite(scores) & (p[..., 1:]+scores*r < y[..., 1:])
            if not short.any():
                break
            scores[short] = np.nextafter(scores[short], np.inf)
        scores[p[..., 1:]+scores*r < y[..., 1:]] = np.inf
    maximum = _group_max(scores, n, ix)
    # Avoid ceil(9.000000000000002) under an exactly specified decimal alpha.
    rank = (n+1)*(1-Fraction(str(alpha)))
    rank = int(-(-rank // 1))
    q = np.partition(maximum, rank-1)[rank-1] if rank <= n else np.inf
    return dict(n=n, groups=n, rows=int(ok.size), alpha=float(alpha), rank=rank, margin=float(q),
                invalid=int((~np.isfinite(maximum)).sum()), finite=bool(np.isfinite(q)))


def coverage(truth, pred, start_id, margin=0., *, scale=None):
    """Held-out coverage of all required labels and outcomes after menu selection.

    Coverage at supplied labels has no implication for unsampled times. Supply
    the same scale convention as at calibration. Missing labels count against
    coverage and prevent a mean cost or cumulative error from being returned.
    """
    y, p, n, ix = _responses(truth, pred, start_id)
    upper, valid = _upper(p, margin, scale)
    ok = valid & np.isfinite(y).all(-1)
    covered = ok[..., None] & (y[..., 1:] <= upper)
    group_miss = _group_max(~covered, n, ix).astype(bool)
    group_bad = _group_max(~ok, n, ix).astype(bool)
    index = select_action(p, margin, scale=scale)
    bound = np.concatenate((np.zeros_like(p[..., :1]), upper), axis=-1)
    selected = np.take_along_axis(y, index[..., None], axis=-1)[..., 0]
    threshold = np.take_along_axis(bound, index[..., None], axis=-1)[..., 0]
    active = index > 0
    accepted = int(active.sum())
    bad_decisions = (active & ok & (selected > 0.))
    missed = ~ok | (selected > threshold)
    return dict(n=n, groups=n, rows=int(ok.size), invalid=int(group_bad.sum()),
                invalid_rows=int((~ok).sum()), covered=int((~group_miss).sum()),
                simultaneous=float((~group_miss).mean()), coverage=float((~group_miss).mean()),
                pointwise=float(covered.mean()), row_coverage=float(covered.all(-1).mean()),
                selected_simultaneous=float((_group_max(missed, n, ix) == 0.).mean()),
                accepted=accepted, acceptance=float(active.mean()), unsafe=int(bad_decisions.sum()),
                unsafe_rate=(float(bad_decisions.sum()/accepted) if accepted and ok.all() else None),
                mean_selected=float(selected.mean()) if ok.all() else None,
                sum_violation=float(np.maximum(selected-threshold, 0.).sum()) if ok.all() else None)


def _ranking(event, score):
    """Mann-Whitney ROC area and non-interpolated average precision at unique thresholds."""
    order = np.argsort(-score, kind="stable")
    ranked = score[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])+1
    true = event[order].cumsum()[ends-1]
    false = ends-true
    positive, negative = true[-1], false[-1]
    if not positive:
        return None, None
    tp_step = np.diff(true, prepend=0.)
    ap = float((tp_step*(true/ends)).sum()/positive)
    if not negative:
        return None, ap
    fp_step = np.diff(false, prepend=0.)
    auc = float((fp_step*(true-.5*tp_step)).sum()/(positive*negative))
    return auc, ap


def metrics(loss, pred, event=None, prob=None, *, bins=10):
    """Summarize an assigned cross-section without dropping nonfinite rows.

    Sign error refers to crossing zero total excess cost. Ranking and probability
    summaries concern the supplied event, which may require extra local criteria.
    With no probabilities, only the loss forecast supplies a ranking score.
    """
    y, f = _array(loss), _array(pred)
    _require(y.shape == f.shape and y.size > 0, "Expected paired loss and prediction arrays")
    _require(isinstance(bins, (int, np.integer)) and bins > 0, "Invalid calibration bin count")
    if event is None:
        event = np.where(np.isfinite(y), y > 0., np.nan)
    a = _array(event)
    _require(a.shape == y.shape and np.isin(a[np.isfinite(a)], [0., 1.]).all(), "Invalid binary events")
    p = f if prob is None else _array(prob)
    _require(p.shape == f.shape, "Wrong probability shape")
    if prob is not None:
        _require(((p[np.isfinite(p)] >= 0.) & (p[np.isfinite(p)] <= 1.)).all(), "Invalid probability")
    y, f, a, p = (v.reshape(-1) for v in (y, f, a, p))
    regression = np.isfinite(y) & np.isfinite(f)
    classification = np.isfinite(a) & np.isfinite(p)
    result = dict(n=len(y), invalid=int((~(regression & classification)).sum()),
                  invalid_loss=int((~regression).sum()), invalid_event=int((~classification).sum()),
                  mae=None, sign_error=None, base_rate=None, positives=None, auroc=None, auprc=None,
                  brier=None, ece=None, calibration=None)
    if np.isfinite(a).all():
        result.update(base_rate=float(a.mean()), positives=int(a.sum()))
    if regression.all():
        result.update(mae=float(np.abs(y-f).mean()), sign_error=float(((y > 0.) != (f > 0.)).mean()))
    if not classification.all():
        return result
    result["auroc"], result["auprc"] = _ranking(a, p)
    if prob is None:
        return result
    groups = np.minimum((p*bins).astype(int), bins-1)
    table, error = [], 0.
    for j in range(bins):
        ids = groups == j
        n = int(ids.sum())
        avg = float(p[ids].mean()) if n else None
        rate = float(a[ids].mean()) if n else None
        if n:
            error += n*abs(avg-rate)
        table.append(dict(lo=j/bins, hi=(j+1)/bins, n=n, forecast=avg, observed=rate))
    result.update(brier=float(((p-a)**2).mean()), ece=float(error/len(y)), calibration=table)
    return result
