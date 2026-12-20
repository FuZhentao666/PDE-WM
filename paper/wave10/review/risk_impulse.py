"""Replay one fixed vorticity pulse with a flux solver and its discrete sensitivities.

Inputs and outputs are described by WAVE10_RISK_IMPULSE.md. Only NumPy and
SciPy, CPU float64 and the supplied projected fields are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import fft


PAIR = ("base", "paid", "alignment", "square", "slow_align", "slow_square", "load_projection")
WORK = ("drive", "command", "viscous", "transport", "rk_defect")
CHANNELS = ("base", "alignment", "square")
WINDOWS = (1, 2, 4, 8, 16)
REQUIRED = {"initial", "jets", "drive", "controls", "grid", "cutoff", "substeps",
            "reynolds", "dt", "transport"}


def need(condition, why):
    if not condition:
        raise ValueError(why)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unpack(x, grid, cutoff):
    """Expand normalized coefficients, positive horizontal frequencies only."""
    need(x.dtype == np.complex128 and x.ndim == 3, "Invalid spectral dtype or rank")
    if x.shape[-2:] == (grid, grid//2+1):
        w = x.copy()
    else:
        k = x.shape[-1]-1
        need(1 <= k <= cutoff and x.shape[-2] == 2*k+1, "Invalid compact box")
        w = np.zeros((len(x), grid, grid//2+1), np.complex128)
        w[:, :k+1, :k+1] = x[:, :k+1]
        w[:, -k:, :k+1] = x[:, k+1:]
    yy = np.minimum(np.arange(grid), grid-np.arange(grid))
    need(not w[:, yy > cutoff].any() and not w[..., cutoff+1:].any() and not w[:, 0, 0].any(),
         "Unexpected mean or unresolved input mode")
    need(np.allclose(w[:, 1:cutoff+1, 0], w[:, :-cutoff-1:-1, 0].conj(),
                     rtol=1.e-12, atol=1.e-13), "Non-real input field")
    return w


def read(path):
    with np.load(path, allow_pickle=False) as f:
        need(len(f.files) == len(set(f.files)) and set(f.files) in (REQUIRED, REQUIRED | {"reference"}),
             "Missing or unexpected arrays")
        data = dict(f)
    for key, x in data.items():
        need(np.isfinite(x).all(), "Nonfinite input "+key)
    for key in ("grid", "cutoff", "substeps", "reynolds", "dt", "transport"):
        x = data[key]
        integer = key in ("grid", "cutoff", "substeps")
        need(x.shape == () and x.dtype.kind in ("iu" if integer else "fi") and
             (x >= 0 if key == "transport" else x > 0), "Invalid scalar "+key)
        data[key] = x.item()
    g, k = data["grid"], data["cutoff"]
    need(g % 2 == 0 and g > 3*k and k >= 4, "Aliased grid or missing drive mode")
    for key in ("initial", "jets"):
        data[key] = unpack(data[key], g, k)
    n, drive, commands = len(data["initial"]), data["drive"], data["controls"]
    need(n > 0 and data["jets"].shape[0] == 8, "Invalid number of starts or actuators")
    need(drive.ndim == 3 and drive.shape[0] == n and drive.shape[1] > 0 and drive.shape[2] == 4
         and drive.dtype == np.float64, "Malformed drive")
    need(commands.dtype == np.float64 and commands.shape == (n, 8), "Malformed control")
    if "reference" in data:
        ref = data["reference"]
        need(ref.dtype == np.float64 and ref.ndim == 3 and ref.shape[:2] == drive.shape[:2] and
             ref.shape[-1] in (3, 7), "Malformed reference")
    return data


def forcing(v, n):
    """Four-mode forcing from real selectors, fixed over a physical period."""
    a, b, c, d = v
    out = np.zeros((n, n//2+1), np.complex128)
    out[4, 0], out[-4, 0] = -2*(a+1j*b), -2*(a-1j*b)
    out[0, 4] = -(c+1j*d)
    return out


class Flux:
    """Galerkin projection of minus the divergence of the vorticity flux."""

    def __init__(self, n, k, reynolds, dt, transport=1.):
        need(n > 3*k > 0 and n % 2 == 0 and reynolds > 0 and dt > 0 and transport >= 0,
             "Invalid flux parameters")
        self.n, self.h, self.transport = n, dt, transport
        y = np.r_[np.arange(n//2), np.arange(-n//2, 0)][:, None]
        x = np.arange(n//2+1)[None, :]
        norm = y*y+x*x
        mask = (abs(y) <= k) & (x <= k) & (norm > 0)
        self.slow = mask & (norm <= 16)
        self.damp = -norm/reynolds
        # Projection before differentiation. Product grid > 3K prevents wraparound.
        self.grad = 1j*np.stack([mask*x, mask*y])
        self.velocity = np.stack([self.grad[1], -self.grad[0]])/np.maximum(1, norm)
        self.multiplicity = np.where(x > 0, 2., 1.)*mask

    def inner(self, x, y):
        return ((x.real*y.real+x.imag*y.imag)*self.multiplicity).sum(axis=(-2, -1))

    def norm(self, x):
        return np.sqrt(self.inner(x, x))

    @staticmethod
    def real(x):
        return fft.irfft2(x, norm="forward", workers=1)

    @staticmethod
    def modes(x):
        return fft.rfft2(x, norm="forward", workers=1)

    def nonlinear(self, x, tangent=False):
        """x has one batch axis. Its last slot may instead be a tangent to slot zero."""
        omega = self.real(x)
        wind = self.real(self.velocity[:, None]*x[None])
        flux = wind*omega[None]
        if tangent:
            flux[:, -1] = wind[:, -1]*omega[0]+wind[:, 0]*omega[-1]
        return -self.transport*(self.grad[:, None]*self.modes(flux)).sum(0)

    def transpose(self, x, covectors):
        """Transpose of the ODE derivative on the normalized real inner product."""
        field = self.real(x)
        wind = self.real(self.velocity*x)
        gradient = self.real(self.grad[:, None]*covectors[None])
        direct = self.modes((wind[:, None]*gradient).sum(0))
        dual = (self.velocity.conj()[:, None]*self.modes(field*gradient)).sum(0)
        return self.damp*covectors+self.transport*((self.multiplicity > 0)*direct+dual)

    def slopes(self, x, f, tangent=False):
        adv = self.nonlinear(x, tangent)
        return adv+self.damp*x+f, adv

    def rate(self, x, adv, drive, command):
        """Instantaneous energy rates for E(z), <z,δ> and E(δ)."""
        dot = self.inner
        z, d = x[0], x[1]-x[0]
        v, dv = adv[0], adv[1]-adv[0]
        return np.array([
            [dot(z, drive), 0., dot(z, self.damp*z), dot(z, v)],
            [dot(d, drive), dot(z, command), 2*dot(d, self.damp*z), dot(v, d)+dot(z, dv)],
            [0., dot(d, command), dot(d, self.damp*d), dot(d, dv)],
        ])

    def step(self, x, f, tangent=False, work=None):
        """Classical RK4. Work is accumulated per substep on the two physical branches."""
        h = self.h
        a, na = self.slopes(x, f, tangent)
        xb = x+.5*h*a
        b, nb = self.slopes(xb, f, tangent)
        xc = x+.5*h*b
        c, nc = self.slopes(xc, f, tangent)
        xd = x+h*c
        d, nd = self.slopes(xd, f, tangent)
        move = (h/6)*(a+2*b+2*c+d)
        if work is not None:
            drive, command = f[0], f[1]-f[0]
            for stage, adv, weight in ((x, na, 1), (xb, nb, 2), (xc, nc, 2), (xd, nd, 1)):
                work[:, :4] += weight*(h/6)*self.rate(stage, adv, drive, command)
            # The exact quadratic-form defect from adjacent stage slopes. The
            # third slot here is the field difference on the actual pulse.
            def pair(v):
                return np.stack((v[0], v[1], v[1]-v[0]))
            v, j, l, m, r = map(pair, (move, a, b, c, d))
            defect = (.5*self.inner(v, v)-(h*h/6)*
                      (self.inner(j, l)+self.inner(l, m)+self.inner(m, r)))
            work[:, 4] += (defect[0], defect[1]-defect[0]-defect[2], defect[2])
        return x+move

    def stages(self, x, drive):
        """Regenerate only one free RK step for the reverse computation."""
        h = self.h
        def rhs(w):
            return self.slopes(w[None], drive[None])[0][0]
        a = rhs(x)
        y = x+.5*h*a
        b = rhs(y)
        z = x+.5*h*b
        c = rhs(z)
        w = x+h*c
        return x+(h/6)*(a+2*b+2*c+rhs(w)), (x, y, z, w)

    def backward(self, stages, lam):
        """Exact discrete adjoint of one RK step, including its constant source."""
        h = self.h
        x, y, z, w = stages
        d = (h/6)*lam
        wd = self.transpose(w, d)
        c = (h/3)*lam+h*wd
        zc = self.transpose(z, c)
        b = (h/3)*lam+.5*h*zc
        yb = self.transpose(y, b)
        a = (h/6)*lam+.5*h*yb
        xa = self.transpose(x, a)
        return lam+xa+yb+zc+wd, a+b+c+d

    def adjoint(self, checkpoints, schedule, steps, ends, jets):
        """Gradient of every checked prefix at zero impulse, all eight directions."""
        lam = np.zeros((len(ends), *checkpoints[0].shape), np.complex128)
        force_gradient = np.zeros_like(lam)
        for t in range(max(ends)-1, -1, -1):
            # Ignore zero adjoint rows whose endpoint is earlier than this date.
            first = int(np.searchsorted(ends, t+1))
            x = checkpoints[t]
            drive = forcing(schedule[t], self.n)
            tape = []
            for _ in range(steps):
                x, stages = self.stages(x, drive)
                tape.append(stages)
            need(np.allclose(x, checkpoints[t+1], atol=1.e-11, rtol=1.e-11),
                 "Adjoint checkpoint disagrees with forward pass")
            lam[first:] += checkpoints[t+1]
            for stages in reversed(tape):
                lam[first:], q = self.backward(stages, lam[first:])
                if t == 0:
                    force_gradient[first:] += q
        # The effort derivative at zero is zero.
        return self.inner(force_gradient[:, None], jets[None])


def pair_terms(flow, z, w, drive):
    delta = w-z
    dot = flow.inner
    return np.array([.5*dot(z, z), .5*dot(w, w), dot(z, delta), .5*dot(delta, delta),
                     dot(z*flow.slow, delta), .5*dot(delta*flow.slow, delta), dot(delta, drive)])


def channel(terms):
    return terms[[0, 2, 3]]


def trial(flow, steps, initial, jets, schedule, control, epsilon, slot=0):
    """One pulse at decision one, followed by common zero controls. No feedback."""
    need(0 < epsilon <= .01, "Invalid central difference step")
    h = len(schedule)
    ends = sorted({min(h, m) for m in WINDOWS})
    dot = flow.inner
    impulse = (control[:, None, None]*jets).sum(0)
    size = np.linalg.norm(control)
    direction = control/size if size else np.eye(8)[0]
    tangent_force = (direction[:, None, None]*jets).sum(0)
    fee = .01*np.mean(control**2)
    # Orders are zero, pulse, +eps, -eps, +eps/2, -eps/2, tangent.
    x = np.tile(initial, (7, 1, 1))
    x[-1] = 0.
    forces = np.stack((np.zeros_like(initial), impulse,
                       epsilon*tangent_force, -epsilon*tangent_force, .5*epsilon*tangent_force,
                       -.5*epsilon*tangent_force, tangent_force))
    checkpoints = [initial]
    rows = []
    pair = np.empty((h, len(PAIR)))
    derivatives = np.empty((max(ends), 3))
    work = np.zeros((h, len(CHANNELS), len(WORK)))
    before = np.array([.5*dot(initial, initial), 0., 0.])
    for t in range(h):
        linearize = t < max(ends)
        if t == max(ends):
            x = x[:2].copy()
        drive = forcing(schedule[t], flow.n)
        if t == 0:
            f = forces.copy()
            f[:-1] += drive
        else:
            f = np.broadcast_to(drive, x.shape).copy()
            if linearize:
                f[-1] = 0.
        for _ in range(steps):
            x = flow.step(x, f, linearize, work[t])
        need(np.isfinite(x).all(), f"Nonfinite solution at start {slot} period {t+1}")
        z, w = x[:2]
        terms = pair[t] = pair_terms(flow, z, w, drive)
        now = channel(terms)
        residual = now-before-work[t].sum(axis=-1)
        before = now
        diff = terms[2]+terms[3]
        error = diff-(terms[1]-terms[0])
        displacement = flow.norm(w-z)
        if t == 0:
            norm0 = displacement
        rec = dict(start=slot, period=t+1, **dict(zip(PAIR, terms, strict=True)),
                   fee=fee if t == 0 else 0., fast_align=terms[2]-terms[4],
                   fast_square=terms[3]-terms[5], split_error=error,
                   displacement=displacement, amplification=displacement/norm0 if norm0 else None)
        for j, channel_name in enumerate(CHANNELS):
            for k, name in enumerate(WORK):
                rec[channel_name+"_"+name] = work[t, j, k]
            rec[channel_name+"_closure"] = residual[j]
        rec.update(tangent=None, fd=None, fd_half=None, tangent_norm=None,
                   tangent_amplification=None, tangent_field_error=None)
        if linearize:
            checkpoints.append(z.copy())
            tangent = x[-1]
            fd = (x[2]-x[3])/(2*epsilon)
            half = (x[4]-x[5])/epsilon
            derivatives[t] = dot(z, tangent), dot(.5*(x[2]+x[3]), fd), dot(.5*(x[4]+x[5]), half)
            if t == 0:
                tangent0 = flow.norm(tangent)
            rec.update(tangent=derivatives[t, 0], fd=derivatives[t, 1], fd_half=derivatives[t, 2],
                       tangent_norm=flow.norm(tangent),
                       tangent_amplification=flow.norm(tangent)/tangent0 if tangent0 else None,
                       tangent_field_error=flow.norm((4*half-fd)/3-tangent))
        rows.append(rec)

    gradient = flow.adjoint(checkpoints, schedule, steps, ends, jets)
    results = []
    # Integrated forcing work affects the *change* in the gap. Earlier work
    # persists in more successor charges of a prefix than later work.
    cumulative = np.cumsum(work, axis=0)
    delta = pair[:, 2]+pair[:, 3]
    for i, m in enumerate(ends):
        tangent, fd, half = derivatives[:m].sum(axis=0)
        richardson = (4*half-fd)/3.
        adjoint = gradient[i] @ direction
        charge = delta[:m].sum()+fee
        tail = delta[m:].sum()
        paid_basis = pair[:m, 0].sum()
        pieces = cumulative[:m, 1:].sum(axis=(0, 1))
        report = dict(start=slot, m=m, supplied_horizon=h, base=paid_basis,
                      paid=pair[:m, 1].sum()+fee, fee=fee, excess=charge, savings=-charge,
                      supplied_tail=tail, supplied_net=charge+tail, alignment=pair[:m, 2].sum(),
                      square=pair[:m, 3].sum(), slow_align=pair[:m, 4].sum(),
                      slow_square=pair[:m, 5].sum(), work_error=pieces.sum()+fee-charge,
                      tangent=tangent, adjoint=adjoint, fd=fd, fd_half=half, richardson=richardson,
                      tangent_dual_error=abs(adjoint-tangent), tangent_fd_error=abs(tangent-richardson),
                      linear_term=gradient[i] @ control,
                      nonlinear_remainder=charge-fee-gradient[i] @ control,
                      command_norm=size, zero_direction_probe=int(size == 0.))
        for name, value in zip(WORK, pieces, strict=True):
            report["weighted_"+name] = value
        report.update({"gradient_"+str(k): g for k, g in enumerate(gradient[i])})
        results.append(report)
    arrays = dict(pair=pair, derivatives=derivatives, work=work, gradients=gradient, direction=direction)
    return rows, results, arrays


def write_csv(path, records):
    with path.open("x", encoding="ascii", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        for row in records:
            need(row.keys() == records[0].keys(), "Inconsistent output fields")
            need(all(x is None or np.isfinite(x) for x in row.values()), "Nonfinite output")
            out.writerow(row)


def checks(periods, windows, arrays, reference):
    """Predefined mixed tolerances. No dependence on whether a pulse saves."""
    residuals = {}
    def record(name, observed, expected, atol, rtol):
        observed, expected = np.broadcast_arrays(observed, expected)
        abs_error = np.abs(observed-expected)
        norm = abs_error/(atol+rtol*np.abs(expected))
        j = np.unravel_index(np.argmax(norm), norm.shape)
        residuals[name] = dict(max_abs=float(abs_error.max()), max_ratio=float(norm.max()),
                               worst_index=list(map(int, j)), atol=atol, rtol=rtol,
                               passed=bool(np.isfinite(norm).all() and norm.max() <= 1.))

    p = arrays["pair"]
    record("alignment_square", p[..., 2]+p[..., 3], p[..., 1]-p[..., 0], 2.e-9, 1.e-10)
    work = arrays["work"]
    record("transport_conservation", work[..., 0, 3], 0., 2.e-10, 0.)
    record("transport_exchange", work[..., 1, 3]+work[..., 2, 3], 0., 2.e-10, 0.)
    for key in CHANNELS:
        record(key+"_closure", [r[key+"_closure"] for r in periods], 0., 2.e-9, 0.)
    record("weighted_work", [r["work_error"] for r in windows], 0., 2.e-8, 0.)
    record("adjoint", [r["adjoint"] for r in windows],
           [r["tangent"] for r in windows], 2.e-9, 2.e-9)
    record("finite_difference", [r["richardson"] for r in windows],
           [r["tangent"] for r in windows], 5.e-7, 5.e-7)
    record("state_tangent", [r["tangent_field_error"] for r in periods if r["tangent"] is not None],
           0., 5.e-7, 0.)
    if reference is not None:
        columns = list(range(len(PAIR))) if reference.shape[-1] == len(PAIR) else [2, 3, 1]
        for i, index in enumerate(columns):
            record("reference_"+PAIR[index], p[..., index], reference[..., i], 2.e-8, 2.e-8)
    return residuals


def run(path, out, epsilon=1.e-4):
    path, out = Path(path), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(complete=False, epsilon=epsilon)
    try:
        report.update(input_sha256=digest(path), source_sha256=digest(__file__))
        data = read(path)
        meta = {k:data[k] for k in ("grid", "cutoff", "reynolds", "dt", "substeps", "transport")}
        n, h, _ = data["drive"].shape
        ends = sorted({min(h, m) for m in WINDOWS})
        report.update(settings=meta, starts=n, supplied_horizon=h, windows=ends,
                      pair_columns=PAIR, work_columns=WORK, channels=CHANNELS,
                      derivative_columns=["tangent", "fd", "fd_half"],
                      reference_columns=(data["reference"].shape[-1] if "reference" in data else 0))
        flow = Flux(meta["grid"], meta["cutoff"], meta["reynolds"], meta["dt"], meta["transport"])
        periods, windows, outputs = [], [], []
        for i in range(n):
            rows, results, arrays = trial(flow, meta["substeps"], data["initial"][i], data["jets"],
                                          data["drive"][i], data["controls"][i], epsilon, i)
            periods.extend(rows)
            windows.extend(results)
            outputs.append(arrays)
        arrays = {k:np.stack([values[k] for values in outputs]) for k in outputs[0]}
        write_csv(out/"periods.csv", periods)
        write_csv(out/"windows.csv", windows)
        np.savez_compressed(out/"response.npz", **arrays)
        report["sha256"] = {k:digest(out/k) for k in ("periods.csv", "windows.csv", "response.npz")}
        report["checks"] = checks(periods, windows, arrays, data.get("reference"))
        failures = [k for k, v in report["checks"].items() if not v["passed"]]
        need(not failures, "Failed impulse checks " + ", ".join(failures))
        report["complete"] = True
        return report
    except Exception as error:
        report["failure"] = type(error).__name__+" "+str(error)
        raise
    finally:
        with (out/"summary.json").open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--epsilon", type=float, default=1.e-4)
    args = parser.parse_args()
    result = run(args.input, args.out, args.epsilon)
    print(json.dumps({k:result[k] for k in ("complete", "starts", "supplied_horizon", "windows", "input_sha256")}))
