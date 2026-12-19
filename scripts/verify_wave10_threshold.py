"""Check the sharp constant-input threshold of a predictor-frozen two-mode cell.

Only uses synthetic data. Every nominal step gets a newly fitted linear anchor.
The proof is in docs/WAVE10_THRESHOLD.md. Bounds concern exact arithmetic.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_wave10_theory as production


@dataclass(frozen=True)
class System:
    h: float
    b: float
    alpha: float = .02
    kappa: float = 10.02

    def __post_init__(self):
        if not (self.h > 0 and self.b >= 0 and self.alpha > 0 and self.kappa > 0):
            raise ValueError("Inadmissible two-mode system")

    def coefficients(self):
        # Interpret reported finite decimals exactly at the neutral boundary.
        h, b, a, k = (Fraction(str(v)) for v in (self.h, self.b, self.alpha, self.kappa))
        t = h / 2
        d = 1 + t*a
        c = t*k/d
        return tuple(map(float, (d, c, t*(c*b-a))))

    def matrix_step(self, z):
        """Direct unscaled 2-by-2 solve from the predictor, independent of the recurrence."""
        x, y = z
        t, a, b = self.h/2, self.alpha, self.b
        pred_x = (1-t*a)/(1+t*a)*x
        omega = self.kappa*(x+pred_x)/2
        m = torch.tensor([[-a, -omega], [omega, -a]], dtype=torch.double)
        y0 = torch.tensor([x, y], dtype=torch.double)
        eye = torch.eye(2, dtype=torch.double)
        rhs = (eye+t*m) @ y0 + torch.tensor([0, self.h*b], dtype=torch.double)
        return tuple(torch.linalg.solve(eye-t*m, rhs).tolist())


def advance(x, s, d, g):
    """The rescaled horizontal coordinate X and shifted vertical coordinate S."""
    q = d*d+x*x
    return -x*(1+2*s/q), 2*g+(2*d/q-1)*s


def bounds(d, g, s0):
    """Return a vertical bound, one-step horizontal-square increment bound and threshold."""
    p = max(0, 2/d-1)
    m = max(abs(s0) + 2*abs(g), 2*abs(g)/(1-p))
    b = 4*(d*d+m)*m
    jump = 4*m + b/(d*d)
    if g:
        threshold = max(2*jump, (8*d*m+3*b)/(4*abs(g)))
    else:
        threshold = 0
    return m, jump, threshold


def checks(cell, signs, sysdef, state):
    """Compare the exact recurrence to an independent 64-bit solve and the fitted FP32 cell."""
    h = sysdef.h
    u = torch.tensor([[0., sysdef.b]], dtype=torch.float32)*signs
    z = torch.tensor([state], dtype=torch.double)
    direct, wb = production._step64(cell, z, u.double(), torch.zeros_like(z), h)[:2]
    actual = cell.forward_step(z.float(), u.float(), return_aux=False)[0]
    d, c, g = sysdef.coefficients()
    x, s = advance(state[0]*c, state[1]*c-1+g, d, g)
    ref = torch.tensor([[x/c, (s+1-g)/c]], dtype=torch.double)
    matrix = torch.tensor([sysdef.matrix_step(state)], dtype=torch.double)
    for v, tol in ((matrix-ref, 2e-13), (wb-direct, 2e-11), (direct-ref, 8e-6), (actual-ref, 1e-5)):
        if not torch.isfinite(v).all() or v.abs().max() > tol*max(1., float(z.abs().max())):
            raise AssertionError((sysdef, state, v))


def orbit(sysdef, initial, steps, validate=True):
    d, c, g = sysdef.coefficients()
    x, s = initial[0]*c, initial[1]*c-1+g
    x0, s0 = x, s
    m, jump, threshold = bounds(d, g, s0)
    if not g:
        eta = 2*min(d, d*d-d)
        ceiling = x*x + 4*m + 4*(d+d*d+m)*m/eta
    elif g < 0:
        ceiling = max(x*x+jump, threshold+2*jump)
    else:
        ceiling = None
    if validate:
        cell, signs = production._fit_counterexample(sysdef.h, sysdef.alpha)
        cell.gal_wj[0, 0] = sysdef.kappa * max(.5, float(cell.z_norm_scale))
        for z in ((0., 0.), (1., -10.), (-5., 5.), (20., 10.)):
            checks(cell, signs, sysdef, z)
    measures = []
    peak = 0.
    for k in range(steps+1):
        z = (x/c, (s+1-g)/c)
        energy = (z[0]**2+z[1]**2)/2
        peak = max(peak, energy)
        if abs(s) > m+1e-11 or (ceiling is not None and x*x > ceiling+1e-10):
            raise ArithmeticError("Rescaled state exceeded the analytical enclosure")
        if k in (0, 1, 2, 32, 256, 1024, 4096, 16384, steps):
            if validate:
                checks(cell, signs, sysdef, z)
            measures.append({"step": k, "energy": energy, "x": z[0], "y": z[1]})
        if k < steps:
            x, s = advance(x, s, d, g)
    reference = max(0., 2*g/(c*c))
    observed = (energy-measures[0]["energy"])/steps
    return dict(initial=list(initial), h=sysdef.h, kappa=sysdef.kappa, alpha=sysdef.alpha,
                b=sysdef.b, g=g, scale=c, scaled_s0=s0, scaled_x0=x0,
                branch="subcritical" if g < 0 else "critical" if not g else "supercritical",
                growth_slope_if_unbounded=reference if g>0 else None,
                mean_increment=observed, peak_energy=peak, steps=steps, checkpoints=measures)


def run(steps=65536):
    if steps < 2:
        raise ValueError("Need two physically distinct transitions")
    args = [(.1, .02, (3., 1.)), (.2, .02, (3., 1.)), (.4, .02, (3., 1.)),
            (.2, .02, (-2., -7.)), (.4, .02, (0., 1.)), (.2, .04, (3., 1.))]
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(1042)
        rows = [orbit(System(h, b), z, steps) for h, b, z in args]
    return dict(scope="Synthetic two-mode construction, exact arithmetic theory, FP64 recurrence. "
                      "Fresh anchor for each nominal h. No trained PDE controller.",
                checked="Every listed state plus four probes per case. FP64 direct solve, FP64 "
                        "Woodbury reconstruction of a production fit and the actual FP32 cell.",
                cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/wave10_archive/theory/threshold.json")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    result = run()
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    opts.output.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf8")
    for item in result["cases"]:
        print(item["branch"], item["initial"], item["h"], item["b"], item["mean_increment"],
              item["growth_slope_if_unbounded"], item["checkpoints"][-1]["energy"])
