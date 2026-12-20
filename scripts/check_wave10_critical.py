"""Check the cumulative pulse transition by direct simulation and a separate scalar calculation."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from math import acos, acosh, cos, exp, expm1, log1p, pi, sin, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.wave10.review import critical as intervals, ordering
from scripts.plot_wave10_step import style, save, INK, TEAL, GRAY, OCHRE, BLUE
import matplotlib.pyplot as plt


def require(condition, why):
    if not condition:
        raise ValueError(why)


def lifetime(c, length, beta):
    if not c:
        return 0.
    a = 4*c/(length*beta)**2
    if abs(a-4) < 1.e-4:
        t = (a-4)/4
        value = .5*(1+t*(-2/3+t*(8/15-t*16/35)))
    elif a > 4:
        value = 2*acosh(sqrt(a)/2)/sqrt(a*(a-4))
    else:
        value = 2*acos(sqrt(a)/2)/sqrt(a*(4-a))
    return c/beta*(1+value)


def coefficient(length, beta):
    require(min(length, beta) > 0, "Positive scales required")
    return brentq(lambda c: lifetime(c, length, beta)-1, 0, beta, xtol=1.e-15)


def corner(length, beta):
    """Independently check the switch time by integrating the differential equation for A."""
    c = coefficient(length, beta)
    active = 1-c/beta
    def derivative(s, x):
        return x**2/c+4*(1-x/beta)/length**2
    sol = solve_ivp(derivative, (0, active), [0.], method="DOP853", rtol=2.e-13,
                    atol=1.e-15, dense_output=True)
    require(sol.success and abs(sol.y[0, -1]-beta) < 1.e-10, "Wrong switching date")
    return c, active, sol.sol


def compare_enclosures():
    rows = list(intervals.rows())
    for r in rows:
        beta = r["beta_num"]/r["beta_den"]
        length = r["length_num"]/r["length_den"]
        c, _, _ = corner(length, beta)
        require(r["lo_e9"] <= c*intervals.SCALE <= r["hi_e9"], "Different limiting coefficients")
        require(c < min(beta, 16/(length*pi)**2), "Expected a strict improvement on the separate bounds")
    return rows


def unit(t):
    return cos(t)+1j*sin(t)


@dataclass(frozen=True)
class Phase:
    periods: int
    theta: float
    angle: float
    log_step: float
    z: complex
    r: complex


@dataclass(frozen=True)
class Plan:
    horizon: int
    m: int
    rho: float
    blocks: int
    turn: complex
    log_decay: float
    entry: float
    phases: tuple
    limit: float


def phase(m, periods, A, rho, slack):
    alpha = 1+4*rho
    beta = 1/alpha
    theta = acos(A/beta-1)
    speed = 2*np.tan(theta/2)
    delta = speed/m
    require(0 < delta < theta, "Increase the length to resolve the turn")
    log_step = (1-slack)*alpha*delta**2/2
    pulse = -np.expm1(-log_step-1j*delta)
    # Work in units of the outgoing distance. For a greedy update x.r=2*rho*|r|^2.
    x = -2*cos(theta)/(m*A)
    y = (2*rho*abs(pulse)**2-(x-1)*pulse.real)/pulse.imag
    return Phase(periods, theta, delta, log_step, x+1j*y, pulse)


def design(m, rho=.01, length=1., start=.12, parts=4, slack=.06):
    """Each active section ends with m free steps. Additional periods stay at rest."""
    h = round((m/length)**2)
    beta = 1/(1+4*rho)
    c, end, ramp = corner(length, beta)
    require(0 < start < end < 1 and 0 < slack < 1, "Infeasible start or slack")
    blocks = int(start*h)//(2*m)
    require(blocks >= 1, "Insufficient room for startup")
    kappa = 1/(1+2*rho)
    mid = (2-kappa)*cos(pi/m)/2
    root = sqrt(mid*mid+kappa-1)
    log_decay = log1p(-2*(2-kappa)*sin(pi/(2*m))**2/(1-mid+root))
    turn = exp(log_decay)*unit(pi/m)
    # Choose the untreated amplitude that yields distance one after startup.
    entry = expm1(m*log_decay)/((1+exp(m*log_decay))*expm1(blocks*m*log_decay))
    edges = np.linspace(start, end, parts+1)
    dates = [2*m*blocks]+[int(s*h) for s in edges[1:]]
    stages = []
    for i, (a, b) in enumerate(zip(dates, dates[1:])):
        A = float(ramp((edges[i]+edges[i+1])/2)[0])
        require(b-a > m, "Phase shorter than the waiting time")
        stages.append(phase(m, b-a-m, A, rho, slack))
    return Plan(h, m, rho, blocks, turn, log_decay, entry, tuple(stages), c)


def free(p, axis, angle, theta):
    """Preserve radius, fold either half-plane into an angular sector, rotate and cap."""
    w = p*axis.conjugate()
    v = np.abs(w)
    a = np.minimum(theta, np.arctan2(abs(w.imag), w.real)+angle)
    return axis*(v*np.cos(a)-1j*v*np.sin(a))


def directions(plan):
    """Construct a deterministic schedule of translations, free maps and unit inputs."""
    H, m = plan.horizon, plan.m
    z, b, axis = np.zeros((3, H+1), complex)
    turn, cap = np.zeros((2, H+1))
    expected = np.zeros(H+1)
    entry = plan.entry
    d = 0.
    for j in range(plan.blocks):
        i = 1+2*m*j
        sign = (-1)**j
        z[i:i+2*m] = sign*entry
        a = 1-plan.turn
        b[i:i+m] = sign*a/abs(a)*np.exp(1j*pi/m*np.arange(m))
        radius = (d+entry)*abs(plan.turn)**np.arange(1, m+1)
        expected[i:i+m] = abs(z[i:i+m]-sign*radius*np.exp(1j*pi/m*np.arange(1, m+1)))
        d = radius[-1]+entry
        expected[i+m:i+2*m] = d
    require(abs(d-1) < 1.e-10, "Startup distance")
    i = 2*m*plan.blocks+1
    a = complex((-1)**(plan.blocks-1))
    for p in plan.phases:
        s = slice(i, i+p.periods+m)
        axis[s], turn[s], cap[s] = a, p.angle, p.theta
        b[i:i+p.periods] = a*p.r/abs(p.r)
        dnext = d*np.exp(p.log_step*np.arange(1, p.periods+m+1))
        z[s] = a*p.z*dnext
        d = dnext[p.periods-1]
        expected[s] = np.minimum(dnext, d)
        a *= unit(-p.theta)
        i += p.periods+m
    expected[i:] = d
    return z, b, axis, turn, cap, expected


def simulate(plan):
    """Optimize on the input line, then explicitly run the two alternatives of every nonzero pulse."""
    z, b, axis, turn, cap, expected = directions(plan)
    h, m, rho = plan.horizon, plan.m, plan.rho
    y, x = np.zeros((2, h+1), complex)
    command = np.zeros(h+1)
    def step(v, i):
        diff = z[i-1]-v
        if np.isscalar(i):
            return z[i]-(free(diff, axis[i], turn[i], cap[i]) if axis[i] else diff)
        mask = axis[i] != 0
        return z[i]-np.where(mask, free(diff, axis[i], turn[i], cap[i]), diff)
    for i in range(1, h+1):
        y[i] = step(x[i-1], i)
        if b[i] == 0:
            b[i] = 1j*y[i]/abs(y[i]) if y[i] else 1.
        else:
            command[i] = -(b[i].conjugate()*y[i]).real/(1+2*rho)
        x[i] = y[i]+command[i]*b[i]
    distance = np.max(abs(abs(z-x)-expected))
    gradient = np.max(abs((b.conjugate()*x).real+2*rho*command))
    require(distance <= 1.e-8*max(expected) and gradient <= 1.e-10*max(expected), "Incorrect optimizer")
    require(np.max(abs(command)) < 1., "Rescale the command cap")
    # A zero command makes both branches identical. Test the rest explicitly.
    starts = np.flatnonzero(command)
    left, right = y[starts], x[starts]
    sums = -rho*command[starts]**2
    least, adverse, lost = np.inf, 0, 0
    require(starts[-1]+m-1 <= h, "Incomplete active horizon")
    for lag in range(m):
        if lag:
            left = step(left, starts+lag)
            right = step(right, starts+lag)
        gains = .5*(abs(left)**2-abs(right)**2)
        adverse += int((gains < 0).sum())
        sums += gains
        least = min(least, float(sums.min()))
        lost += int((sums < 0).sum())
    value = float((np.sum(abs(x)**2)+2*rho*np.sum(command**2))/np.sum(abs(z)**2))
    return dict(m=m, horizon=h, rho=rho, pulses=len(starts), checked=len(starts)*m, adverse=adverse,
                lost=lost, eligible=int(least > 0), ratio=value, ratio_over_h=value/h,
                min_saving=least, max_command=float(abs(command).max()))


def compressed(plan):
    """Sum geometric sections. Every pulse in one section has the same scaled comparison."""
    H, m, price = plan.horizon, plan.m, plan.rho
    decay = plan.log_decay
    turn_fee = 2*price*abs(-np.expm1(decay+1j*pi/m))**2
    # Startup radii before each turning segment and its m holding steps.
    e = plan.entry
    d = (1+exp(m*decay))*e*np.expm1(np.arange(plan.blocks)*m*decay)/expm1(m*decay)
    entry = d+e
    geo = expm1(2*m*decay)/expm1(2*decay)
    work = (exp(2*decay)+turn_fee)*geo + m*exp(2*m*decay)
    total = float(np.square(entry).sum())*work
    count = 2*m*plan.blocks
    zero = count*e*e
    require(abs(entry[-1]*exp(m*decay)+e-1) <= 1.e-11, "Initial scaling")
    d2 = 1.
    dates = np.arange(m+1)
    least = float("inf")
    lost = 0
    max_u = float(entry[-1]*abs(-np.expm1(decay+1j*pi/m)))
    for p in plan.phases:
        n, step = p.periods, p.log_step
        t = np.minimum(p.theta, dates*p.angle)
        normals = np.exp(-1j*t)
        z = p.z*np.exp(dates*step)
        jump = -normals[:-1]*np.expm1(-step-1j*np.diff(t))
        gains = (z[:-1].conjugate()*jump).real + .5*expm1(-2*step)
        sums = np.cumsum(gains)-price*abs(p.r)**2
        least = min(least, float(sums.min())*m*m)
        lost += int((sums < 0).sum())*n
        series = d2*exp(2*step)*expm1(2*n*step)/expm1(2*step)
        total += series*(abs(p.z-1)**2+2*price*abs(p.r)**2)
        zero += series*abs(p.z)**2
        d2 *= exp(2*n*step)
        max_u = max(max_u, sqrt(d2)*abs(p.r))
        total += d2*float(np.square(abs(z[1:]-normals[1:])).sum())
        zero += d2*float(np.square(abs(z[1:])).sum())
        count += n+m
    require(count <= H and max_u <= 1., "Outside the prescribed budget")
    total += d2*(H-count)
    result = float(total/zero)
    return dict(m=m, horizon=H, blocks=plan.blocks, phases=len(plan.phases), rho=price, lost=lost,
                ratio=result, ratio_over_h=result/H, limit=plan.limit,
                min_scaled_phase_saving=least, max_command=float(max_u))


def growing(m):
    """One explicit diagonal sequence for illustration. The proof takes successive limits."""
    return design(m, start=1.5/sqrt(m), parts=round(m**.3), slack=1.5/sqrt(m))


def draw(out, growth):
    style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.75))
    fig.subplots_adjust(left=.068, bottom=.18, right=.976, top=.82, wspace=.30)
    xs = np.r_[np.linspace(.01, 4, 300), 4/pi]
    xs.sort()
    b = 25/26
    left.set_title("A    Combining the two guarantees", loc="left", pad=13)
    left.plot(xs, np.minimum(1, 16/(pi*xs)**2), color=GRAY, lw=1.5, ls="--", label="Separate bounds, no floor")
    left.plot(xs, [coefficient(x, 1.) for x in xs], lw=2, color=TEAL, label="Sharp, no effort floor")
    left.plot(xs, [coefficient(x, .5) for x in xs], lw=1.7, color=BLUE, label="Sharp, effort floor 0.25")
    left.set_xlim(0, 4)
    left.set_ylim(0, 1.08)
    left.set_xlabel(r"Limit of the check length $m/\sqrt{H}$")
    left.set_ylabel(r"Worst ratio divided by $H$ in the limit")
    left.scatter([1], [coefficient(1, 1)], color=TEAL, zorder=3)
    left.annotate("0.585", (1, coefficient(1, 1)), xytext=(-37, -6), textcoords="offset points",
                  color=TEAL, weight="bold", fontsize=8.5)
    left.legend(loc="upper right", fontsize=8., frameon=False, borderaxespad=.2)
    right.set_title("B    Prescribed nonlinear examples", loc="left", pad=13)
    lengths = np.array([u["m"] for u in growth])
    y = np.array([u["ratio_over_h"] for u in growth])
    asym = coefficient(1, b)
    right.axhline(asym, color=GRAY, lw=1.5, ls="--")
    right.text(130, asym+.013, f"Sharp limit {asym:.3f}", color=INK, fontsize=8.5)
    right.plot(lengths, y, color=OCHRE, lw=1.8, marker="o", markersize=4.5)
    right.set_xscale("log", base=2)
    right.set_xticks(lengths[::2], [f"{i:,}" for i in lengths[::2]])
    right.set_xlabel(r"Check length $m$ with $H=m^2$")
    right.set_ylabel(r"Constructed ratio divided by $H$")
    right.set_ylim(.2, .64)
    right.set_xlim(100, lengths[-1]*1.4)
    right.tick_params(axis="x", labelsize=8)
    right.text(.96, .11, "Effort floor 0.01\nGrouped sums over phases", transform=right.transAxes, ha="right",
               fontsize=8.6, color=OCHRE)
    right.annotate(f"{y[-1]:.3f}", (lengths[-1], y[-1]), xytext=(-18, -16), textcoords="offset points",
                   color=OCHRE, weight="bold", fontsize=8.5)
    for ax in (left, right):
        ax.grid(axis="y", linewidth=.55, alpha=.65)
    save(fig, out, "critical_window")


def direct_checks():
    examples = []
    for m in (32, 48, 64, 80, 96, 128, 144, 192, 256):
        plan = design(m)
        obs, calc = simulate(plan), compressed(plan)
        require(obs["lost"] == calc["lost"], "Different cumulative signs")
        require(all(np.isclose(obs[k], calc[k], rtol=2.e-10, atol=1.e-12)
                    for k in ("ratio", "max_command")), "Direct and grouped costs disagree")
        examples.append(obs)
    return examples


def main(results):
    ordering.verify()
    bounds = compare_enclosures()
    demo = direct_checks()
    growth = [compressed(growing(2**j)) for j in range(7, 18)]
    require(all(x["lost"] == 0 and x["min_scaled_phase_saving"] > 0 for x in growth),
            "Growth illustration contains an ineligible example")
    summary = dict(bounds=len(bounds), denominator=intervals.SCALE, price=.01,
                   directly_checked=sum(s["checked"] for s in demo),
                   direct_lost=sum(s["lost"] for s in demo),
                   direct_ineligible=[s["m"] for s in demo if not s["eligible"]],
                   eligible_checked=sum(s["checked"] for s in demo if s["eligible"]),
                   individual_adverse_on_eligible=sum(s["adverse"] for s in demo if s["eligible"]),
                   ratio_limit=growth[-1]["limit"], grouped_ratio_over_h=growth[-1]["ratio_over_h"])
    folder = results/"wave10_archive/theory"
    folder.mkdir(exist_ok=True, parents=True)
    for file, rows in (("critical", bounds), ("critical_direct", demo), ("critical_grouped", growth)):
        with (folder/(file+".csv")).open("w", newline="", encoding="ascii") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(rows)
    (folder/"critical.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                        encoding="utf8", newline="\n")
    draw(results/"wave10_figures", growth)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT/"results")
    main(cli.parse_args().results)
