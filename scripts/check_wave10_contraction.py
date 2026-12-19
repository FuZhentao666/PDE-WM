"""Check uniform factors, equilibrium and starting-state effects for fixed strict contractions."""
from __future__ import annotations

import argparse
import cmath
import csv
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.wave10.review import contraction as exact, driven

check = exact.need


def factor(q, gamma, rho):
    """Uniform envelope and the attaining stationary geometry."""
    check(0 < q < 1 and 0 <= gamma <= 1 and rho >= 0, "Invalid parameters")
    t = 1/(1-q*q)
    b = .5*(1+gamma)*(1+2*rho)-1
    a = gamma*t + 2*rho*((1+gamma)*t-1)
    left = 1/(1+q)
    if a > 0:
        ratio = 1+t*(t-1)/a
        g = (t-(ratio-1)*b)/ratio
        if g >= left:
            return ratio, g, math.sqrt(max(0., t*(2*g-1)-g*g)), "rotation"
    return (b*b+2*rho)/(left+b)**2, left, 0., "reflection"


def system(q, gamma, rho):
    L, g, h, kind = factor(q, gamma, rho)
    b = (1+gamma)*(1+2*rho)/2-1
    d = complex(g, h)
    z = complex(b+g, -h/(L-1))
    x = z-d
    mu = 1-1/d
    force = z*(1-mu)
    check(math.isclose(abs(mu), q, rel_tol=1.e-10, abs_tol=2.e-12), "Contraction changed")
    check(abs(mu*x+force-x-1.) < 1.e-11, "Wrong stationary pulse")
    check(math.isclose((abs(x)**2+2*rho)/abs(z)**2, L, rel_tol=2.e-10), "Incorrect sharp example")
    return L, kind, mu, force, z, x


def enumerate_cases(H=500):
    out = []
    for q, gamma, rho in product((.01, .1, .3, .65, .9, .98), (0., .01, .1, .5, .8, 1.),
                                  (0., .01, .1, 2., 20.)):
        L, kind, mu, force, z, x = system(q, gamma, rho)
        upper = driven.locate(H, q*q, gamma, rho)
        # At a controlled equilibrium the command stays fixed. The untreated state
        # is obtained here by a separate iterative evolution.
        ref = x
        J0 = 0.
        for _ in range(H):
            ref = ref*mu+force
            J0 += abs(ref)**2
        low = H*(abs(x)**2+2*rho)/J0
        check(upper <= L*(1+2.e-12) and low <= upper*(1+2.e-12), "Horizon bound inconsistency")
        out.append(dict(q=q, margin=gamma, price=rho, law=kind, horizon=H,
                        fixed_path=low, finite_factor=upper, uniform_factor=L))
    return out


def check_interval(ratio, bracket):
    left, right = (a/exact.REPORT for a in bracket)
    check(left-1.e-10*max(1., ratio) <= ratio <= right+1.e-10*max(1., ratio), "Ratio mismatch")


def compare(row):
    """Explicit pulses from the stationary state and real charge sums from both starts."""
    q = math.sqrt(float(exact.F(row["q_squared"])))
    rho = float(exact.PRICE)
    L, _, mu, f, z, x = system(q, 1., rho)
    check_interval(L, row["limit"])
    a = 1/(1+2*rho)
    # A single sensor supplies y_1 = q * omega(-theta)/sqrt(2) + Re(f).
    def advance(state):
        y = mu*state+f
        v = q*(state.real*math.cos(cmath.phase(mu))-state.imag*math.sin(cmath.phase(mu)))+f.real
        check(abs(v-y.real) < 1.e-10, "Incorrect projection")
        return y-a*v, a*v

    pulse, action = advance(x)
    other = mu*x+f
    slope = 0.
    total = 0.
    seen = {}
    difference = complex(1.)
    for j in range(1+max(row[k] for k in ("separate", "cumulative"))):
        gain = .5*(abs(other)**2-abs(pulse)**2)-rho*action*action*(j == 0)
        derivative = (pulse.conjugate()*difference).real-2*rho*action*(j == 0)
        if j == 0:
            check(gain > 0 and abs(derivative) < 1.e-11, "Greedy derivative")
            derivative = 0.
        total += gain
        slope += derivative
        if j:
            for key, val in (("separate", gain), ("cumulative", total), ("separate_min", derivative),
                             ("cumulative_min", slope)):
                if val < 0 and key not in seen:
                    seen[key] = j
        other, pulse = mu*other+f, mu*pulse+f
        difference *= mu
    check(len(seen) == 4 and all(seen[k] == row[k] for k in seen), "Pulse signs changed")
    paths = []
    for key, start in (("controlled", x), ("untreated", z)):
        state = zero = start
        actual = untreated = 0.
        first = -1
        charges = []
        for t in range(1, (1000 if key == "controlled" else 500)+1):
            state, cost = advance(state)
            zero = mu*zero+f
            actual += abs(state)**2+2*rho*cost**2
            untreated += abs(zero)**2
            if first < 0 and actual > untreated:
                first = t
            if t in row[key]["ratios"]:
                check_interval(actual/untreated, row[key]["ratios"][t])
            charges.append(actual/untreated)
            if key == "controlled":
                # Held action at X leaves X. Removing that action now and
                # waiting to length t reveals the stage cost of the free path.
                expected = z-mu**t*(z-x)
                check(abs(zero-expected) < 1.e-8 and abs(state-x) < 1.e-8, "Incorrect orbit")
        check(first == row[key]["first_loss"], "Different loss threshold")
        paths.append(charges)
    return paths


def plots(rows, archive, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"24/25": 500, "62499/62500": 1000}
    selected = {q: [] for q in labels}
    for row in rows:
        left, right = compare(row)
        q2 = row["q_squared"]
        if q2 in selected:
            for t in range(labels[q2]):
                selected[q2].append(dict(q_squared=q2, horizon=t+1, from_controlled=left[t],
                                         from_untreated=right[t] if t < len(right) else ""))
    emit(archive/"fixed_paths.csv", sum(selected.values(), []))
    ink, gray, blue, red, teal = "#17283a", "#b9c6cd", "#2c60a0", "#b65519", "#006e68"
    with plt.rc_context({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": gray, "xtick.color": ink, "ytick.color": ink}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.8), constrained_layout=True)
        data = selected["24/25"]
        x = np.arange(1, 501)
        a.plot(x, [r["from_untreated"] for r in data], color=blue, label="Untreated equilibrium")
        a.plot(x, [r["from_controlled"] for r in data], color=teal, label="Controlled equilibrium")
        a.axhline(rows[1]["limit"][0]/exact.REPORT, color=red, ls="--", label="Long-run limit")
        a.set_title(r"A   Same system, different starts ($q^2=0.96$)", loc="left", fontsize=11)
        a.set_ylabel("Cost divided by untreated cost")
        a.set_xlim(0, 500)
        a.set_ylim(0, 26)
        a.legend(loc="lower right", frameon=False, fontsize=9)
        data = selected["62499/62500"]
        h = np.arange(1, 1001)
        gain = np.array([(1.-r["from_controlled"])*100 for r in data])
        b.axhline(0., color=ink, lw=.8)
        b.plot(h, gain, color=teal, lw=2.)
        for t, label, xy in [(267, "Separate checks", (17, .34)), (483, "Cumulative checks", (412, .48)),
                             (710, "First loss", (485, -.28))]:
            b.scatter(t, gain[t-1], s=20, color=red, zorder=3)
            b.annotate(f"{label}  {t}", (t, gain[t-1]), xy, fontsize=9,
                       arrowprops=dict(arrowstyle="-", color=ink, lw=.7))
        b.set_title(r"B   Controlled start ($q^2=0.999984$)", loc="left", fontsize=11)
        b.set_xlim(0, 1000)
        b.set_ylim(-.5, .58)
        b.set_ylabel("Gain against zero (%)")
        for ax in (a, b):
            ax.set_xlabel("Decisions scored")
            ax.grid(axis="y", color=gray, alpha=.4, lw=.65)
        figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures/"fixed_drive.png", dpi=180, metadata={"Software": "Matplotlib"})
        plt.close(fig)


def emit(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def main(results):
    target = results/"wave10_archive/theory"
    target.mkdir(exist_ok=True, parents=True)
    evidence = exact.check()
    checks = enumerate_cases()
    plots(evidence, target, results/"wave10_figures")
    emit(target/"fixed_cases.csv", checks)
    out = dict(scale=exact.REPORT, cases=len(checks), systems=evidence)
    (target/"fixed_drive.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf8", newline="\n")
    print("Verified", len(checks), "envelopes and", 2*len(evidence), "initializations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    main(parser.parse_args().results)
