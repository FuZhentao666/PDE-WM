"""Matched gain contrasts and same-start reversals for the two inspection rules."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, GRAY, TEAL, OCHRE, save, style, rows
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

GROUPS = tuple((s, str(m)) for s in ("contrast", "oracle") for m in (2, 4))
LABELS = ("C    /    2 periods", "C    /    4 periods", "Field    /    2 periods", "Field    /    4 periods")
SOLVERS = ("low", "wide", "fine")


def read(folder):
    data = {}
    for table, labels in (("policy", ("gain",)), ("paired", ("gain_pp",)),
                          ("agreement", ("reversal", "separate", "missing"))):
        for r in rows(folder/(table+".csv")):
            metric = r["metric"]
            name = r.get("arm", r.get("left"))
            if r["horizon"] != "500" or metric not in labels or name == "zero":
                continue
            if table == "paired" and ("each" not in name or name.replace("each", "sum") != r["right"]):
                continue
            key = r["env"], r.get("scheme", ""), name, metric
            vals = [r[k] for k in ("mean", "ci_low", "ci_high")]
            if key in data or int(r["blocks"]) != 32:
                raise ValueError("Unexpected estimate")
            if int(r["missing_blocks"]):
                if any(vals) or table == "agreement":
                    raise ValueError("Unavailable block mean")
                data[key] = None
            else:
                x, lo, hi = map(float, vals)
                if not np.isfinite((x, lo, hi)).all() or lo > hi:
                    raise ValueError("Unordered interval")
                data[key] = (x, lo, hi)
    if len(data) != 120:
        raise ValueError("Missing comparison")
    return data


def dot(ax, y, values, color, shape="o", hollow=False, scale=1.):
    if values is None:
        ax.text(.02, y, "NA", transform=ax.get_yaxis_transform(), color=color,
                fontsize=7, va="center")
        return
    mean, low, high = (u*scale for u in values)
    ax.plot([low, high], [y, y], color=color, lw=1.5, solid_capstyle="round")
    ax.scatter(mean, y, s=24, color="white" if hollow else color, edgecolor=color,
               marker=shape, lw=1.2, zorder=4)


def draw(results, out):
    style()
    d = read(results/"wave10_archive/charge")
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.4))
    fig.subplots_adjust(left=.157, right=.966, top=.79, bottom=.162, wspace=.22, hspace=.44)
    fig.text(.04, .931, "What changes when every inspected charge must improve?", weight="bold", size=17)
    fig.text(.041, .891, "Horizon 500    /    512 new starts per task    /    Five fractions of each proposal and the same budget within each length",
             color=GRAY, size=10.3)
    legend = [Line2D([], [], lw=1.4, color=color, marker=marker, markersize=5, label=label)
              for color, marker, label in ((BLUE, "o", "Cumulative"), (TEAL, "s", "Separate"),
                                           (OCHRE, "^", "Cumulative with every charge also passing"))]
    fig.legend(handles=legend, ncol=3, frameon=False, bbox_to_anchor=(.032, .867), loc="upper left", fontsize=9.5)
    for i, env in enumerate(("jets", "turb")):
        gain, delta, loss = axes[i]
        for c, ax in enumerate(axes[i]):
            ax.set_ylim(3.5, -.5)
            ax.set_yticks(range(4), LABELS if not c else [""]*4)
            ax.tick_params(axis="y", length=0, pad=8)
            ax.grid(axis="x")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.set_title(("Gain on fine grid (%)", "Separate − cumulative (pp)", "Reversal on all three (%)")[c],
                         loc="left", size=10.4, pad=11)
            if c != 2:
                ax.axvline(0, lw=.85, color=GRAY)
                ax.margins(x=.12)
        gain.text(-.48, 1.05, ("Jets", "Turb")[i], transform=gain.transAxes, color=INK, weight="bold", size=13)
        delta.set_yticks([j+a for j in range(4) for a in (-.22, 0, .22)],
                         ["21", "42", "42h"]*4, size=7.7)
        loss.set_xlim(-4, 104)
        loss.set_xticks([0, 25, 50, 75, 100])
        for j, (source, m) in enumerate(GROUPS):
            a, b = source+"_sum"+m, source+"_each"+m
            dot(gain, j-.14, d[env, "fine", a, "gain"], BLUE)
            dot(gain, j+.14, d[env, "fine", b, "gain"], TEAL, "s")
            for n, scheme in enumerate(SOLVERS):
                dot(delta, j+(n-1)*.22, d[env, scheme, b, "gain_pp"], INK, "o", n != 2)
            for y, name, metric, col, marker in ((j-.22, a, "reversal", BLUE, "o"),
                                                 (j, a, "separate", OCHRE, "^"),
                                                 (j+.22, b, "separate", TEAL, "s")):
                dot(loss, y, d[env, "", name, metric], col, marker, scale=100.)
                if d[env, "", name, "missing"][0]:
                    loss.text(103, y, "*", size=9, color=INK)
    fig.text(.04, .085, "21 and 42 are Fourier cutoffs. 42h uses the higher cutoff and half steps. Fine-grid gains use 42h. Intervals resample the same 32 blocks.",
             size=9.1, color=GRAY)
    fig.text(.04, .05, "A reversal requires positive total immediate and preview savings with a net loss. Missing comparisons count against the event and are marked by an asterisk.",
             size=9.1, color=GRAY)
    save(fig, out, "charge")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path, default=ROOT/"results/wave10_figures")
    opt = p.parse_args()
    draw(opt.results, opt.out)
