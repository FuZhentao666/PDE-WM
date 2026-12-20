"""Display the registered failure limit alongside descriptive gains on the same Jets starts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import BLUE, TEAL, OCHRE, INK, RED, GRAY, STROKE, rows, save, style
import matplotlib.pyplot as plt
import numpy as np

POLICIES = ("contrast", "state", "direct", "fir")
LABELS = ("C", "S", "D", "FIR")
ENDS = (20, 50, 100, 200, 500)


def read(folder):
    info = json.loads((folder/"validation.json").read_bytes())
    risk = info["precision"]
    if not (info["blocks"] == risk["blocks"] == 320 and info["starts"] == risk["starts"] == 81920
            and 0 <= risk["observed"] <= risk["upper95"] <= 1 and info["bootstrap_draws"] == 20000
            and info["new_pairwise_tests"] == 0):
        raise ValueError("Missing precision study")
    data = {}
    for table in ("policy", "paired"):
        for r in rows(folder/(table+".csv")):
            if table == "policy" and r["metric"] in ("gain", "cvar10") and r["arm"] in POLICIES:
                name = r["arm"]
            elif table == "paired" and r["left"] == "contrast" and r["metric"] == "gain_pp" and r["right"] in POLICIES[1:]:
                name = r["right"]
            else:
                continue
            key = int(r["horizon"]), name, r["metric"]
            if r["blocks"] != "320" or key in data:
                raise ValueError("Unexpected comparison")
            triplet = [r[k] for k in ("mean", "ci_low", "ci_high")]
            if int(r["missing_blocks"]) > 0:
                if any(triplet):
                    raise ValueError("Mean based on incomplete data")
                data[key] = None
            else:
                x, lo, hi = map(float, triplet)
                if not np.isfinite((x, lo, hi)).all() or lo > hi:
                    raise ValueError("Missing confidence interval")
                data[key] = (x, lo, hi)
    if len(data) != 55:
        raise ValueError("Incomplete series")
    return risk, data


def render(risk, data):
    style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.7, 4.6), gridspec_kw={"width_ratios": [1.05, 1., 1.13]})
    fig.subplots_adjust(left=.04, right=.979, top=.71, bottom=.24, wspace=.33)
    fig.text(.04, .921, "Failure risk on a fresh Jets start after refitting", size=16, weight="bold")
    fig.text(.04, .845, "320 refits    /    256 common starts per fit    /    Five policies including zero    /    Nominal time step", color=GRAY, size=10)
    a.set_title("A   Joint failure through 500", loc="left", pad=13)
    a.set_axis_off()
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.text(.00, .85, f"{risk['failures']:,} / 81,920 starts", size=15, weight="bold")
    a.text(.00, .74, f"{risk['affected']} of 320 blocks affected", color=GRAY, size=10)
    a.plot([0, .94], [.65, .65], c=STROKE)
    color = TEAL if risk["below_one_percent"] else RED
    a.text(0, .52, "One-sided 95% upper limit", color=GRAY, size=10)
    a.text(0, .30, f"{100*risk['upper95']:.4f}%", weight="bold", size=23, color=color)
    a.text(0, .14, "Below 1%" if risk["below_one_percent"] else "1% target unresolved", color=color, weight="bold", size=11)
    a.text(0, .02, "One count per matched start", size=9, color=GRAY)
    b.set_title("B   Gain at 500", loc="left", pad=13)
    b.set_yticks(range(4), LABELS)
    b.set_ylim(3.63, -.65)
    b.set_xlabel("Savings relative to zero (%)")
    b.grid(axis="x")
    b.axvline(0, color=INK, lw=.7)
    for i, name in enumerate(POLICIES):
        for field, step, col, mark, lab in (("gain", -.13, TEAL, "o", "Mean"), ("cvar10", .13, BLUE, "s", "Lower tenth")):
            x = data[500, name, field]
            y = i+step
            if x is not None:
                b.plot([x[1], x[2]], [y, y], color=col, lw=2.5)
                b.annotate(f"{x[0]:.2f}", (x[0], y), xytext=(-6, 0), textcoords="offset points",
                           ha="right", va="center", color=col, size=8, weight="bold")
            else:
                b.text(.05, y, "unavailable", color=col, va="center", transform=b.get_yaxis_transform(), size=7)
            b.scatter([x[0] if x else np.nan], [y], color=col, marker=mark, s=29, zorder=4, label=lab if i == 0 else None)
    b.margins(x=.19)
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=2, frameon=False, handletextpad=.3, fontsize=8.3)
    c.set_title("C   Paired gain difference (pp)", loc="left", pad=13)
    c.set_xticks(range(5), ENDS)
    c.set_xlabel("Decisions")
    c.axhline(0, color=INK, lw=.7)
    c.grid(axis="y")
    for j, (name, label, col, mark) in enumerate(zip(POLICIES[1:], LABELS[1:], (TEAL, OCHRE, BLUE), ("o", "^", "s"))):
        series = np.array([data[h, name, "gain_pp"] or (math.nan,)*3 for h in ENDS])
        x = np.arange(5)+(j-1)*.052
        c.vlines(x, series[:, 1], series[:, 2], color=col, lw=1.2)
        c.plot(x, series[:, 0], marker=mark, c=col, ms=4.7, lw=1.2, label="C − "+label)
        if np.isnan(series[:, 0]).any():
            c.text(.02, .96-.075*j, "C − "+label+" has missing values", color=col, transform=c.transAxes, size=7)
    c.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=3, columnspacing=1.1, frameon=False, handlelength=1.2, fontsize=8.3)
    fig.text(.04, .048, "A counts alarms or missing gains.\nB and C use the block bootstrap (95%).\nSome intervals lie inside the symbols.", color=GRAY, size=8)
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path)
    arg = p.parse_args()
    save(render(*read(arg.results/"wave10_archive/jets_precision")), arg.out or arg.results/"wave10_figures", "jets_precision")
