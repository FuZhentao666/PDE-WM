"""Visualize matched one-period deletions at an event time and at a fixed time."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, GRAY, TEAL, RED, OCHRE, STROKE, save, style, rows
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

LAWS = ("AV", "VF", "AF")
NAMES = ("Drive", "Advection", "Viscosity")
PROPOSALS = ("contrast_veto", "oracle_veto")
COLOURS = (TEAL, OCHRE, BLUE)
TOTAL = 2048


def read(folder):
    table = {}
    for r in rows(folder/"interventions.csv"):
        key = tuple(r[k] for k in ("env", "scheme", "policy", "timing", "law", "endpoint"))
        if key in table or int(r["assigned"]) != TOTAL or int(r["invalid_pair"]) or (
                int(r["eligible"]) != int(r["both"])):
            raise ValueError("Missing or duplicate intervention")
        table[key] = r
    if len(table) != 576:
        raise ValueError("Incomplete physics comparison")
    return table


def rate(r, key):
    y, lo, hi = int(r[key])/TOTAL, float(r[key+"_lo"]), float(r[key+"_hi"])
    if not (0 <= lo <= hi <= 1 and 0 <= y <= int(r["eligible"])/TOTAL):
        raise ValueError("Invalid intervention interval")
    return np.array([y, lo, hi])*100


def point(ax, row, pos, colour, shape="o", key="clear_removed", sign=1):
    x, lo, hi = sign*rate(row, key)
    ax.plot([lo, hi], [pos, pos], lw=1.6, color=colour, solid_capstyle="round")
    ax.scatter(x, pos, s=22, marker=shape, color=colour, edgecolor="white", linewidth=.36, zorder=3)


def legend(ax, col, labels, shapes):
    handles = [Line2D([], [], color=c, marker=m, markersize=4.8, lw=0, label=lab)
               for c, lab, m in zip(col, labels, shapes, strict=True)]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.225),
              fontsize=8.5, ncol=len(col), handletextpad=.26, handlelength=.9, columnspacing=1.1)


def render(data, compact=False):
    style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.5, 3.65 if compact else 4.85),
                                   gridspec_kw={"width_ratios": (1.02, 1, 1.)})
    fig.subplots_adjust(left=.093, right=.975, bottom=.26, top=.885 if compact else .71, wspace=.44)
    if not compact:
        fig.text(.035, .911, "Which terms reverse the cost ordering of two paths?", size=16, weight="bold")
        fig.text(.036, .83, "One period only    /    Recorded proposals, renewed veto    /    Shares of all 2,048 starts per row    /    95% block intervals",
                 size=10, color=GRAY)
    for ax, title in zip((a, b, c), ("A   First excess", "B   First excess on loss paths", "C   At decision 50"), strict=True):
        ax.set_title(title, pad=12, loc="left")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2.2)
    for j, (env, arm) in enumerate((e, k) for e in ("jets", "turb") for k in PROPOSALS):
        for d, law, col in zip((-.21, 0, .21), LAWS, COLOURS, strict=True):
            r = data[env, "fine", arm, "first", law, "paid"]
            point(a, r, j+d, col)
    a.set_xlim(-2.2, 102.2)
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_ylim(3.53, -.52)
    a.axhline(1.5, lw=.8, c=STROKE, ls="--")
    a.set_yticks(range(4), ["Jets  /  C", "Jets  /  Field", "Turb  /  C", "Turb  /  Field"])
    a.set_xlabel("Excess removed on the fine grid (%)")
    legend(a, COLOURS, ["No drive", "No advection", "No viscosity"], ["o"]*3)
    for j, law in enumerate(LAWS):
        for i, mode in enumerate(("low", "wide", "fine")):
            item = data["turb", mode, "contrast_veto", "strict", law, "paid"]
            point(b, item, j+(i-1)*.218, (GRAY, BLUE, TEAL)[i], ("^", "s", "o")[i])
        item = data["turb", "fine", "contrast_veto", "50", law, "paid"]
        point(c, item, j-.11, TEAL, "o")
        point(c, item, j+.11, RED, "s", "clear_introduced", -1)
    for ax in (b, c):
        ax.set_ylim(2.50, -.49)
        ax.set_yticks(range(3), ["No "+n.lower() for n in NAMES])
    b.set_xlim(-2, 95)
    b.set_xticks(range(0, 91, 15))
    b.set_xlabel("Turb  /  C     Excess removed (%)")
    legend(b, (GRAY, BLUE, TEAL), ["21", "42", "42, half step"], ["^", "s", "o"])
    c.set_xlim(-1.42, 4.45)
    c.set_xticks([-1, 0, 1, 2, 3, 4], [1, 0, 1, 2, 3, 4])
    c.axvline(0, lw=.95, color=INK)
    c.set_xlabel("Turb  /  C     Share changing sign (%)")
    legend(c, (RED, TEAL), ["Added (left)", "Removed (right)"], ["s", "o"])
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path)
    arg = p.parse_args()
    save(render(read(arg.results/"wave10_archive/crossing")),arg.out or arg.results/"wave10_figures","crossing")
