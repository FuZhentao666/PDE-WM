"""First excess and free-distance growth at the same starts across three schemes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import INK, GRAY, STROKE, TEAL, BLUE, rows, save, style
from scripts.plot_wave10_margin import ARMS, LABELS
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

CATEGORIES = ("earlier", "same", "later", "alone", "guard_only", "neither", "mixed")
HEADERS = ("Cost\nfirst", "Same\nperiod", "Growth\nfirst", "Cost\nonly", "Growth\nonly",
           "Neither", "Mixed\norder", "Missing")
TYPES = ("stage", "loss")
FLOWS = ("jets", "turb")


def matrix(folder):
    numbers = {}
    for row in rows(folder/"paired.csv"):
        if row["scheme"] != "all":
            continue
        name = row["metric"]
        if name != "unavailable" and name not in {k+"_"+s for k in TYPES for s in CATEGORIES}:
            continue
        key = (row["env"], row["arm"], name)
        if key in numbers or row["blocks"] != "32" or row["missing_blocks"] != "0":
            raise ValueError("Incomplete or repeated event group")
        n = float(row["mean"])*512
        if not 0 <= n <= 512 or n != round(n):
            raise ValueError("A start count must be an integer")
        numbers[key] = int(n)
    if len(numbers) != 2*8*15:
        raise ValueError("Missing original start group")
    table = {}
    for env in FLOWS:
        for kind in TYPES:
            names = [kind+"_"+k for k in CATEGORIES]+["unavailable"]
            a = np.array([[numbers[env,arm,k] for k in names] for arm in ARMS])
            if not np.all(a.sum(1)==512):
                raise ValueError("Order counts do not partition the assigned starts")
            table[env,kind] = a
    return table


def draw(results, out):
    style()
    data = matrix(results/"wave10_archive/separation")
    fig, axes = plt.subplots(2, 2, figsize=(13.7, 9.3))
    fig.subplots_adjust(left=.154, right=.973, top=.805, bottom=.122, hspace=.51, wspace=.072)
    fig.text(.037, .949, "Which came first, higher cost or greater distance?", size=17, weight="bold")
    fig.text(.038, .910, "At each start, compare the first excess over inaction with the first guarded increase in distance under zero commands.",
             size=10.2, color=GRAY)
    for i, env in enumerate(FLOWS):
        for j, kind in enumerate(TYPES):
            ax = axes[i,j]
            a = data[env,kind]
            cmap = LinearSegmentedColormap.from_list("density", ["#f2f5f7", TEAL if i==0 else BLUE])
            ax.imshow(np.sqrt(a/512.), aspect="auto", vmin=0., vmax=1., cmap=cmap,
                      interpolation="nearest")
            ax.xaxis.tick_top()
            ax.set_xticks(range(8), HEADERS, fontsize=8.5)
            ax.set_yticks(range(8), LABELS if j==0 else [""]*8, fontsize=9.3)
            ax.tick_params(length=0, pad=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
            event = ("One period", "Cumulative cost")[j]
            ax.set_title(f"{'ABCD'[i*2+j]}    {env.title()}   /   {event}", loc="left", pad=12)
            for row in range(8):
                for col in range(8):
                    n = a[row,col]
                    ax.text(col, row, str(n), fontsize=9.1, ha="center", va="center",
                            color="white" if n>=152 else INK if n else GRAY,
                            weight="bold" if n>=152 else "normal")
            for edge in np.arange(.5,7):
                ax.axvline(edge, color="white", lw=1.2)
                ax.axhline(edge, color=STROKE if edge==3.5 else "white", lw=2 if edge==3.5 else 1.2)
    fig.text(.038, .065, "Each row counts 512 starts. The first six columns require the same order on all three discretizations. Darker cells indicate more starts.",
             size=9.5, color=INK)
    fig.text(.038, .038, "Only and neither refer to events observed through 500 decisions. Mixed means that the three orders differ. Missing means any unavailable history.",
             size=9.2, color=GRAY)
    save(fig, out, "separation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    draw(args.results, args.out or args.results/"wave10_figures")
