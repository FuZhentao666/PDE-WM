"""Draw the external comparison directly from the public seed table and interval records."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import INK, TEAL, OCHRE, GRAY, STROKE, rows, save, style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

TASKS = {"cg_burgers":"Burgers", "cg_ac":"Allen–Cahn", "cg_ks":"KS"}
CONTRASTS = (("half.direct", "half.adaptive_linear"), ("half.contrast", "half.state"), ("half.direct", "zero"))
TEXT = ("Direct − Linear KF", "Contrast − State", "Direct − Zero")
DATASETS = ("412213", "412229", "412241")


def estimates(folder):
    source = json.loads((folder/"statistics.json").read_text(encoding="utf-8"))
    if source["B"] != 20000 or source["bootstrap_seed"] != 20261217 or set(source["results"]) != set(TASKS):
        raise ValueError("Unexpected ControlGym study")
    observations = defaultdict(dict)
    for r in rows(folder/"seed_metrics.csv"):
        key = r["env"], r["horizon"], r["dataset_seed"], r["arm"]
        if r["model_seed"] in observations[key] or r["n"] != "256":
            raise ValueError("Wrong seed table")
        observations[key][r["model_seed"]] = r["mean_gain_pct"]
    if len(observations) != 198:
        raise ValueError("Incomplete seed table")
    table = {}
    for e, name in TASKS.items():
        for h in ("20", "100"):
            test = source["results"][e][h]["paired"]
            for r in test:
                adjusted = r.get("adjusted_project_gain_pp")
                if not adjusted:
                    continue
                label = r["method"], r["reference"]
                idx = CONTRASTS.index(label)
                blocks = []
                for d in DATASETS:
                    def mean(arm):
                        if arm == "zero":
                            return 0.
                        v = observations[e, h, d, arm]
                        expected = {"42"} if arm == "half.adaptive_linear" else {"211","223","227","229","233"}
                        if v.keys() != expected:
                            raise ValueError(f"Wrong training labels for {arm}")
                        return np.mean(list(map(float, v.values())))
                    blocks.append(mean(label[0])-mean(label[1]))
                m = r["project"]["delta_gain_pp"]["estimate"]
                lo, hi = adjusted["interval"]
                if (not np.isclose(m, np.mean(blocks), atol=2.e-12, rtol=0.) or not lo <= m <= hi
                        or adjusted["family_size"] != 9 or (e, h, idx) in table):
                    raise ValueError(f"Inconsistent comparison for {name}, H{h}, {label}")
                table[e, h, idx] = m, lo, hi, blocks
    if len(table) != 18:
        raise ValueError("Missing external comparisons")
    return table


def confirm(results, out):
    style()
    data = estimates(results/"wave10_archive/external_confirm")
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 4.85))
    fig.subplots_adjust(left=.188, bottom=.263, right=.924, top=.747, wspace=.405)
    fig.text(.033,.925, "The same observer comparison changes with the task and horizon",
             size=14.4, weight="bold")
    fig.text(.033,.864, "ControlGym   /   Three independent datasets per task, five crossed training labels and 256 resets per dataset",
             color=GRAY, size=9.8)
    for j, (e, name) in enumerate(TASKS.items()):
        ax = axes[j]
        ax.set_title(name, loc="left", pad=10, fontsize=11.5)
        ax.set_ylim(-.58, 2.61)
        ax.set_xlim(*[(-10, 75), (-4, 7), (-7, 26)][j])
        ax.set_xticks(([0, 20, 40, 60], [-3, 0, 3, 6], [-5, 0, 5, 10, 15, 20, 25])[j])
        ax.axvline(0, lw=1., color="#A3AFBA", zorder=1)
        ax.grid(axis="x", color="#E9EFF3")
        for sep in (.5,1.5):
            ax.axhline(sep, color=STROKE, lw=.8, zorder=0)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([2, 1, 0], TEXT if j == 0 else [""]*3, color=INK)
        ax.tick_params(axis="y", length=0, pad=12)
        ax.tick_params(axis="x", length=2)
        ax.set_xlabel("Gain difference (pp)", labelpad=5)
        for i in range(3):
            for h, offset, color in (("20", .16, GRAY), ("100", -.16, TEAL)):
                m, lo, hi, blocks = data[e, h, i]
                y = 2-i+offset
                if h == "100":
                    ax.scatter(blocks, [y-.12, y-.145, y-.17], marker="|", s=25, color=OCHRE, linewidths=1., zorder=4)
                ax.plot([lo, hi], [y, y], color=color, lw=1.9 if h=="100" else 1.25,
                        solid_capstyle="round", zorder=2)
                ax.scatter([m], [y], s=32 if h=="100" else 23, linewidths=1.3,
                           color=color if h=="100" else "white", edgecolors=color, zorder=3)
                ax.text(1.29, y, f"{m:+.2f}", color=color, ha="right", va="center",
                        transform=ax.get_yaxis_transform(), fontsize=8.6, weight="bold" if h=="100" else "normal")
    handles = [Line2D([], [], marker="o", color=GRAY, mfc="white", lw=1., label="H20 prefix"),
               Line2D([], [], marker="o", color=TEAL, lw=1.6, label="H100 primary"),
               Line2D([], [], marker="|", color=OCHRE, ms=8, ls="", label="H100 dataset mean")]
    fig.legend(handles=handles, ncol=3, frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(.023,.081))
    fig.text(.033,.045, "Positive favors the first arm. Bars are approximate Bonferroni bootstrap intervals for nine comparisons at each horizon. Axes differ.",
             fontsize=8.4,color=GRAY)
    save(fig,out,"external_confirm")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path, default=ROOT/"results/wave10_figures")
    args = p.parse_args()
    confirm(args.results, args.out)
