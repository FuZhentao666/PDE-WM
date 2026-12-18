"""Render the two complete development sweeps and the frozen paired controls."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, OCHRE, GRAY, STROKE, rows, save, style
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np


def data(results, split):
    entries = rows(results/"wave10_archive/crossflow/paired.csv")
    curves = {}
    labels = ("linear_pure", "linear_recorded", "full_pure", "full_recorded", "command_in_full", "interaction", "command_in_linear")
    for row in entries:
        if row["split"] != split or row["horizon"] != "500" or row["metric"] not in labels:
            continue
        e, j, x = row["environment"], int(row["jet"]), int(row["displacement"])
        key = e, j, x
        if row["metric"] in curves.setdefault(key, {}) or int(row["array"]) != j+x:
            raise ValueError("Duplicate or shifted curve")
        curves[key][row["metric"]] = tuple(float(row[k] or np.nan) for k in ("mean", "ci_low", "ci_high"))
    if any(set(cell) != set(labels) for cell in curves.values()):
        raise ValueError("Incomplete four-corner data")
    for cell in curves.values():
        lu, lv, nu, nv, net, interaction, linear = [cell[k][0] for k in labels]
        if all(np.isfinite(x) for x in (lu, lv, nu, nv)) and not np.allclose(
                [net, interaction, linear], [nv-nu, nv-nu-lv+lu, lv-lu], rtol=1.e-8, atol=1.e-10):
            raise ValueError("Numerical identity failure")
    return curves


def development(results, out):
    d = data(results, "development")
    if len(d) != 84:
        raise ValueError("Wrong development grid")
    style()
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), sharex=True)
    fig.subplots_adjust(left=.078, right=.979, bottom=.205, top=.795, wspace=.235, hspace=.34)
    fig.text(.036, .937, "How much does the command history matter?", fontsize=18, weight="bold")
    fig.text(.037, .889, "Same 500 control periods   /   Development only   /   Two datasets × 64 starts   /   Positive savings favor control",
             fontsize=10, color=GRAY)
    palette = [(0, BLUE, "o"), (4, OCHRE, "s")]
    labels = ("Without advection", "Full PDE", "Recorded minus pure in full PDE")
    for i, name in enumerate(("Jets", "Turb")):
        e = name.lower()
        for index, ax in enumerate(axes[i]):
            ax.set_xlim(-4.6, 20.6)
            ax.set_xticks(range(-4, 21, 4))
            ax.set_title(f"{'ABCDEF'[3*i+index]}   {name}   ·   "+labels[index], loc="left", pad=10, fontsize=10)
            ax.grid(axis="y", color=STROKE)
            ax.axhline(0., color=INK, lw=.9)
            ax.axvline(3., color=GRAY, lw=.85, ls=":", zorder=0)
            if not index:
                ax.set_ylabel("Mean saving per period")
            if i:
                ax.set_xlabel("Displacement (grid cells)")
            for j, color, marker in palette:
                xs = np.arange(-j, 21-j)
                metrics = (("linear_pure", "linear_recorded"), ("full_pure", "full_recorded"),
                           ("command_in_full",))[index]
                for metric in metrics:
                    y = [d[e, j, x][metric][0] for x in xs]
                    if not np.isfinite(y).all():
                        raise ValueError("Visible annotation required for invalid values")
                    if metric.endswith("_pure"):
                        ax.plot(xs, y, c=color, lw=1.45, ls=(0, (3, 2)), alpha=.82, zorder=2)
                    else:
                        ax.plot(xs, y, c=color, lw=1.35, marker=marker, ms=4.6, mew=.55, mec="white", zorder=3)
            pad = .23 if index == 2 else .09
            ax.margins(y=pad)
            if index == 2:
                n = sum(cell["command_in_full"][0] > 0 for k, cell in d.items() if k[0] == e)
                ax.text(.5, .936, f"Recorded saves more in {n}/42 cells", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8.2, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.92, pad=1.5))
    handles = [Line2D([], [], color=c, marker=m, lw=1.4, ms=4, label=f"Actuator shift {j}") for j, c, m in palette]
    handles += [Line2D([], [], color=INK, lw=1.25, ls="--", label="Pure-input command"),
                Line2D([], [], color=INK, lw=1.25, marker="o", ms=4, label="Recorded command"),
                Line2D([], [], color=GRAY, lw=1., ls=":", label="Three-cell displacement")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .073), frameon=False, ncol=5, fontsize=9.4)
    fig.text(.037, .046, "Savings use the untreated trajectory under the same dynamics. The pure-input estimator has privileged access to forcing. "
             "All displacements in a sweep reuse the same paths.", fontsize=9, color=GRAY)
    save(fig, out, "command_development")


def independent(results, out):
    """Display every per-step contrast, including unavailable paired cells."""
    d = data(results, "independent")
    keys = {0: (0, 2, 3, 4, 8, 16), 4: (0, 2, 3, -4, 8, 16)}
    expected = {(e, j, x) for e in ("jets", "turb") for j, offsets in keys.items() for x in offsets}
    if set(d) != expected:
        raise ValueError("Incorrect independent assignment")
    style()
    fig, axes = plt.subplots(2, 3, figsize=(13.7, 8.7))
    fig.subplots_adjust(left=.108, right=.968, bottom=.195, top=.808, wspace=.28, hspace=.49)
    fig.text(.038, .937, "What changes when the same commands enter a different flow?", fontsize=17.6, weight="bold")
    fig.text(.039, .884, "Recorded feedback sequence minus pure-input sequence    /    Mean saving per decision    /    32 independent blocks × 256 starts per flow",
             fontsize=10, color=GRAY)
    palette = [(0, BLUE, "o"), (4, OCHRE, "s")]
    labels = ("Stokes", "Full PDE", "Full minus Stokes")
    ticks = ("Aligned", "+2", "+3", "Crossed", "+8", "+16")
    for i, name in enumerate(("Jets", "Turb")):
        for index, ax in enumerate(axes[i]):
            ax.set_ylim(5.55, -.55)
            ax.set_yticks(np.arange(6), ticks if index == 0 else [""]*6)
            ax.tick_params(axis="y", length=0, pad=8)
            ax.spines["left"].set_visible(False)
            ax.set_title(f"{'ABCDEF'[3*i+index]}   {name}   ·   "+labels[index], loc="left", pad=9, fontsize=10.4)
            ax.grid(axis="x", color=STROKE)
            ax.axvline(0., color=INK, lw=.9)
            ax.axhspan(1.54, 2.46, color="#EBF2F6", lw=0, zorder=-1)
            for j, color, marker in palette:
                for pos, x in enumerate(keys[j]):
                    cell = d[name.lower(), j, x]
                    v, lo, hi = cell[("command_in_linear", "command_in_full", "interaction")[index]]
                    y = pos + (-.15 if j == 0 else .15)
                    if not np.isfinite([v, lo, hi]).all():
                        ax.text(.985, y, f"shift {j} unavailable", transform=ax.get_yaxis_transform(),
                                va="center", ha="right", fontsize=7, color=color)
                        continue
                    ax.plot([lo, hi], [y, y], color=color, lw=2., solid_capstyle="round")
                    ax.plot(v, y, color=color, marker=marker, ms=5., markeredgewidth=.5, markeredgecolor="white")
            ax.margins(x=.115)
    handles = [Line2D([], [], color=c, marker=m, lw=1.4, ms=4, label=f"Actuator shift {j}") for j, c, m in palette]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .102), frameon=False, ncol=2, fontsize=9.4)
    fig.text(.039, .074, "In the first two columns positive values favor the recorded commands. The last column gives the paired interaction. Horizontal scales vary.",
             fontsize=9, color=GRAY)
    fig.text(.039, .037, "Pointwise 95% intervals resample blocks. Labels give sensor displacement in cells. Crossed uses +4 or −4. All positions share the same physical inputs.",
             fontsize=9, color=GRAY)
    save(fig, out, "command_independent")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    parser.add_argument("--out", type=Path, default=ROOT/"results/wave10_figures")
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    if args.independent:
        independent(args.results, args.out)
    else:
        development(args.results, args.out)
