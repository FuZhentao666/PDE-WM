"""Draw the registered intersection and the marginal gains separately."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, OCHRE, GRAY, TEAL, STROKE, rows, save, style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


def values(folder):
    data = {}
    for table in ("overlap", "policy"):
        for row in rows(folder / (table + ".csv")):
            if row["horizon"] != "500":
                continue
            if table == "policy":
                if row["metric"] != "gain" or row["arm"] == "zero":
                    continue
                source, sign = row["arm"].split("_")
                key = row["environment"], source, sign, row["refine"]
            else:
                key = row["environment"], row["source"], row["metric"]
            value = np.array([float(row[k]) for k in ("mean", "ci_low", "ci_high")])
            if (key in data or int(row["blocks"]) != 32 or int(row["missing_blocks"])
                    or not np.isfinite(value).all()):
                raise ValueError(f"Incomplete or repeated summary {key}")
            data[key] = (100 if table == "overlap" else 1) * value
    counts = {}
    for r in rows(folder / "events.csv"):
        key = r["environment"], r["source"]
        cell = counts.setdefault(key, {})
        if r["dataset"] in cell or int(r["n"]) != 256 or int(r["failed"]):
            raise ValueError("Check the block denominators and any failures before plotting")
        cell[r["dataset"]] = int(r["successes"])
    for (e, s), cell in counts.items():
        hits = sum(cell.values())
        if len(cell) != 32 or not np.isclose(hits / 8192 * 100, data[e,s,"intersection"][0]):
            raise ValueError("Intersection disagrees with the registered votes")
        for sign, unique in (("half", "only_half"), ("quarter", "only_quarter")):
            if not np.isclose(data[e,s,sign][0], data[e,s,"intersection"][0]+data[e,s,unique][0]):
                raise ValueError("Incorrect set arithmetic")
    if len(counts) != 4:
        raise ValueError("Expected both flows and both sources")
    return data


def point(ax, y, values, color, marker):
    v, lo, hi = values
    ax.plot([lo, hi], [y, y], color=color, lw=2.15, zorder=2, solid_capstyle="round")
    ax.scatter([v], [y], c=[color], s=29, marker=marker, linewidths=.55,
               edgecolors="white", zorder=3)


def draw(results, out):
    d = values(results/"wave10_archive"/"signed_replay")
    style()
    fig, axes = plt.subplots(1, 3, figsize=(12.65, 4.48), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    fig.subplots_adjust(left=.106, right=.974, wspace=.48, bottom=.244, top=.747)
    fig.text(.02,.915,"Opposite commands can both help on a path, even after reassignment",
             fontsize=15, weight="bold")
    fig.text(.021,.84,"500 decisions     /     32 independent blocks per flow     /     256 starts per block     /     Pointwise 95% block intervals",
             fontsize=10, color=GRAY)
    colors = [(BLUE, "o"), (OCHRE, "s"), (TEAL, "D")]
    a, b, c = axes
    for ax in axes:
        ax.grid(axis="x", color=STROKE)
        ax.axvline(0, color=INK, lw=.75)
        ax.set_ylim(3.52, -.56)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.tick_params(axis="y", length=0, pad=6)
    a.set_title("A    Both signs save over 1%", loc="left", pad=11)
    a.set_yticks(range(4), ["Turb  ·  own", "Turb  ·  shifted", "Jets  ·  own", "Jets  ·  shifted"])
    a.set_xlim(-1.8, 27.9)
    a.set_xticks([0,5,10,15,20,25])
    a.set_xlabel("Fraction of starts")
    for i, (e, s) in enumerate((("turb","own"), ("turb","swap"), ("jets","own"), ("jets","swap"))):
        for j, label in enumerate(("half", "quarter", "intersection")):
            v = d[e,s,label]
            point(a, i+(j-1)*.225, v, *colors[j])
            if j == 2:
                a.text(v[2]+.72, i+.225, f"{v[0]:.2f}%", va="center", color=TEAL, size=8.4)
    for ax, e, title, limits, ticks in ((b, "turb", "B    Turb", (-13,12), [-10,-5,0,5,10]),
                                        (c, "jets", "C    Jets", (-79,40), [-60,-30,0,30])):
        ax.set_title(title, loc="left", pad=11)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_yticks(range(4), ["Own  +", "Own  −", "Shifted  +", "Shifted  −"])
        ax.set_xlabel("Mean gain vs untreated")
        for i, (s, sign) in enumerate((("own","plus"), ("own","minus"), ("swap","plus"), ("swap","minus"))):
            for j, ref in enumerate(("2","4")):
                point(ax, i+(j-.5)*.32, d[e,s,sign,ref], *colors[j])
    handles = [Line2D([],[], marker=m, color=k, ms=5, lw=1.7, label=label)
               for (k,m),label in zip(colors, ("Half step", "Quarter step", "Same start at both steps (A)"))]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.012,.028), ncol=3, frameon=False)
    fig.text(.545,.068,"Shifted commands come from the previous start in the block.", color=GRAY, size=9)
    save(fig, out, "signed_replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path, default=ROOT/"results"/"wave10_figures")
    args = p.parse_args()
    draw(args.results, args.out)
