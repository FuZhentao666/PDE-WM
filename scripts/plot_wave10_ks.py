"""KS development figures from validated, paired summary tables."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, TEAL, OCHRE, GRAY, RED, STROKE, rows, save, style
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

MODELS = ("linear", "free", "ph", "gru")
LOSSES = ("state", "contrast")
STATES = ("whole", "reflect", "zero", "shadow", "carry", "oracle")
POWERS = tuple(range(-4, 4))


def table(path, keys, expected):
    cells = rows(path)
    result = {tuple(row[k] for k in keys): row for row in cells}
    if len(cells) != len(result) or set(result) != set(expected):
        raise ValueError(f"Incomplete or duplicated comparison in {path}")
    return result


def kernel(results, out):
    style()
    folder = results/"wave10_archive/kernel"
    grid = table(folder/"arms.csv", ("model", "loss", "treatment"), product(MODELS, LOSSES, STATES))
    pairs = {(x["lhs"], x["rhs"]):x for x in rows(folder/"pairs.csv")}
    if len(pairs) != 180 or any(int(c["n"]) != 384 or int(c["invalid"]) for c in grid.values()):
        raise ValueError("A complete finite grid is required for this figure")
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 6.25), gridspec_kw={"width_ratios":[1.,1.,.72]})
    fig.subplots_adjust(top=.742, bottom=.255, left=.109, right=.973, wspace=.19)
    fig.text(.034, .927, "Same initial actuator readout, different long-run outcomes", fontsize=17, weight="bold")
    fig.text(.035, .867, "KS development    /    2 datasets × 3 paired observer labels × 64 starts    /    Six-step MPC, six updates, 500 periods", fontsize=10, color=GRAY)
    labels = [n+"   "+k for n in ("Linear", "Free", "pH", "GRU") for k in ("S", "C")]
    for i, ax in enumerate(axes):
        ax.set_yticks(range(8), labels if i == 0 else [""]*8)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.set_ylim(7.5, -.5)
        ax.spines["left"].set_visible(False)
        for y in (1.5, 3.5, 5.5):
            ax.axhline(y, color=STROKE, lw=1.3)
    for i, (ax, title, metric, tone, fmt) in enumerate(zip(
        axes[:2], ("A    Mean gain (%)", "B    Relative field error"),
        ("gain_pct", "field_error"), (TEAL, OCHRE), (".1f", ".2f"))):
        ax.set_title(title, pad=16, loc="left")
        vals = np.array([[float(grid[m, loss, t][metric]) for t in STATES] for m,loss in product(MODELS, LOSSES)])
        palette = LinearSegmentedColormap.from_list("cell", ["#F7FAFC", tone])
        im = ax.imshow(vals, interpolation="none", aspect="auto", cmap=palette)
        for j,k in np.ndindex(vals.shape):
            v = vals[j,k]
            ax.text(k, j, format(v, fmt), va="center", ha="center", size=9,
                    color="white" if im.norm(v) > .59 else INK, weight="bold" if k == 4 else "normal")
        ax.set_xticks(range(6), ("Whole","Reflect","Zero","Shadow","Carry","True Q*"), rotation=29, ha="right")
        ax.tick_params(axis="x", length=0, pad=9)
        ax.axvline(4.5, lw=2.8, color="white")
        ax.spines["bottom"].set_visible(False)
    ax = axes[2]
    ax.set_title("C    Carry minus whole (pp)", loc="left", pad=16)
    ax.axvline(0, color=INK, lw=.85)
    ax.grid(axis="x")
    ax.set_xlabel("Paired gain difference", labelpad=8)
    for j,(m, loss) in enumerate(product(MODELS, LOSSES)):
        tone = BLUE if loss == "state" else TEAL
        row = pairs[(f"{m}/{loss}/carry", f"{m}/{loss}/whole")]
        v, lo, hi = (float(row["delta_gain_pp"+s]) for s in ("", "_lo", "_hi"))
        if not np.isclose(v, float(grid[m,loss,"carry"]["gain_pct"])-float(grid[m,loss,"whole"]["gain_pct"])):
            raise ValueError("Incorrectly paired intervention")
        ax.plot((lo,hi), (j,j), color=tone, lw=1.6, solid_capstyle="round")
        ax.scatter([v], [j], marker=("o","D")[j%2], s=34, color=tone, ec="white", lw=.5, zorder=4)
    fig.text(.035,.089,"S and C use state and contrast losses. Carry retains the recursive complement. Shadow omits writeback. *True Q uses privileged information.", color=GRAY, size=9.1)
    fig.text(.035,.047,"Larger values are darker within each table. Error follows each policy’s own fields. Bars show pointwise 95% crossed intervals with only two datasets.", color=GRAY, size=9.1)
    save(fig, out, "ks_complement")


def ridge(results, out):
    style()
    folder = results/"wave10_archive/ridge"
    keys = ("joint","recursive","whole_state","whole_contrast","carry_state","carry_contrast")
    grid = table(folder/"arms.csv", ("method","power"), product(keys,map(str, POWERS)))
    fits = table(folder/"sensitivity.csv", ("dataset","power"), product(("42","202709"),map(str, POWERS)))
    changes = {(v["method"], int(v["power"])):v for v in rows(folder/"pairs.csv") if v["contrast"]=="carry_effect"}
    if len(changes) != 16 or any(int(v["n_invalid"]) for v in grid.values()):
        raise ValueError("Missing gain in the identification sweep")
    fig, axes = plt.subplots(2, 2, figsize=(12.45,8.5))
    fig.subplots_adjust(left=.099, right=.963, bottom=.176, top=.796, wspace=.255, hspace=.53)
    fig.text(.038, .932, "How ridge regularization changes linear KS control", fontsize=17, weight="bold")
    fig.text(.039, .883, "Development sweep    /    Same POD and physical costs    /    128 starts on 2 datasets    /    3 paired labels for learned observers", fontsize=10, color=GRAY)
    ticks = [rf"$10^{{{q}}}$" for q in POWERS]
    for ax, title in zip(axes.ravel(), ("A    Full six-period response", "B    One-step identification error",
                                      "C    Ordinary recursive feedback", "D    Carry minus whole under a new planner")):
        ax.set_title(title, loc="left", pad=12)
        ax.set_xticks(POWERS, ticks)
        ax.set_xlim(-4.25, 3.25)
        ax.grid(axis="y")
        ax.tick_params(axis="x", pad=5)
    a,b,c,d = axes.ravel()
    for key, marker, color in (("42","o",BLUE),("202709","s",OCHRE)):
        def curve(col):
            return np.array([float(fits[key,str(q)][col]) for q in POWERS])
        a.plot(POWERS, curve("response_norm"), lw=1.35, marker=marker, ms=4, color=color, label="Data "+key)
        b.plot(POWERS, curve("val_error")*100, lw=1.35, marker=marker, ms=4, color=color)
        b.plot(POWERS, curve("train_error")*100, lw=1.2, ls="--", color=color)
    physical = np.mean([float(r["physical_norm"]) for r in fits.values()])
    a.axhline(physical, color=INK, ls=":", lw=1.45, label="Physical mean")
    a.set_ylabel("Frobenius norm (log scale)")
    a.set_yscale("log")
    a.legend(frameon=False, fontsize=8.5, loc="upper right")
    b.set_ylabel("Relative residual (%)")
    b.legend(handles=[Line2D([],[],color=INK,ls=t,label=s) for t,s in (("-","Validation"),("--","Training"))], frameon=False, fontsize=8.5, loc="upper left")
    for ax in (c,d):
        ax.axhline(0, color=INK, lw=.75)
        ax.set_xlabel("Penalty on the summed loss", labelpad=6)
    def effect(ax, seq, metric, label, color, marker):
        point,lo,hi = [np.array([float(r[metric+s]) for r in seq]) for s in ("","_lo","_hi")]
        ax.fill_between(POWERS, lo, hi, color=color, alpha=.115, linewidth=0)
        ax.plot(POWERS, point, color=color, lw=1.6, marker=marker, ms=4.5, label=label)
    for k,title,tone,marker in (("recursive","Planner only",BLUE,"o"),("joint","Joint refit",OCHRE,"s")):
        effect(c, [grid[k,str(q)] for q in POWERS], "gain_pct", title, tone, marker)
    for k,title,tone,marker in (("carry_state","State loss",BLUE,"o"),("carry_contrast","Contrast loss",TEAL,"D")):
        effect(d,[changes[k,q] for q in POWERS], "delta_gain_pp", title, tone, marker)
    for ax in (c,d):
        ax.legend(frameon=False, fontsize=8.3, loc="best")
    c.set_ylabel("H500 gain (%)")
    d.set_ylabel("Paired difference (pp)")
    fig.text(.04,.063,"In C, the two curves share the original fit at 10⁻⁴. Only joint refitting changes the recursive filter. In D, all changes are restricted to planning.", size=9, color=GRAY)
    fig.text(.04,.03,"Shaded bands show pointwise 95% crossed intervals. The response in A is the action gradient’s mixed derivative with respect to the initial state.", size=9, color=GRAY)
    save(fig, out, "ks_regularization")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT/"results")
    p.add_argument("--out", type=Path, default=ROOT/"results/wave10_figures")
    p.add_argument("--only", choices=("kernel","ridge"))
    args = p.parse_args()
    for fn in (kernel, ridge):
        if not args.only or args.only == fn.__name__:
            fn(args.results, args.out)
