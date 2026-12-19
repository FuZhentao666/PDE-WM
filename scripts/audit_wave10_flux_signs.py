"""Count work sign changes from the executed-action ledger, with all paths retained."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import INK, BLUE, TEAL, GRAY, STROKE, OCHRE, rows, save, style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

METHODS = {"ph": (42,43,44), "linear": (42,), "gru": (42,43,44), "zero": (42,)}
MODES = ("base", "quarter", "half", "three_quarters", "fixed", "projection")
TERMS = "input drive dissipation nonlinear rounding effort accumulation".split()


def account(records):
    """Counts describe dependent paths. There is no sign test across starts or fits."""
    panels = defaultdict(dict)
    for r in records:
        k = r["env"], r["schedule"], r["method"], r["treatment"], int(r["h"])
        pair = int(r["seed"]), int(r["path"])
        if pair in panels[k]:
            raise ValueError("Repeated path")
        w, u, bias, motion, gain = [float(r[c]) for c in ("input","estimated","error","motion","gain")]
        v = u + bias
        total = sum(float(r[c]) for c in TERMS)
        if (not np.isfinite([u,v,w,total,gain]).all()
                or not np.allclose([v+motion,total],[w,gain],rtol=1e-8,atol=1e-8)):
            raise ValueError("A contribution is missing or does not close")
        panels[k][pair] = u, v, w, gain
    counts = {}
    for env, schedule, method, h in product(("jets","turb"), ("multi_jump","drift"), METHODS, (50,200,500)):
        for mode in (("zero",) if method == "zero" else MODES):
            k = env, schedule, method, mode, h
            by_path = panels.pop(k)
            if set(by_path) != set(product(METHODS[method], range(32))):
                raise ValueError("Missing or shifted design cell")
            a, b, c, g = np.array([by_path[j] for j in sorted(by_path)]).T
            counts[k] = dict(env=env, schedule=schedule, method=method, treatment=mode, horizon=h,
                             n=len(a), estimated=float(a.mean()), start=float(b.mean()),
                             integrated=float(c.mean()), gain=float(g.mean()),
                             estimated_positive=int(sum(a>0)), start_negative=int(sum(b<0)),
                             integrated_negative=int(sum(c<0)), gain_negative=int(sum(g<0)),
                             estimated_positive_start_negative=int(sum((a>0)&(b<0))),
                             estimated_positive_integrated_negative=int(sum((a>0)&(c<0))),
                             start_positive_integrated_negative=int(sum((b>0)&(c<0))))
    if panels:
        raise ValueError("Unexpected design cell")
    return counts


def draw(data, out):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(12.9,4.85), gridspec_kw={"width_ratios":[1.,1.,1.09]})
    fig.subplots_adjust(left=.121, right=.975, bottom=.261, top=.727, wspace=.48)
    fig.text(.02,.92, "The state estimate and the flow can disagree on the sign of actuator work",
             fontsize=14.5,weight="bold")
    fig.text(.021,.84, "Development replay    /    Multiple jumps    /    32 shared starts per fit    /    Positive work savings reduce cost",
             color=GRAY,fontsize=10)
    treatments = ("base","fixed","quarter","projection")
    labels = ["Adaptive","Fixed gain","¼ action","Oracle projection"]
    colors = [(BLUE,"o","Decoded state"), (OCHRE,"s","True start of period"), (TEAL,"D","Integrated over period")]
    for i, env in enumerate(("jets","turb")):
        ax = axes[i]
        ax.set_title(("A    Jets, pH","B    Turb, pH")[i],loc="left",pad=12)
        ax.set_yticks(range(4),labels if i == 0 else [""]*4)
        ax.set_ylim(3.5,-.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x",color=STROKE)
        ax.axvline(0,color=INK,lw=.85)
        for y, mode in enumerate(treatments):
            r = data[env,"multi_jump","ph",mode,500]
            vals = [r[k] for k in ("estimated","start","integrated")]
            ys = y+np.arange(-1,2)*.195
            ax.plot(vals,ys,color="#8FA5B7",lw=1.2,zorder=1)
            for x,v,(color,marker,_) in zip(vals,ys,colors):
                ax.scatter(x, v, s=31, color=color, marker=marker, edgecolors="white", lw=.4,zorder=3)
        ax.margins(x=.095)
        if i == 0:
            ax.set_xticks([-4000, 0, 4000, 8000])
            ax.set_xlim(-5500, 8550)
        ax.set_xlabel("Mean H500 contribution (pp)")
    ax = axes[2]
    ax.set_title("C    Harmful integrated work",loc="left",pad=12)
    order = [(env,method) for env in ("jets","turb") for method in ("ph","linear","gru")]
    ax.set_ylim(5.6,-.6)
    ax.set_xlim(0,1.36)
    ax.set_xticks([0,.5,1],["0","50%","100%"])
    ax.set_yticks(range(6),["Jets  ·  pH","Linear","GRU","Turb  ·  pH","Linear","GRU"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x",color=STROKE)
    ax.axhline(2.5,color=STROKE,lw=.8)
    for i,(e,m) in enumerate(order):
        r = data[e,"multi_jump",m,"base",500]
        n, hits = r["n"], r["estimated_positive_integrated_negative"]
        ax.barh(i, hits/n, height=.54, color=BLUE if m=="ph" else GRAY)
        ax.text(1.043,i,f"{hits}/{n}",va="center",size=8.4)
    ax.set_xlabel("Estimated positive, realized negative")
    fig.legend(handles=[Line2D([],[],color=c,marker=m,label=s,lw=0,ms=5.7) for c,m,s in colors],
               loc="lower left",bbox_to_anchor=(.03,.068),ncol=3,frameon=False,
               handletextpad=.3,columnspacing=1.)
    fig.text(.036,.036, "A and B follow the same executed action through three calculations. C counts dependent paths under the original controller.", color=GRAY,size=9)
    save(fig,out,"flux_signs")


def main(results, out, figures):
    records = rows(results/"wave10_archive"/"flux"/"path_contributions.csv")
    data = account(records)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"work_signs.csv").open("w",encoding="utf8",newline="") as f:
        wr = csv.DictWriter(f, fieldnames=next(iter(data.values())).keys(), lineterminator="\n")
        wr.writeheader()
        wr.writerows(data.values())
    draw(data,figures)
    print(f"Validated {len(records)} path prefixes across {len(data)} work summaries.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_archive/flux")
    p.add_argument("--figures",type=Path,default=ROOT/"results/wave10_figures")
    a = p.parse_args()
    main(a.results,a.out,a.figures)
