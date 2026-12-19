"""Plot all nine paired ControlGym contrasts and both registered win counts."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wave10_step import GRAY, INK, OCHRE, TEAL, STROKE, save, style
from pde_wm.wave10_cg_blocks import COMPARISONS
import matplotlib.pyplot as plt

TASKS = {"cg_burgers":"Burgers", "cg_ac":"Allen–Cahn", "cg_ks":"KS"}
ARM = {"half.contrast":"C","half.state":"S","half.adaptive_linear":"Half linear","half.direct":"D",
       "half.fir":"FIR","ph":"pH","linear":"Linear MPC","ph.fixed":"Fixed pH","free":"Free","zero":"Zero"}


def table(folder, name, **filters):
    out = {}
    with (folder/(name+".csv")).open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            if not all(row[k]==v for k,v in filters.items()):
                continue
            key = row["env"],row["first"],row["second"]
            if key in out:
                raise ValueError(f"Duplicated comparison {key}")
            out[key] = row
    return out


def number(s):
    v = float(s)
    if 0<abs(v)<.005:
        return "≈0"
    return f"{v:+.2f}".replace("-","−")


def grid(folder):
    votes = table(folder,"sign_tests")
    pairs = table(folder,"paired",objective="project",horizon="100",metric="gain_pp")
    expected = {(task,i,j) for task in TASKS for i,j in COMPARISONS}
    if set(pairs)!=expected or set(votes)!=expected|{(e,j,i) for e,i,j in expected}:
        raise ValueError("Missing or unregistered contrasts")
    for task in TASKS:
        for k,(i,j) in enumerate(COMPARISONS):
            v,w = votes[task,i,j],votes[task,j,i]
            m,n = int(v["wins"]),int(w["wins"])
            est = pairs[task,i,j]
            if (not (m>=0 and n>=0 and m+n<=32) or int(v["passes"])!=(m>=26)
                    or int(w["passes"])!=(n>=26) or bool(est["mean"])!=(int(est["missing_blocks"])==0)):
                raise ValueError("Unexpected validity, threshold or direction")
            if est["mean"]:
                label = "{}   [{}, {}]".format(*(number(est[h]) for h in ("mean","ci_low","ci_high")))
            else:
                label = "Unavailable"
            yield task,k,m,n,label


def draw(results,out):
    style()
    fig = plt.figure(figsize=(14.5,6.75))
    fig.text(.027,.921,"How often does each controller win on new ControlGym blocks?",size=17,weight="bold")
    fig.text(.028,.864,"ControlGym    /    100 decisions    /    32 new data and fit blocks per task    /    256 paired starts per block",
             color=GRAY,size=10.6)
    axes = {e:fig.add_axes([.16+.276*j,.159,.263,.585]) for j,e in enumerate(TASKS)}
    for j,(e,ax) in enumerate(axes.items()):
        ax.set_ylim(9.55,-.54)
        ax.set_xlim(0,100)
        ax.axis("off")
        ax.text(0,1.107,TASKS[e],size=13,weight="bold",transform=ax.transAxes)
        ax.text(0,1.028,"Valid wins",weight="bold",size=9.4,transform=ax.transAxes)
        ax.text(.422,1.028,"Difference in gain (pp)",weight="bold",size=9.4,transform=ax.transAxes)
        if not j:
            ax.text(-.5,1.028,"First vs second",weight="bold",size=9.4,transform=ax.transAxes)
        for line in [2.78,6.25]:
            ax.axhline(line,color=STROKE,lw=.8)
    for e,k,m,n,label in grid(results/"wave10_archive/cg_blocks"):
        ax = axes[e]
        y = k+.5*(k//3)
        if e=="cg_burgers":
            i,j = COMPARISONS[k]
            ax.text(-50,y,ARM[i]+" vs "+ARM[j],va="center",size=10.1,weight="bold" if k<=2 else "normal")
        ax.barh(y,23,height=.31,color="#e1e6eb",left=7)
        ax.barh(y,23*m/32,height=.31,color=TEAL,left=7)
        ax.barh(y,23*n/32,height=.31,color=OCHRE,left=30-23*n/32)
        for x,count,color in ((3,m,TEAL),(34.5,n,OCHRE)):
            ax.text(x,y,str(count),ha="center",va="center",color=color if count>=26 else GRAY,
                    weight="bold" if count>=26 else "normal",size=10.1)
        ax.text(42.2,y,label,ha="left",va="center",color=INK if label!="Unavailable" else GRAY,size=9.2)
    fig.text(.028,.099,"First arm",color=TEAL,weight="bold",size=10)
    fig.text(.097,.099,"Second arm",color=OCHRE,weight="bold",size=10)
    fig.text(.184,.099,"Bold counts pass the 54-test correction (≥26). Gray segments are tied or ineligible blocks. Intervals are pointwise 95% block bootstraps.",size=9.5)
    fig.text(.028,.043,"Positive differences favor the first arm. D predicts the action coordinates directly. C and S differ only in training loss. Invalid costs suppress the entire mean.",color=GRAY,size=9.5)
    save(fig,out,"cg_blocks")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"results/wave10_figures")
    args=p.parse_args()
    draw(args.results,args.out)
