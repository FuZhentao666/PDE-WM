"""Plot the exact empirical subset law and joint reversal counts, without interval claims."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.plot_wave10_step import GRAY,INK,OCHRE,TEAL,rows,style,save
from paper.wave10.review.majority import LOSS,LOCAL
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def draw(results,out):
    style()
    d=results/"wave10_archive/evidence"
    rec=[r for r in rows(d/"majority_size.csv") if r["env"]=="turb"]
    counts={(int(round(float(r["local_pp"])*100)),int(r["loss_pp"])):int(r["events"])
            for r in rows(d/"majority_margins.csv") if r["env"]=="turb"}
    ids=np.arange(1,257)
    if list(ids)!=[int(r["m"]) for r in rec] or len(counts)!=len(LOSS)*len(LOCAL):
        raise ValueError("Missing majority data")
    p=np.array([100*int(r["favorable"])/int(r["subsets"]) for r in rec])
    if np.argmin(p)!=1 or counts[0,0]!=7428 or not np.array_equal(p[70:],100*(1-ids[70:]/8192)):
        raise ValueError("Check published subset identities")
    grid=np.array([[counts[l,s] for s in LOSS] for l in LOCAL])
    fig,(a,b)=plt.subplots(1,2,figsize=(11.4,4.8))
    fig.subplots_adjust(top=.73,bottom=.23,left=.078,right=.98,wspace=.39)  # axes share a common baseline
    fig.text(.035,.916,"Turb    /    How often do local savings coincide with a larger total cost?",
             fontsize=14.5,weight="bold")
    fig.text(.035,.85,"32 fitted blocks    ·    256 starts per block    ·    500 decisions    ·    The one failed reference never counts as a reversal",
             fontsize=9.3,color=GRAY)
    a.set_title("A    Strict majority with no alarms",loc="left",pad=10)
    a.set_xscale("log",base=2)
    a.set_xlim(.88,294)
    ticks=[1,2,4,8,16,32,64,128,256]
    a.set_xticks(ticks,labels=ticks)
    a.set_ylim(80,101)
    a.set_yticks([80,85,90,95,100])
    a.grid(axis="y")
    a.set_xlabel("Starts sampled without replacement per block")
    a.set_ylabel("Fraction of all subsets  (%)")
    a.axvspan(71,256,color="#e7f3f1")
    a.plot(ids,p,color=TEAL,lw=1.85,zorder=2)
    a.scatter(ticks,p[np.array(ticks)-1],s=28,edgecolor="white",lw=.6,color=TEAL,zorder=3)
    a.scatter([2],[p[1]],s=34,color=OCHRE,zorder=4)
    a.text(2.25,p[1]-.55,"82.24%",weight="bold",color=OCHRE)
    a.text(1.12,p[0]-.4,"90.67%",color=TEAL,weight="bold")
    a.text(264,95.03,"96.88%",ha="right",color=TEAL,weight="bold")
    a.text(.47,.45,"Beyond 70 starts only the failed\nreference can prevent a majority.",
           color=INK,transform=a.transAxes,va="center",fontsize=8.6)
    b.set_title("B    Starts exceeding both thresholds",loc="left",pad=10)
    palette=LinearSegmentedColormap.from_list("sequential",["#f4f7f8","#c3e6e2","#55aea7","#097672","#11425a"])
    b.imshow(grid,vmin=0,vmax=8192,cmap=palette,aspect="auto")
    b.set_xticks(range(len(LOSS)),labels=LOSS)
    b.set_yticks(range(len(LOCAL)),labels=[f"{x/100:.2f}" for x in LOCAL])
    b.set_xlabel("Long-run excess cost  (% of untreated cost)")
    b.set_ylabel("Local savings  (% of untreated cost)")
    b.tick_params(length=0,pad=6)
    for spine in b.spines.values():
        spine.set_visible(False)
    for (i,j),value in np.ndenumerate(grid):
        b.text(j,i,f"{value:,}",ha="center",va="center",fontsize=8.8,
               color="white" if value>4850 else INK)
    fig.text(.035,.048,"A averages equally over the 32 observed blocks. B counts starts out of 8,192. KS and Jets have zero reversals throughout.",
             fontsize=8.7,color=GRAY)
    save(fig,out,"majority")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    draw(a.results,a.out or a.results/"wave10_figures")
