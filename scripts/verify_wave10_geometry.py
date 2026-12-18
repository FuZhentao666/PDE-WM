"""Verify the switched forcing geometry and physical counterexamples on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from pde_wm.envs.spectral_control_envs import build_env  # noqa: E402
from pde_wm.wave10 import geometry_check as g  # noqa: E402


def source_hashes():
    paths = ["scripts/verify_wave10_geometry.py", "pde_wm/envs/spectral_control_envs.py",
             *[f"pde_wm/wave10/{k}.py" for k in ("forcing","geometry_check","physical","harmonics","teaching")]]
    return {k:hashlib.sha256((ROOT/k).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for k in paths}


def validate(item):
    name = item["environment"]
    ranks = {k:r["rank"] for k,r in item["sensors"].items()}
    desired = dict(default=4,shifted=4 if name=="ns2d_jets_switch" else 1,
                   cosine_grid=2,sine_grid=2,sufficient_grid=3)
    if ranks!=desired or item["sensors"]["sufficient_grid"]["unidentified_load_rank"]!=0:
        raise RuntimeError("Direct sensor rank or recoverability changed")
    if name=="ns2d_turb_switch":
        if item["passive"]["constant"]["sensors"]["shifted"]["bayes_sign_error"]<.49:
            raise RuntimeError("The passive ambiguity check failed")
    for run in item["pulses"].values():
        scenarios = run["scenarios"]
        for row in scenarios.values():
            raw = row["cumulative"]
            if any(raw[arm][-1]<=raw["zero"][-1] for arm in ("full","projected","matched")):
                raise RuntimeError("Pulse cost no longer exceeds zero-control cost. Check figure caption.")
        for sign,polarity in (("plus",1),("minus",-1)):
            constant,jump = (scenarios[f"{s}_{sign}"]["full_minus_projected"]
                             for s in ("constant","jump"))
            if constant[0]*polarity>=0 or jump[-1]*polarity>=0:
                raise RuntimeError("Pulse intervention changed sign")
            if (constant[-1]*polarity>0)!=(name=="ns2d_turb_switch"):
                raise RuntimeError("Terminal ranking changed")


def compute():
    torch.set_num_threads(1)
    result = dict(torch_version=str(torch.__version__),source_lf_sha256=source_hashes(),
                  inputs="Synthetic 64 by 64 fields only. No fitted models or held-out samples.",
                  overlaps=g.certified_overlaps(),systems={})
    for env,m,sigma in (("ns2d_jets_switch",36,.02),("ns2d_turb_switch",16,.03)):
        p = build_env(env)
        sites = g.sensors(m)
        d = g.arrays(p)
        item = dict(environment=env,geometry=g.verify_geometry(p),
                    sensors={key:g.visibility(d,loc) for key,loc in sites.items()},
                    damping=g.damping(p),advection=g.advection_witness(p),
                    leakage=g.leakage(p),mixed_aliases=g.mixed_aliases(p,m),
                    noise_std=sigma,shifted_history_4=g.history_report(p,sites["shifted"],sigma),
                    passive={"constant":g.blind_history(p,m,sigma),
                             "drift":g.blind_history(p,m,sigma,speed=1.)},pulses={})
        for refinement in (1,2,4):
            print(env,"constant and switched tails, refinement",refinement,flush=True)
            solver = build_env(env)
            solver.dt /= refinement
            solver.substeps *= refinement
            if abs(solver.dt*solver.substeps - p.dt*p.substeps)>1.e-12:
                raise RuntimeError("Physical control period changed")
            item["pulses"][str(refinement)] = g.pulse_experiment(solver,m)
        validate(item)
        result["systems"][env] = item
    return result


def figure(data,path):
    """Direct samples and single-pulse responses have distinct interpretations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    import numpy as np

    jet,turb = [data["systems"]["ns2d_"+e+"_switch"] for e in ("jets","turb")]
    paper, ink, faint, blue, rust, teal = "#FFFFFF","#1D2B3A","#DCE3E8","#206195","#BD4B22","#147467"
    plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,
                         "axes.titlecolor":ink,"xtick.color":ink,"ytick.color":ink,
                         "font.family":"DejaVu Sans","savefig.facecolor":paper})
    fig, axes = plt.subplots(2,2,figsize=(12,7.8),gridspec_kw={"height_ratios":[.81,1.]})
    fig.subplots_adjust(left=.105,right=.966,top=.905,bottom=.16,wspace=.34,hspace=.58)
    a,b,c,d = axes.flat
    for ax,title in zip((a,b,c,d),("A   Jet coupling to the four load modes",
                                  "B   Direct load observations in Turb",
                                  "C   Jets · one pulse followed by zero control",
                                  "D   Turb · one pulse followed by zero control")):
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12,pad=15)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0,pad=5)
    arr = np.array(jet["geometry"]["unscaled_cross"])[:,:2].T
    arr = arr / abs(arr[0,0])
    palette = LinearSegmentedColormap.from_list("intensity",[paper,"#A4D7D1",teal])
    a.imshow(np.abs(arr),aspect="auto",vmin=0,vmax=1,cmap=palette)
    a.set_yticks([0,1],["Even jets","Odd jets"])
    a.set_xticks(range(4),[r"$-\cos\,4y$",r"$\sin\,4y$",r"$-\frac{1}{2}\cos\,4x$",r"$\frac{1}{2}\sin\,4x$"])
    for i,j in np.ndindex(arr.shape):
        val = arr[i,j]
        text = f"{val:+.3f}" if abs(val)>1.e-6 else "0"
        a.text(j,i,text,ha="center",va="center",fontweight="bold",
               fontsize=12,color=paper if abs(val)>.8 else ink)
    a.set_xticks(np.arange(-.5,4),minor=True)
    a.set_yticks(np.arange(-.5,2),minor=True)
    a.grid(which="minor",color=faint,lw=1)
    a.tick_params(which="minor",length=0)
    a.set_xlabel("Normalized overlap by actuator parity",labelpad=8)
    names = ["default","shifted","cosine_grid","sine_grid","sufficient_grid"]
    labs = ["Default","Shifted","Cosine","Sine","Sufficient"]
    sensors = turb["sensors"]
    vals = np.clip([sensors[k]["explained"]*100 for k in names],0,100)
    b.barh(range(5),[100]*5,color="#EDF2F4",height=.56)
    b.barh(range(5),vals,color=[blue,blue,teal,rust,teal],height=.56)
    b.set_yticks(range(5),[f"{label}  (r={sensors[key]['rank']})" for label,key in zip(labs,names)])
    b.set_xticks([])
    b.set_xlim(0,128)
    b.invert_yaxis()
    for j,v in enumerate(vals):
        b.text(126,j,f"{v:.3f}%",ha="right",va="center",fontvariant="normal")
    b.set_xlabel("Explained load energy · noiseless linear readout")
    for ax,sys in ((c,jet),(d,turb)):
        ax.axhline(0,color="#8192A0",lw=1.)
        ax.axvline(11,color="#8192A0",lw=1.,ls=":")
        ax.grid(axis="y",color=faint,lw=.6)
        for state,color in (("plus",blue),("minus",rust)):
            for tail,ls in (("constant","-"),("jump","--")):
                key = f"{tail}_{state}"
                series = np.array([p["scenarios"][key]["full_minus_projected"]
                                   for p in sys["pulses"].values()])*1000
                x = np.arange(1,21)
                show = x>=(11 if tail=="jump" else 1)
                ax.fill_between(x,series.min(0),series.max(0),where=show,color=color,alpha=.18,lw=0)
                ax.plot(x[show],series[0,show],color=color,lw=2.1,ls=ls)
                ax.scatter(20,series[0,-1],s=20,c=color,zorder=5)
        ax.set_xticks([1,5,11,15,20])
        ax.set_xlim(.7,20.5)
        ax.set_ylim(-13.,17.)
        ax.set_xlabel("Control periods")
        ax.set_ylabel(r"$10^3\;(J_{\rm full}-J_{\rm projected})$")
    handles = [Line2D([0],[0],c=col,lw=2.4,ls=ls) for col,ls in
               [(blue,"-"),(rust,"-"),(ink,"-"),(ink,"--")]]
    fig.legend(handles,[r"Hidden state $w_+$",r"Hidden state $w_-$","Constant phase","Phase flips after 11"],
               ncol=4,loc="lower center",bbox_to_anchor=(.53,.047),frameon=False,handlelength=3.)
    fig.text(.53,.021,"Synthetic flows. Positive differences favor projection. At 20 periods every pulse costs more than zero control.",
             ha="center",fontsize=9)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"results/wave10_archive/geometry")
    parser.add_argument("--figure",action="store_true")
    args = parser.parse_args()
    data = compute()
    args.out.mkdir(parents=True,exist_ok=True)
    out = args.out/"verification.json"
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    print("Wrote",out)
    if args.figure:
        figure(data,args.out/"geometry.png")


if __name__=="__main__":
    main()
