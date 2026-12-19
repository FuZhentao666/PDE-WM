"""One-point feedback on an advected vorticity shear. Independent grid and modal updates."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.wave10.review import transport
from scripts.plot_wave10_step import INK, TEAL, OCHRE, GRAY, style, save

check = transport.check


def example(h=500, r=32, d=.01, rho=.01):
    """Complex coefficients of sqrt(2) Re(c exp(iky)), conjugate to cosine-sine notation."""
    if not (h >= 2 and r >= 1 and 0 < d < 1 and rho > 0):
        raise ValueError("Invalid physical example")
    count = (h+1)//2
    k = np.r_[np.arange(1, 2*count, 2, dtype=np.int64), 4*count*r]
    speed = np.pi/(2*count)
    nu = -np.log(d)/float(k[-1])**2
    rate = -nu*k*k - 1j*speed*k
    step = np.exp(rate)
    step[-1] = d
    z = np.linalg.norm(1/step[:-1])
    if d*z > 1:
        raise ValueError("The point sensor cannot align")
    slow = -1/(z*step[:-1].conj())
    fast = d*z + 1j*math.sqrt(1-(d*z)**2)
    b = np.r_[-slow, fast]/np.sqrt(2)
    held = b*rate/np.expm1(rate)
    start = np.r_[slow/h, fast]/step
    start /= np.linalg.norm(start)
    check(abs(np.linalg.norm(b)-1) < 2.e-15, "Invalid actuator norm")
    return dict(k=k, nu=nu, speed=speed, step=step, held=held, b=b, start=start, z=z,
                rho=rho, horizon=h, r=r, d=d)


def modal(cfg, stationary=False, match_held=False):
    """Full-field exact command computed from the integrated response, using all pairs."""
    rate = -cfg["nu"]*cfg["k"]**2-1j*cfg["speed"]*cfg["k"]*(not stationary)
    # With match_held=True the held forcing shape is unchanged. This alters the
    # sampled response when drift changes. Otherwise keep the sampled input fixed.
    b = cfg["held"]*np.expm1(rate)/rate if match_held else cfg["b"]
    price = cfg["rho"]
    fields = np.tile(cfg["start"], (2,1))
    total = np.zeros(2)
    step = np.exp(rate)
    rows = []
    for t in range(1, cfg["horizon"]+1):
        fields *= step
        v = -np.vdot(b, fields[1]).real/(np.vdot(b,b).real+2*price)
        fields[1] += v*b
        cost = .5*np.sum(abs(fields)**2,axis=1)
        cost[1] += price*v*v
        total += cost
        rows.append((t, *total, v, total[1]/total[0]))
    return np.array(rows)


def spatial(cfg, grid):
    """Sample held forcing and initial field. Compute one measurement and two costs in space."""
    k = cfg["k"]
    if grid <= 2*max(k):
        raise ValueError("Grid cannot resolve the fast component")

    def field(coef):
        spec = np.zeros(grid//2+1, dtype=complex)
        spec[k] = coef*(grid/np.sqrt(2))
        return np.fft.irfft(spec,n=grid)

    # The spatial solver sees the held profile, not the sampled input vector.
    m = np.arange(grid//2+1, dtype=float)
    rate = -cfg["nu"]*m**2-1j*cfg["speed"]*m
    step = np.exp(rate)
    integral = np.ones(len(m), dtype=complex)
    integral[1:] = np.expm1(rate[1:])/rate[1:]
    forcing = np.fft.rfft(field(cfg["held"]))*integral
    fields = np.tile(field(cfg["start"]), (2,1))
    total = np.zeros(2)
    rows = []
    for t in range(1,cfg["horizon"]+1):
        cmd = -fields[1,0]/(2*cfg["z"]*(1+2*cfg["rho"]))
        hats = np.fft.rfft(fields)*step
        hats[1] += cmd*forcing
        fields = np.fft.irfft(hats,n=grid)
        cost = .5*np.mean(fields**2, axis=1)
        cost[1] += cfg["rho"]*cmd*cmd
        total += cost
        rows.append((t, *total, cmd, total[1]/total[0]))
    return np.array(rows)

def draw(out, active, sampled, held):
    style()
    fig,(left,right) = plt.subplots(1, 2, figsize=(11.25,4.8))
    fig.subplots_adjust(left=.08,right=.976,wspace=.265,top=.74,bottom=.223)
    fig.text(.032,.912,"Transport can make one-step minimization expensive",weight="bold",fontsize=15)
    fig.text(.032,.848,"One advected shear    /    fixed initial condition, viscosity and effort price    /    cost divided by cost at zero input",
             color=GRAY,fontsize=9)
    h = active[:,0]
    left.set_title("A    A cheap first action, a costly trajectory",loc="left",pad=10)
    left.plot(h,(h+1)**2/(4*h),color=GRAY,ls="--",lw=1.25)
    left.plot(h,active[:,-1],color=OCHRE,lw=2.3)
    left.axhline(1,color=TEAL,lw=.9)
    left.scatter([500],[active[-1,-1]],color=OCHRE,s=30,zorder=3)
    left.text(218,64,"Sharp bound",color=GRAY,fontsize=8.9,rotation=28)
    left.annotate(f"{active[-1,-1]:.2f} times",(500,active[-1,-1]),xytext=(497,60),ha="right",color=OCHRE,
                  arrowprops={"arrowstyle":"-","color":OCHRE},weight="bold",fontsize=9.4)
    left.text(180,8,"Zero input",color=TEAL,fontsize=8.7)
    left.set_xticks([1,100,200,300,400,500])
    left.set_xlim(1,518)
    left.set_ylim(-4,132)
    left.set_yticks([0,25,50,75,100,125])
    left.set_ylabel("Cumulative cost ratio")
    left.set_xlabel("Scoring horizon  H")
    right.set_title("B    Changes in the first ten decisions",loc="left",pad=10)
    right.axhline(1,color=GRAY,ls=":",lw=.8)
    for data,c,label,marker,dy in [(active,OCHRE,"With drift","o",-.03),
                                    (held,INK,"No drift, same held force","s",.13),
                                    (sampled,TEAL,"No drift, same response","^",-.04)]:
        right.plot(h[:10],data[:10,-1],color=c,marker=marker,lw=1.7,ms=4.3)
        right.text(10.35,data[9,-1]+dy,label,color=c,fontsize=8.55,va="center",
                   weight="bold" if c==OCHRE else "normal")
    right.text(1.3,1.42,"Higher cost",color=OCHRE,fontsize=8.4)
    right.text(1.3,.336,"Lower cost",color=TEAL,fontsize=8.4)
    right.set_xlim(.75,16.65)
    right.set_xticks(np.arange(1,11))
    right.set_ylim(.15,3.12)
    right.set_yticks([.5,1,1.5,2,2.5,3])
    right.set_xlabel("Scoring horizon  H")
    right.set_ylabel("Cumulative cost ratio")
    for p in (left,right):
        p.grid(axis="y")
    fig.text(.032,.061,"Rapid decay of the fast mode leaves little untreated cost. At 500 decisions, untreated cost is 0.0000501 and controlled cost with drift is 0.005133.",
             fontsize=8.6,color=GRAY)
    save(fig,out,"transport_bound")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    args = p.parse_args()
    root = args.results/"wave10_archive/theory"
    root.mkdir(parents=True,exist_ok=True)
    cert = transport.verify()
    cfg = example()
    active = modal(cfg)
    check(102.47 < active[-1,-1] < 102.48 and np.all(active[:,3] != 0), "Unexpected transported ratio")
    matched = modal(cfg, stationary=True)
    held = modal(cfg, stationary=True, match_held=True)
    check(.6804 < matched[-1,-1] < .6805 and .9998 < held[-1,-1] < 1,
          "Unexpected static ratio")
    h = active[:,0]
    check(np.all(active[:,-1] <= (h+1)**2/(4*h)), "Violation of upper bound")
    check(np.ptp(np.stack([a[:,1] for a in [active,held,matched]]),axis=0).max() < 1.e-16,
          "Transport changed untreated cost")
    grids = [65536,131072]
    for grid in grids:
        r = spatial(cfg,grid)
        check(np.max(np.abs(r[:,-1]-active[:,-1])) < 1.e-8, "Spatial ratio disagreement")
        check(np.max(np.abs(r[:,1:4]-active[:,1:4])) < 1.e-12, "Spatial state or command disagreement")
    cert["spatial"] = dict(periods=cfg["horizon"],grids=grids,price=cfg["rho"],
                            fast_frequency=int(cfg["k"][-1]),odd_frequencies=len(cfg["k"])-1,
                            viscosity=cfg["nu"],drift=cfg["speed"],fast_decay=cfg["d"],
                            held_rms=float(np.linalg.norm(cfg["held"])),matching_ratio_tol=1.e-8,
                            matching_command_cost_tol=1.e-12)
    (root/"transport.json").write_text(json.dumps(cert,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    with (root/"transport.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("horizon","untreated","greedy","command","ratio","no_drift_sampled","no_drift_held","upper"))
        for i,row in enumerate(active):
            w.writerow((i+1,*row[1:],matched[i,-1],held[i,-1],float(transport.factor(i+1))))
    draw(args.results/"wave10_figures",active,matched,held)
    print("Single probe and full-field agreement, transported ratio", active[-1,-1])


if __name__=="__main__":
    main()
