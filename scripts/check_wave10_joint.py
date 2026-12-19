"""Cross-check joint bounds in physical coordinates on one sampled frequency."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper.wave10.review import joint, windows
from scripts.plot_wave10_step import INK, TEAL, RED, GRAY, BLUE, OCHRE, save, style
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

check = joint.check
PRICE = .01
H = 500


def greedy(z, step, direction, rho=PRICE):
    """Integrate in the lab frame. Inputs include time zero with state zero."""
    actual = np.zeros_like(z)
    prior = np.zeros_like(z)
    command = np.zeros(len(z))
    load = z[1:]-step[1:]*z[:-1]
    for t in range(1, len(z)):
        prior[t] = step[t]*actual[t-1]+load[t-1]
        command[t] = np.clip(-(prior[t]*direction[t].conjugate()).real/(1.+2.*rho), -1., 1.)
        actual[t] = prior[t]+command[t]*direction[t]
    costs = .5*np.abs(actual)**2 + rho*command**2
    return float(costs.sum()/(.5*np.vdot(z, z).real)), actual, prior, command


def pulse_charges(z, step, actual, prior, command, m):
    """Advance both hypothetical branches under zero for every available length."""
    load = z[1:]-step[1:]*z[:-1]
    y, x = prior[1:], actual[1:]
    delta = .5*(np.abs(y)**2-np.abs(x)**2)-PRICE*command[1:]**2
    low, count = float(delta.min()), len(y)
    for k in range(1, m):
        x = step[k+1:]*x[:-1]+load[k:]
        y = step[k+1:]*y[:-1]+load[k:]
        low = min(low, float((.5*(np.abs(y)**2-np.abs(x)**2)).min()))
        count += len(x)
    return low, count


def changing(m, H=H, q2=float(joint.Q2)):
    """Independently build the time-varying rotation and external input."""
    n = m-1
    a = 1/(1+2*PRICE)
    angle = 2.*math.atan(.4/n)
    d, s = math.cos(angle), math.sin(angle)
    T = min(H, m+math.ceil(math.log(.5)/math.log(d)))
    initial = np.arange(T)
    transverse = s*(1-d**initial)/(1-d)
    required = 1.-d+s*np.r_[0., transverse[:-1]]
    required[0] = 1.
    D = transverse[-1]
    g = math.hypot(D,1)/math.hypot(D,1-a)
    L = min(H-T, max(0, math.ceil(math.log(H/n**2)/(2*math.log(g)))))
    level = g**np.arange(L+1)
    tail = g**L*np.maximum(.001, (1.-.25/n)**np.arange(1,H-T-L+1))
    B = np.r_[level[1:], tail]
    z = np.r_[complex(0), 1+2*PRICE*required+.5j, (2-a)*B]
    p = np.r_[0.,required,a*B]
    angles = np.zeros(H+1)
    angles[1:T+1] = angle
    height = D
    previous = 1.
    for i, x in enumerate(B, T+1):
        old = math.atan2(height, previous)
        hyp = math.hypot(previous, height)
        direction = math.acos((1.-a)*x/hyp)
        angles[i] = direction-old
        height = hyp*math.sin(direction)
        previous = x
    check(angles.min() >= -1.e-12 and angles.max() <= .8/n, "Turn too large")
    q = math.sqrt(q2)
    scale = q**np.arange(H+1)/(2.*g**L)
    z *= scale
    step = q*np.exp(1j*angles)
    ratio, actual, prior, commands = greedy(z, step, np.ones_like(z))
    error = float(np.abs(commands+p*scale).max())
    low, pairs = pulse_charges(z, step, actual, prior, commands, m)
    check(low > 0. and error < 1.e-10 and 0 < abs(commands[1:]).min() <= abs(commands).max() <= 1.,
          f"Failed greedy actuation or future charge at {m}")
    return dict(initial=T, expanding=L, ratio=ratio, max_command_error=error, smallest_drop=low,
                smallest_command=float(abs(commands[1:]).min()), inspected=pairs)


def isolated(m, point, H=H, q2=float(joint.Q2), price=PRICE):
    check(2 <= m <= H and q2 > 0, "Invalid single pulse")
    q = math.sqrt(q2)
    c = 1.+2.*price
    weights = q**np.arange(H)
    N = weights[1:m]@weights[1:m]
    projection = .5 if point else .5*(1.-c/N)
    power = c*c+N*projection**2
    diff = weights[m:]@weights[m:]
    # Obtain the tail input by solving the independent two-dimensional Rayleigh problem.
    P = np.diag([power, diff])
    if m < H:
        J = np.array([[power + diff - (c if point else 0),diff],[diff,diff]])
        scale = np.diag(1./np.sqrt(np.diag(P)))
        _, vec = np.linalg.eigh(scale@J@scale)
        coeff = scale@vec[:, -1]
        tail = -coeff[1]/coeff[0]
    else:
        tail = 0.
    z = np.r_[complex(0), np.r_[c, np.full(m-1,projection),np.full(H-m,tail)]*weights]
    v = np.full_like(z,1j)
    v[1] = 1.
    score,x,y,action = greedy(z, np.full_like(z, q), v, price)
    check(action[1] == -1. and not np.any(action[2:]), "Failed hold")
    # Only the first pulse is nonzero. Other comparisons tie by construction.
    delta = .5*(abs(z[1:m+1])**2-abs(x[1:m+1])**2)
    delta[0] -= price
    check(np.min(delta if point else delta.cumsum()) >= -1.e-11, "Failed comparison")
    return score


def turns(H, m, k, price=PRICE):
    """Realize the long-window bound by small turns in a fixed coordinate system."""
    M = m+k-1
    sizes = np.minimum(M, H-np.arange(0,H,M))
    d = len(sizes)
    T = np.eye(d)+2*np.tril(np.sqrt(sizes[:,None]/sizes[None,:]),-1)
    _, norm, vectors = np.linalg.svd(T, full_matrices=False)
    levels = (-1.)**np.arange(d)*abs(vectors[0])/np.sqrt(sizes)
    alpha = 1/(1+2*price)
    rot = np.exp(1j*math.pi/k)
    half = (2-alpha)*rot.real/2
    check(half > 0 and half**2 > 1-alpha, "No small greedy turn")
    shrink = half+math.sqrt(half**2-(1-alpha))
    presc = (1.-shrink*rot)/abs(1.-shrink*rot)
    phases = [(-1.)**i*rot**np.arange(min(k,dt))*presc for i,dt in enumerate(sizes)]
    dirs = np.concatenate([np.r_[z, np.full(dt-len(z),(-1.)**(i+1)*1j)]
                           for i,(z,dt) in enumerate(zip(phases,sizes,strict=True))])
    z = np.r_[complex(0),np.repeat(levels,sizes)]/(4*np.sum(abs(levels)))
    score,x,_,cmd = greedy(z,np.ones_like(z),np.r_[0.,dirs],price)
    left = 0
    for i,dt in enumerate(sizes):
        active = min(k,dt)
        times = np.arange(left+1,left+active+1)
        values = x[times-1]+z[times]-z[times-1]
        check(abs(x[times]-shrink*rot*values).max() < 1e-10 and
              abs(cmd[left+active+1:left+dt+1]).sum() < 1e-8 and
              (left+active+m-1 <= left+dt or i == d-1), "Invalid turn schedule")
        left += dt
    lower = shrink**(2*k*d)*norm[0]**2
    check(score >= lower-1.e-9 and abs(cmd).max()<1, "Half-turn lower bound violated")
    return dict(H=H,m=m,k=k,blocks=d,price=price,constructed=score,lower=lower)


def in_bracket(value, row, prefix=""):
    low, high = [row[prefix+k]/joint.REPORT for k in ("lo", "hi")]
    check(low-1.e-10 <= value <= high+1.e-10, f"Ratio disagreement {value} outside {low,high}")


def check_all():
    two, records = joint.verify()
    error = []
    count = 0
    for r in records:
        m = r["m"]
        case = changing(m)
        check((case["initial"],case["expanding"]) == (r["initial"],r["expanding"]), "Schedule mismatch")
        count += case["inspected"]
        error.append(case["max_command_error"])
        in_bracket(case["ratio"],r)
        for point, prefix in ((True, "point_"), (False,"sum_")):
            in_bracket(isolated(m, point), r, prefix)
        r["unrestricted_lo"],r["unrestricted_hi"] = windows.interval(H, m, joint.Q2)
        check(max(r["lo"], r["point_lo"], r["sum_lo"]) <= r["unrestricted_hi"],
              "Constructed ratio exceeds a proven upper bound")
    turns_checked = [turns(h,m,math.ceil(math.sqrt(h))) for h in (100,500,2500)
                     for m in (2, math.ceil(math.sqrt(h)), h//4, h//2, h-1)]
    check(max(error) < 1.e-10 and count == sum(H*m-m*(m-1)//2 for m in range(2,H+1)),
          "Missed a pulse comparison")
    return records, turns_checked, dict(H=H, price=PRICE, q_squared=str(joint.Q2), lengths=len(records),
        ratio_scale=joint.REPORT, minimum_immediate_scale=joint.UNIT, direct_checks=count,
        exact_two_zero_price=two, point_threshold=444, cumulative_threshold=445,
        certified_point_lengths=sum(r["point_certified"] for r in records),
        certified_price_lengths=sum(r["sum_certified"] for r in records),
        turn_examples=len(turns_checked))


def draw(out, rows):
    style()
    fig, (a,b) = plt.subplots(1,2,figsize=(10.1,3.7),gridspec_kw={"width_ratios":[1.22,1.]})
    fig.subplots_adjust(left=.075,right=.982,bottom=.19,top=.83,wspace=.35)
    v = lambda key: np.asarray([r[key]/joint.REPORT for r in rows])
    x = np.array([r["m"] for r in rows])
    for ax in (a,b):
        ax.set_xlabel("Comparison length $m$ at $H=500$")
        ax.grid(axis="y")
        ax.set_ylabel("Cost ratio to zero")
    a.set_title("A    Strict improvement at every check",loc="left",pad=12)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(1.9,520)
    a.set_ylim(.03,820)
    a.set_yticks([.05,.2,1,5,25,100,500],["0.05","0.2","1","5","25","100","500"])
    a.set_xticks([2,5,10,20,50,100,200,500])
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.minorticks_off()
    a.plot(x,np.minimum(500,v("unrestricted_hi")),color=GRAY,ls="--",lw=1.55,label="Uniform upper bound")
    a.plot(x,v("lo"),color=TEAL,lw=2.2,label="Scheduled greedy path")
    a.axhline(1,color=INK,lw=.8)
    for m in [2,28,151]:
        r=v("lo")[m-2]
        a.scatter([m],[r],s=22,color=TEAL,zorder=3,clip_on=False)
        a.annotate(f"{r:.2f}",(m,r),xytext=(6 if m!=28 else -2,-16 if m!=151 else -14),
                   color=TEAL,textcoords="offset points",ha="left" if m==2 else "right",fontsize=8.5)
    a.legend(loc="lower left",frameon=False,fontsize=8.5)
    b.set_title("B    Sharp ratios near the factor of two",loc="left",pad=12)
    b.set_xlim(440.7,447.4)
    b.set_ylim(1.939,2.086)
    b.set_xticks(range(441,448))
    for key,color,shape,lab in [("point_lo",BLUE,"o","Separate charges"),
                                ("sum_lo",OCHRE,"s","All partial sums")]:
        which=(441<=x)&(x<=447)
        b.plot(x[which],v(key)[which],marker=shape,color=color,lw=1.2,ms=4.,label=lab)
    b.axhline(2,color=INK,lw=1.,ls="--")
    b.annotate("2.0016",(444,v("sum_lo")[442]),xytext=(8,8),
               textcoords="offset points",color=OCHRE,fontsize=8.5)
    b.annotate("2.0058",(443,v("point_lo")[441]),xytext=(-10,-21),
               textcoords="offset points",color=BLUE,fontsize=8.5,ha="right")
    b.legend(loc="upper right",frameon=False,fontsize=8.5)
    save(fig,out,"joint_bound")


def main(results):
    rows,turns_rows,summary = check_all()
    out=results/"wave10_archive/theory"
    out.mkdir(exist_ok=True,parents=True)
    for name, data in (("joint_bound",rows),("joint_turns",turns_rows)):
        with (out/(name+".csv")).open("w",encoding="ascii",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    (out/"joint_bound.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",
                                        encoding="utf8",newline="\n")
    draw(results/"wave10_figures", rows)
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    main(parser.parse_args().results)
