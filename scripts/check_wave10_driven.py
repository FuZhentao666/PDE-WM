"""Independent singular values and physical shear realization of the driven bound."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction as F
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import driven

require=driven.require


def operator(path,q,gamma,rho):
    """Rows map scalar untreated coordinates to square roots of twice the paid charges."""
    H=len(path)
    gain=2/((1+gamma)*(1+2*rho))
    gap=np.zeros(H)
    result=np.empty((H,H))
    for j,b in enumerate(path):
        free=q*gap
        free[j]+=1
        action=-gain*free if b else 0.
        result[j]=free*math.sqrt((1-gain)**2+2*rho*gain**2) if b else free
        gap=q*gap+action
    return result


def enumerate_paths(H,q,gamma,rho):
    """Test every schedule of two axes without any one-switch restriction."""
    best=ordered=0.
    for path in itertools.product((False,True),repeat=H):
        value=np.linalg.svd(operator(path,q,gamma,rho),compute_uv=False)[0]**2
        if path==tuple(sorted(path,reverse=True)):
            ordered=max(ordered,value)
        best=max(best,value)
    limit=driven.locate(H,q*q,gamma,rho)
    require(abs(best-ordered)<1.e-10 and abs(limit-best)<1.e-9,"Wrong scalar envelope or order")
    return 2**H


def construct(row):
    """Fix the forcing using an independent eigenvector of the lower-bound matrix."""
    H,k=row["horizon"],row["aligned"]
    q,gamma,rho=(math.sqrt(float(F(row["q_squared"]))),float(F(row["gamma"])),float(F(row["price"])))
    U=operator(np.arange(H)<k,q,gamma,rho)
    val,v=eigh(U.T@U,subset_by_index=[H-1,H-1])
    coeff=v[:,0]*np.sign(v[0,0])
    index=np.arange(H)
    fields=np.zeros((H,2))
    fields[index,(index>=k).astype(int)]=coeff
    prev=np.vstack([np.zeros(2),fields[:-1]])
    if k<H:
        prev[k]=(-prev[k,1],prev[k,0])
    drive=fields-q*prev
    require(abs(val[0]-row["estimate"])<max(2.e-9,2.e-12*val[0]),"Witness does not attain the bracket")
    return q,gamma,rho,k,fields,drive


def modal(q,gamma,rho,k,fields,drive):
    cost=zero=0.
    x=np.zeros(2)
    ratio=[]
    commands=[]
    output=[]
    for i,(z,f) in enumerate(zip(fields,drive,strict=True)):
        if i==k:
            x=np.array([-x[1],x[0]])
        y=q*x+f
        u=-2*y[0]/((1+gamma)*(1+2*rho))
        x=y+np.array([u,0.])
        paid=.5*x@x+rho*u*u
        saving=.5*y@y-paid
        b=.5*(x-y)@(x-y)+rho*u*u
        require(abs(saving-gamma*b)<1.e-10*max(1.,paid),"Wrong price or local margin")
        cost+=paid
        zero+=.5*z@z
        commands.append(u)
        ratio.append(cost/zero)
        output.append((i+1,*z,*f,*x,u,paid,saving,b,zero,cost))
    return np.array(output),np.asarray(commands),np.asarray(ratio)


def spatial(q,gamma,rho,k,drive,grid):
    """Fourier propagation on sampled fields. The input is applied only in the second half."""
    require(grid>=8 and grid%2==0 and 0<q<=1,"Unsupported physical grid or viscosity")
    nu=-math.log(q)
    y=2*np.pi*np.arange(grid)/grid
    K=np.fft.rfftfreq(grid,d=1/grid)
    rate=-.5*nu*K*K
    factor=np.exp(rate)
    turn=np.exp(-.5j*np.pi*K)
    source=np.full_like(K,.5)
    ok=rate!=0
    source[ok]=.5*np.expm1(rate[ok])/rate[ok]
    profile=np.sqrt(2.)*np.stack([np.cos(y),np.sin(y)])/(.5 if nu==0 else -math.expm1(-nu/2)/nu)
    w=np.zeros((2,grid))
    paid=np.zeros(2)
    commands=[]
    ratios=[]
    for j,f in enumerate(drive):
        mid=np.fft.irfft(np.fft.rfft(w)*factor*(turn if j==k else 1.),n=grid)
        # One probe at y=0 after drift, with knowledge of the present held load.
        projected=math.sqrt(q/2)*mid[1,0]+f[0]
        u=-2*projected/((1+gamma)*(1+2*rho))
        f0=f@profile
        force=np.stack([f0,f0+u*profile[0]])
        w=np.fft.irfft(np.fft.rfft(mid)*factor+np.fft.rfft(force)*source,n=grid)
        paid+=.5*np.mean(w*w,axis=1)
        paid[1]+=rho*u*u
        commands.append(u)
        ratios.append(paid[1]/paid[0])
    return np.asarray(commands),np.asarray(ratios)


def verify(row):
    q,gamma,rho,k,fields,drive=construct(row)
    _,u,_=modal(q,gamma,rho,k,fields,drive)
    scale=max(1.,1.25*np.max(abs(u)))
    fields,drive=fields/scale,drive/scale
    details,u,ratio=modal(q,gamma,rho,k,fields,drive)
    require(np.max(abs(u))<1 and np.isfinite(ratio).all() and
            abs(ratio[-1]/row["estimate"]-1)<2.e-11,"Metered path does not attain bound")
    for grid in (16,32):
        cmd,actual=spatial(q,gamma,rho,k,drive,grid)
        err=float(np.max(np.abs(actual-ratio)/np.maximum(1.,np.abs(ratio))))
        require(np.max(np.abs(cmd-u))<1.e-10 and err<1.e-9,"Spatial reconstruction failed")
    return details


def main(results):
    note=driven.verify()
    checks=0
    for H,q,gamma,rho in itertools.product(range(2,9),(.6,1.),(0.,.5,1.),(0.,.01,.5,1.)):
        checks+=enumerate_paths(H,q,gamma,rho)
    folder=results/"wave10_archive/theory"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"driven.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("q_squared gamma price step zero_cos zero_sin load_cos load_sin cos sin command stage saving margin_base untreated cost".split())
        for row in note:
            details=verify(row)
            labels=[row[k] for k in ("q_squared","gamma","price")]
            for t in details:
                writer.writerow((*labels,int(t[0]),*t[1:]))
            print(*labels,row["aligned"],float(details[-1,-1]/details[-1,-2]),flush=True)
    summary=dict(brackets=note,enumerated=checks,grids=[16,32],spatial_command_tol=1.e-10,
                 spatial_scaled_ratio_tol=1.e-9)
    (folder/"driven.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",
                                      encoding="utf8",newline="\n")
    print("Checked",checks,"short schedules and",len(note),"extremal realizations")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    main(p.parse_args().results)
