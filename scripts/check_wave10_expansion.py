"""Compare four translated trigonometric pairs with the analytical separation bound."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.fft import fftfreq, fft2, ifft2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import expansion as exact

# These deterministic fields are independent of all assigned feedback starts.
EXAMPLES=((0.,0.,0.),(1.5,.5,-1.25),(2.,-1.7,.2),(-3.,1.3,2.1))
GRIDS=(("low",64,21,1),("wide",128,42,1),("fine",128,42,2))
RATES=(("jets",.01,.05,10),("turb",.001,.1,40))


def example(grid, amp, px, py):
    a=np.arange(grid)*(2*np.pi/grid)
    x,y=a[None,:]+px/4,a[:,None]+py/4
    center=-np.sin(x)*np.sin(2*y)
    half=(np.cos(x)+np.cos(2*y))/2
    fields=np.stack((center+half,center-half))
    drive=-amp*(4*np.cos(4*y)+2*np.cos(4*x))
    return fields,drive


def series(grid, t, amp, nu, px, py, p, derivative=False):
    spec=np.zeros((grid,grid),complex)
    for (j,a,b),w in p.items():
        if derivative and j==0:
            continue
        scale=(j*t**(j-1) if derivative else t**j)*amp**a*nu**b
        for (x,y),value in w.items():
            spec[y%grid,x%grid]+=float(value)*scale*np.exp(.25j*(px*x+py*y))
    return spec


def solver(grid,k,nu):
    """Full complex Fourier transforms of the flux instead of the gradient product."""
    f=fftfreq(grid,d=1./grid)
    x,y=f[None,:],f[:,None]
    q=x*x+y*y
    keep=(q>0)&(np.maximum(abs(x),abs(y))<=k)
    exact.need(3*k<grid,"Aliased grid")
    rot=1j*np.stack(np.broadcast_arrays(y,-x))/np.maximum(q,1.)
    def forward(w):
        return fft2(w,norm="forward")*keep
    def rhs(w,drive):
        vals=ifft2(w,norm="forward").real
        u,v=ifft2(rot[:,None]*w[None],norm="forward").real
        return -1j*(x*forward(vals*u)+y*forward(vals*v))-nu*q*w+drive
    return forward,rhs


def rms(spec):
    return np.sqrt(np.square(abs(spec)).sum(axis=(-2,-1)))


def exercise(env, nu, period, base_steps, scheme, n, k, multiplier, samples=EXAMPLES):
    forward,rhs=solver(n,k,nu)
    init,load=zip(*(example(n,*row) for row in samples))
    w=forward(np.concatenate(init))
    force=forward(np.repeat(np.stack(load),2,axis=0))
    p,rem,_=exact.coefficients()
    result=[]
    for j,(amp,px,py) in enumerate(samples):
        start=series(n,0.,amp,nu,px,py,p)
        exact.need(rms(start-w[2*j])<1.e-13,"Mismatched sine or cosine sign")
        check=series(n,period,amp,nu,px,py,p)
        dt=series(n,period,amp,nu,px,py,p,True)
        defect=rhs(check[None],force[2*j:2*j+1])[0]-dt
        exact.need(rms(defect-series(n,period,amp,nu,px,py,rem))<1.e-12,"Incorrect residual")
    count=base_steps*multiplier
    h=period/count
    def derivative(x):
        return rhs(x,force)
    minimum=np.full(len(samples),np.inf)
    for i in range(1,count+1):
        a=derivative(w)
        b=derivative(w+h*a/2)
        c=derivative(w+h*b/2)
        d=derivative(w+h*c)
        w=w+(a+2*b+2*c+d)*(h/6)
        minimum=np.minimum(minimum,(rms(w[::2]-w[1::2])-1)/(i*h))
    for j,(amp,px,py) in enumerate(samples):
        final=w[2*j:2*j+2]
        norm=float(rms(final[0]-final[1]))
        distance=float(rms(final[0]-series(n,period,amp,nu,px,py,p)))
        energy=.5*np.square(rms(final))
        target=.325 if abs(amp)<=2 else .3
        exact.need(minimum[j]>target and abs(energy[0]-energy[1])<1.e-13,"Failed numerical comparison")
        exact.need(amp or max(energy)<.25,"Missing unforced dissipation")
        result.append(dict(env=env,scheme=scheme,grid=n,cutoff=k,steps=count,viscosity=nu,period=period,
                           amplitude=amp,phase_x=px,phase_y=py,lower=1+target*period,
                           distance=norm,min_discrete_slope=float(minimum[j]),
                           state_energy=float(energy[0]),distance_to_polynomial=distance))
    return result


def main(results):
    out=results/"wave10_archive/theory"
    out.mkdir(parents=True,exist_ok=True)
    proof=exact.check()
    rows=[]
    for env in RATES:
        for scheme in GRIDS:
            rows.extend(exercise(*env,*scheme))
    with (out/"expansion.csv").open("w",encoding="ascii",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    data=dict(proof=proof,examples=len(rows),min_discrete_slope=min(x["min_discrete_slope"] for x in rows))
    (out/"expansion.json").write_text(json.dumps(data,indent=2)+"\n",encoding="ascii",newline="\n")
    print("Exact coefficient inequalities verified for both boxes and compared to",len(rows),"numerical paths")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    main(p.parse_args().results)
