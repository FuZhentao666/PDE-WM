"""Outward scalar error accounting in the velocity norm. All radii are Python integers.

A radius r is an upper bound r/Z. Input grids and coefficients are integer
multiples of 1/Q. Norm and stage budgets are derived in WAVE10_RISK_ANGLE.md.
"""
import numpy as np
if __package__:
    from . import risk_integer as m
else:
    import risk_integer as m

Z = 1 << 144
UNIT = Z//m.Q
GRID = Z//m.COARSE
BETA = 1290
up,root = m.ceildiv,m.ceilroot


def mul(x,y):
    return up(x*y,Z)


def norms(grid):
    """Safe on physical grids and consecutive differences. Inputs bounded by 20."""
    w,u,s,n=grid
    def maxabs(z):
        a=m.coarse(z)
        return (a*a).sum(axis=2).max(axis=(-2,-1))
    def one(v):
        return (root(v)+1)*GRID
    # The +1 coarse unit covers synthesis and the exact stage combination.
    wmax=np.abs(w).max(axis=(-2,-1))
    umax,smax=maxabs(u),maxabs(s)
    rows=[]
    for j in range(len(wmax)):
        A=sum(one(x) for x in smax[j])
        W=sum(up(int(x)*UNIT,2)+GRID for x in wmax[j])
        wind=[one(x) for x in umax[j]]
        L=30*sum(wind)+A+W
        tail=0
        if n is not None:
            v=[one(x) for x in n[j]]
            tail=sum(mul(a,b) for i,a in enumerate(wind) for k,b in enumerate(v) if i+k>=len(v))
        rows.append((A,L,tail))
    return rows


def compare(last,grid):
    if last is None:
        return [0]*len(grid[0])
    changed=tuple(x-y for x,y in zip(grid[:3],last[:3]))+(None,)
    return [l for a,l,t in norms(changed)]


def advance(r0, slopes, variation, gap, moving):
    """One RK4 substep. Every upper bound uses upward rounding after divisions."""
    m.need(isinstance(r0,int) and r0>=0 and isinstance(gap,int) and gap>=0,"radius")
    m.need(len(slopes)==len(variation)==4,"classical RK4")
    # The data term is common to the four stages, including its Taylor remainder.
    pad=(360000 if moving else 120000)*UNIT
    r=r0
    work=diff_sq=0
    free=r0*1200
    old=old_ext=old_res=dx=0
    for i,weight in enumerate((1,2,2,1)):
        strain,adv,tail=slopes[i]
        linear=9*Z+adv
        residual=tail+pad
        ext=mul(linear+BETA*r,r)+residual+gap
        energy=mul(mul(strain,r)+residual+gap,r)
        work+=weight*energy
        free+=weight*ext
        if i:
            diff=min(ext+old_ext,mul(linear+BETA*(r+old),dx)+mul(variation[i],old)+residual+old_res)
            diff_sq+=diff**2
        old,old_ext,old_res=r,ext,residual
        if i<3:
            den=400 if i<2 else 200
            dx=up((ext if not i else diff if i==1 else diff+ext),400)
            extra=ext**2 if not i else diff**2 if i==1 else diff*ext
            square=r0*r0+up(2*energy*Z,den)+up(extra,den**2)
            r=min(r0+up(ext,den),root(square))
    square=r0*r0+up(2*work*Z,1200)+up(diff_sq,12*200**2)
    # Endpoint rounding on the independent half, one time per coefficient.
    return min(up(free,1200),root(square))+(93 if moving else 31)*UNIT


def step(z,r,f,gap=0,transform=m.fft):
    m.need(len(z)==len(r),"unmatched radii")
    stage=z
    coeff,changes=[],[]
    rates=[]
    prev=None
    for i in range(4):
        k,grid=m.slope(stage,f,transform)
        coeff.append(norms(grid))
        changes.append(compare(prev,grid))
        rates.append(k)
        prev=grid
        if i<3:
            stage=m.stage(z,k,i+1)
    result=m.endpoint(z,rates)
    return result,[advance(r[j],[c[j] for c in coeff],[b[j] for b in changes],gap,z.shape[1]==3)
                   for j in range(len(r))]


def payment(z,r):
    poly=m.integer_energy(z)
    grad=m.norm2(z,deriv=True)
    error=[]
    for g,a in zip(grad,r):
        # Half the squared norm difference through the velocity error.
        err=mul(sum(root(s)*GRID for s in g),a)+441*mul(a,a)
        error.append(err)
    return [[v*(Z//(2*m.Q**2)) for v in row] for row in poly],error
