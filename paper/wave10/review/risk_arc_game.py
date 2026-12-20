"""Outward integer loss tables and a finite observation recursion for independent raw coordinates."""
from fractions import Fraction as F
from itertools import combinations
from functools import lru_cache

import numpy as np
if __package__:
    from . import risk_renew_patch as patch
else:
    import risk_renew_patch as patch

z,Z,R,C,N,need=patch.z,patch.Z,patch.SCALE,patch.CENTER,patch.PARTS,patch.need
P=1<<32
Q=1<<22
FULL=(0,1,2,3)
AXES=("date","y","x","amplitude")
ALL=tuple(s for i in range(5) for s in combinations(FULL,i))


def down(a):
    return a//1


def up(a):
    return -((-a)//1)


def name(known):
    return "+".join(AXES[i] for i in known) or "none"


@lru_cache(None)
def vectors(axis,index,n):
    count=n//N
    return tuple(patch.vector(axis,j,n) for j in range(index*count,(index+1)*count))


def line(g,grid,n):
    """Bounds on g dot unit direction divided by the disk radius in P units."""
    x,y=g
    span=F(44,35*n)
    norm=z.root(x*x+y*y)
    out=[]
    for a,b in grid:
        center=a*x+b*y
        pad=abs(a*y-b*x)*span+norm*(span**2/2+F(1,1<<106))
        lo=down((center-pad)*P/(R*Z))
        hi=up((center+pad)*P/(R*Z))
        need(-P<=lo<=hi<=P,"linear range")
        out.append((lo,hi))
    return np.array(out,dtype=np.int64).T


@lru_cache(None)
def midpoints(axis,index,n,B):
    """Normalized drive at each subcell midpoint, rounded to Q."""
    curve=vectors(axis,index,n)
    pivot=patch.vector(axis,index,N)
    result=[]
    for point in curve:
        rows=[]
        for k in range(B):
            b=F(16*B+10*k+5,20*B)
            rows.append([z.a.near((b*a-C*v)/R,Q) for a,v in zip(point,pivot)])
        result.append(rows)
    need(all(abs(j)<=Q for t in result for v in t for j in v),"normalized disk")
    return np.asarray(result,dtype=np.int64).transpose(2,0,1)


def patch_prices(d,record,current,n,B):
    """Enclose the same parameter in every occurrence of its payment polynomial."""
    need(n in (8,16,32,64,128,256) and 1<=B<=128,"grid")
    need("failed" not in record,"incomplete polynomial")
    y,x=d["y"],d["x"]
    p=record["poly"]
    center=patch.center(current,y,x)
    axes=z.headings(current)
    fixed=p[0]-sum(g*b for g,b in zip(p[1:5],center))/R
    need(abs(fixed)<=2*Z,"intercept")
    # A common amplitude multiplies both projections. Minimize their sum as a unit.
    m=line(p[1:3],vectors(axes[0],y,n),n)
    t=line(p[3:5],vectors(axes[1],x,n),n)
    low,high=(m[:,:,None]+t[:,None,:])[...,None]
    steps=(8*B+5*np.arange(B,dtype=np.int64))[None,None,:]
    lo=down(fixed*P/Z)+((low*np.where(low>=0,steps,steps+5))//(10*B))
    hi=up(fixed*P/Z)-((-high*np.where(high<=0,steps,steps+5))//(10*B))
    # Midpoint quadratic, with a directed change bound for the whole subcell.
    coords=(*midpoints(axes[0],y,n,B)[:, :,None,:],*midpoints(axes[1],x,n,B)[:,None,:,:])
    value=np.zeros_like(lo)
    for v,(i,j) in zip(p[5:15],z.LABELS[5:15],strict=True):
        need(abs(v)<=Z,"quadratic range")
        g=(v*P)//Z
        value+=(((g*coords[i])//Q)*coords[j])//Q
    span=F(44,35*n)
    delta=(F(13,10)*span+F(1,4*B))/R+F(2,Q)
    pad=record["error"]+sum(abs(j) for j in p[15:])+2*delta*sum(abs(j) for j in p[5:15])
    # At most three P units per quadratic term for coefficient and two product roundings.
    radius=up(pad*P/Z)+30
    need(radius<=8*P,"price radius")
    lo=np.maximum(lo+value-radius,(record["lower"]*P)//Z)
    hi=np.minimum(hi+value+radius,-((-record["upper"]*P)//Z))
    need(lo.shape==(n//N,n//N,B) and (lo<=hi).all() and
         np.max(np.abs([lo.min(),hi.max()]))<=2*P,"cell or price")
    return lo,hi


def lattice(rows,v,n,B):
    need(set(rows)=={(i,j) for i in range(N) for j in range(N)},"incomplete arc coverage")
    lo=np.empty((3,n,n,B),dtype=np.int64)
    hi=np.empty_like(lo)
    q=n//N
    for (y,x),d in sorted(rows.items()):
        for j,row in enumerate(d["rows"]):
            k=j,slice(y*q,y*q+q),slice(x*q,x*q+q)
            lo[k],hi[k]=patch_prices(d,row,v,n,B)
    h=rows[0,0]["hold"]
    price=sum(h["bills"])
    lo[2]=(price-h["error"])*P//Z
    hi[2]=-((-(price+h["error"])*P)//Z)
    need((lo<=hi).all() and -2*P<=lo.min() and hi.max()<=2*P,"lattice")
    return lo,hi


def results(take,skip,Ndate,full_zero=True):
    """Unnormalized sums. The third date has multiplicity Ndate-2, even when visible."""
    need(3<=Ndate<=6 and take.dtype==skip.dtype==np.int64 and take.shape==skip.shape and take.ndim==4 and
         take.shape[0]==3 and take.min()>=0 and skip.min()>=0,"cost arrays")
    mass=Ndate*int(np.prod(take.shape[1:]))
    need(mass*int(max(take.max(),skip.max()))<1<<62,"int64 accumulator")
    def penalty(a):
        x=a.copy()
        x[2]*=Ndate-2
        return x
    data={FULL:penalty(take)}
    alt={FULL:penalty(skip)}
    if full_zero:
        stop={FULL:np.zeros_like(take)}
    else:
        stop={FULL:np.minimum(data[FULL],alt[FULL])}
    return optimize(data,alt,take.shape,stop,full_zero)


def optimize(data,alt,shape,stop,full_zero):
    def marginal(x,u):
        i=max((j for j in FULL if j not in u),key=lambda j:shape[j])
        return x[tuple(sorted((*u,i)))].sum(axis=i,keepdims=True)
    best={(FULL,0):stop[FULL]}
    for axes in reversed(ALL[:-1]):
        if axes not in data:
            data[axes]=marginal(data,axes)
            alt[axes]=marginal(alt,axes)
        stop[axes]=np.minimum(data[axes],alt[axes])
        best[axes,0]=stop[axes]
        for depth in range(1,5-len(axes)):
            if depth==4-len(axes) and full_zero:
                best[axes,depth]=np.zeros_like(stop[axes])
                continue
            estimates=[stop[axes]]
            for j in FULL:
                if j in axes:
                    continue
                child=tuple(sorted((*axes,j)))
                estimates.append(best[child,depth-1].sum(axis=j,keepdims=True))
            best[axes,depth]=np.minimum.reduce(estimates)
    fixed={name(u):int(x.sum()) for u,x in stop.items()}
    policies=[]
    for k in range(5):
        row={name(u):fixed[name(u)] for u in ALL if len(u)==k}
        amount=int(best[(),k].item())
        need(0<=amount<=min(row.values()),"adaptive comparison")
        policies.append((min(row.values()),amount))
    return fixed,policies


def endpoint(lo,hi,Ndate,cost,upper):
    if cost:
        take=np.maximum(hi if upper else lo,0)
        skip=np.maximum(-lo if upper else -hi,0)
    else:
        take=((hi if upper else lo)>0).astype(np.int64)
        skip=((lo if upper else hi)<=0).astype(np.int64)
    return results(take,skip,Ndate)


def reduced_endpoint(lo,hi,Ndate,cost,upper,slab=8):
    """Accumulate three-coordinate margins exactly. A full read costs zero.

    Never materialize a separate four-dimensional loss, a frequency-weighted
    copy or a table of decisions with all information. Each raw coordinate
    that remains after marginalization is still retained at full resolution.
    """
    shape=lo.shape
    need(3<=Ndate<=6 and 0<slab and len(shape)==4 and shape[0]==3 and
         lo.dtype==hi.dtype==np.int64 and hi.shape==shape,"input shapes")
    mass=Ndate*int(np.prod(shape[1:]))
    need(mass*max(1,int(hi.max()),-int(lo.min()))<1<<62,"integer margin")
    data,alt={},{}
    triples=[t for t in ALL if len(t)==3]
    for u in triples:
        sizes=tuple(shape[j] if j in u else 1 for j in FULL)
        data[u]=np.zeros(sizes,dtype=np.int64)
        alt[u]=np.zeros(sizes,dtype=np.int64)
    for r,count in enumerate((1,1,Ndate-2)):
        for i in range(0,shape[1],slab):
            sy=slice(i,i+slab)
            index=(slice(r,r+1),sy,slice(None),slice(None))
            l,h=lo[index],hi[index]
            need((l<=h).all(),"order of prices")
            a,b=(h,l) if upper else (l,h)
            for values,table in ((np.maximum(a,0) if cost else a>0,data),
                                 (np.maximum(-b,0) if cost else b<=0,alt)):
                for u in triples:
                    j=next(ax for ax in FULL if ax not in u)
                    pos=tuple(index[d] if d!=j else slice(None) for d in FULL)
                    table[u][pos]+=count*values.sum(axis=j,dtype=np.int64,keepdims=True)
    return optimize(data,alt,shape,{FULL:np.int64(0)},True)


def fmt(k,den,upper=False):
    m=10**12
    v=-((-k*m)//den) if upper else k*m//den
    return ("-" if v<0 else "")+str(abs(v)//m)+"."+str(abs(v)%m).zfill(12)


def bounds(lo,hi,Ndate):
    count=Ndate*int(np.prod(lo.shape[1:]))
    fixed=[]
    curves=[]
    for kind,scale in (("regret",P),("error",1)):
        a,x=reduced_endpoint(lo,hi,Ndate,kind=="regret",False)
        b,y=reduced_endpoint(lo,hi,Ndate,kind=="regret",True)
        den=count*scale
        for subset in ALL:
            j=name(subset)
            need(a[j]<=b[j],"inconsistent fixed rule")
            fixed.append(dict(metric=kind,known=j,k=len(subset),lo=fmt(a[j],den),hi=fmt(b[j],den,True)))
        for k,((p,q),(s,t)) in enumerate(zip(x,y,strict=True)):
            need(p<=s and q<=t and (k!=1 or (p==q and s==t)),"budget limits")
            curves.append(dict(metric=kind,k=k,fixed_lo=fmt(p,den),fixed_hi=fmt(s,den,True),
                               adaptive_lo=fmt(q,den),adaptive_hi=fmt(t,den,True),
                               benefit_lo=fmt(max(0,p-t),den),benefit_hi=fmt(0 if k<=1 else s-q,den,True)))
    return fixed,curves
