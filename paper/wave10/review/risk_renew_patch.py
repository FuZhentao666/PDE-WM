"""Enclose the entire continuous input law for selected two-period Turb examples on 8 by 8 arcs."""
from fractions import Fraction as F
from math import isqrt
import time
import numpy as np
if __package__:
    from . import risk_two_response as high, risk_last_law as law
else:
    import risk_two_response as high, risk_last_law as law

z,need,Z=high.last,high.need,high.Z
PARTS=8
SCALE=F(5,16)
CENTER=F(21,20)
# Half width .4 pi / 8, pi < 22/7. Cover amplitude differences exactly.
need(F(1,4)**2+CENTER*F(13,10)*F(44,35*PARTS)**2<SCALE**2,"insufficient disk")


def vector(axis,position,n=PARTS):
    """Represent a rotated unit vector using directed integer approximations to the square root and trigonometry."""
    x,y=axis
    c,s=law.angles(n)[position]
    den=isqrt((x*x+y*y)<<240)*Z
    return (F((x*c-y*s)<<120,den),F((x*s+y*c)<<120,den))


def center(v,y,x):
    need(0<=x<PARTS and 0<=y<PARTS,"unknown cell")
    a,b=z.headings(v)
    return [CENTER*u for u in (*vector(a,y),*vector(b,x))]


def forcing(coords,degree):
    need(degree in (3,4),"polynomial order")
    n=high.COUNT[degree]
    f=np.zeros((2,n,2,64,64),np.int64)
    f[:,0,:,4,0]=[z.a.near(-2*j) for j in coords[:2]]
    f[:,0,:,0,4]=[z.a.near(-j) for j in coords[2:]]
    f[:,1,0,4,0]=z.a.near(-2*SCALE)
    f[:,2,1,4,0]=z.a.near(-2*SCALE)
    f[:,3,0,0,4]=z.a.near(-SCALE)
    f[:,4,1,0,4]=z.a.near(-SCALE)
    return z.m.real_field(f)


def response(start,coords,length,fft):
    before,r,bills,cost=start
    ops,degree=(high,4) if length==2 else (z,3)
    f=forcing(coords,degree)
    y=np.zeros_like(f)
    y[:,0]=before[:,0]
    poly=[sum(bills)]+[0]*(len(ops.LABELS)-1)
    for j in range(length):
        y,r=ops.period(y,r,f,fft)
        poly=[i+k for i,k in zip(poly,ops.polynomial(y),strict=True)]
        cost+=ops.pay(y,r)
    lo,hi=ops.bound(poly,cost)
    # Avoid storing the identically zero higher degrees.
    return dict(length=length,degree=degree,lower=lo,upper=hi,poly=poly[:495] if length==2 else poly,
                error=cost,bills=bills,prior=start[-1],radii=r)


def boxes(field,jets,action,current,L,y,x,transform=z.m.fft):
    fft=high.partition(transform)
    coord=center(current,y,x)
    start=z.prefix(field,jets,action,current,L-2,fft)
    stack=[]
    for periods in (2,1):
        stamp=time.perf_counter()
        try:
            record=response(start,coord,periods,fft)
        except ValueError as exc:
            record=dict(length=periods,failed=str(exc))
        stack.append(dict(record,seconds=time.perf_counter()-stamp))
        if periods==2 or (y==0 and x==0):
            w,r,bills,cost=start
            w,r=z.period(w,r,z.known_drive(current),fft)
            start=w,r,bills+[z.polynomial(w)[0]],cost+z.pay(w,r)
    hold=None
    if y==0 and x==0:
        hold=dict(bills=start[2],error=start[3],radii=start[1])
    return dict(y=y,x=x,L=L,rows=stack,hold=hold)


def audit(d,current,u):
    y,x,L=d["y"],d["x"],d["L"]
    need(type(y) is int and type(x) is int and 0<=y<PARTS and 0<=x<PARTS and 3<=L<=8,"cell")
    need([r["length"] for r in d["rows"]]==[2,1],"times")
    fee=z.a.near(sum(z.a.number(t)**2 for t in u)/800,Z)
    levels=[]
    for b in d["rows"]:
        if "failed" in b:
            need(not any(k in b for k in ("poly","lower","upper")),"partial")
            levels.append(-2)
            continue
        two=b["length"]==2
        ops=high if two else z
        need(b["degree"]==(4 if two else 3) and len(b["poly"])==(495 if two else 210) and
             len(b["bills"])==L+1-b["length"] and b["bills"][0]==fee and
             len(b["radii"])==2 and all(0<=a<Z for a in b["radii"]) and b["error"]>=b["prior"]>0,
             "bill or degree")
        poly=b["poly"]+[0]*(len(ops.LABELS)-len(b["poly"]))
        need(ops.bound(poly,b["error"])==(b["lower"],b["upper"]),"invalid disk")
        levels.append(int(b["lower"]>0)-int(b["upper"]<0))
    a=d["hold"]
    need((a is not None)==(y==x==0),"hold")
    if a is not None:
        need(len(a["bills"])==L+1 and a["bills"][0]==fee and len(a["radii"])==2 and a["error"]>=1,"hold cost")
    return levels
