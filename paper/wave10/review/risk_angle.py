"""Conditional enclosures for a single Jets pulse, starting from the supplied initial field.

See WAVE10_RISK_ANGLE.md. The model uses exact-real Galerkin RK4 and a continuous
angle between two given headings. The old trajectory is a selected example.
"""
import argparse
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from pathlib import Path
import time
import numpy as np
if __package__:
    from . import risk_integer as m, risk_velocity as v, risk_one_phase as phase
else:
    import risk_integer as m, risk_velocity as v, risk_one_phase as phase

N = 64
Z = v.Z
Q = m.Q
need = m.need
SOURCE = phase.HASH["jets"]
FIXED = Path("results/wave10_risk/flux_demo/jets.npz")
DEGREE = 2


def number(a):
    return F(*float(a).as_integer_ratio())


def near(a,scale=Q):
    return (a*scale+F(1,2))//1


@lru_cache(None)
def pi():
    def atan(a):
        return sum(F((-1)**i,(2*i+1)*a**(2*i+1)) for i in range(48))
    s=16*atan(5)-4*atan(239)
    need(16*F(1,97*5**97)+4*F(1,97*239**97)<F(1,2**200),"pi error")
    return F(near(s,2**132),2**132)


@lru_cache(512)
def circle(x):
    """48 sine and cosine terms. Absolute input at most 7, radians."""
    need(type(x) is F and abs(x)<=7,"trig range")
    c,b=F(1),x
    re,im=c,b
    for j in range(1,48):
        c*= -x*x/((2*j-1)*(2*j))
        b*= -x*x/((2*j)*(2*j+1))
        re+=c
        im+=b
    return F(near(re,Z),Z),F(near(im,Z),Z)


def field(w):
    """Use the positive half of a binary64 input field, with at most 1/2 ulp rounding at scale Q."""
    need(w.dtype==np.complex128 and w.shape[1:]==(43,22) and np.max(np.abs(w))<=2,"fixed input")
    a=np.stack([w.real,w.imag],axis=1)
    b=np.fromiter((near(number(x)) for x in a.ravel()),dtype=np.int64).reshape(a.shape)
    z=np.zeros((len(w),2,64,64),dtype=np.int64)
    z[:,:,:22,:22]=b[:,:,:22]
    z[:,:,-21:,:22]=b[:,:,22:]
    return m.real_field(z)


def command(ctrl,jets):
    need(len(ctrl)==8 and np.max(np.abs(ctrl))<=.300001,"control box")
    u=np.array([near(number(q)) for q in ctrl],np.int64)
    return m.real_field(m.mul(m.limit(jets,2,"actuator"),u[:,None,None,None]).sum(axis=0))


def arc(sequence):
    """Exact neighbors in radians. pi() has error <2^-130."""
    a,b=map(number,(sequence[81,0],sequence[91,0]))
    need(F(7,10)<b-a<F(8,10) and F(1)<a<F(11,10),"unexpected neighboring angles")
    lo=b+F(3,5)*pi()
    hi=a+F(7,5)*pi()
    need(1<hi-lo<2,"arc length")
    return lo,hi


def center(sequence,j):
    need(0<=j<N,"wrong cell")
    lo,hi=arc(sequence)
    radius=(hi-lo)/(2*N)
    return lo+(2*j+1)*radius,radius


def forcing(row,opening=None):
    """Real full spectrum, in powers of the unit cell variable t in [-1,1]."""
    y,x,b=map(number,row)
    need(F(79,100)<b<F(131,100),"amplitude")
    if opening is None:
        theta,rho=y,F(0)
    else:
        theta,rho=opening
        need(0<rho<F(1,50),"angle width")
    c,s=circle(theta)
    e,h=circle(x)
    f=np.zeros((3 if opening else 1,2,64,64),dtype=np.int64)
    f[0,:,4,0]=[near(-2*b*c),near(-2*b*s)]
    f[0,:,0,4]=[near(-b*e),near(-b*h)]
    if opening:
        f[1,:,4,0]=[near(2*b*s*rho),near(-2*b*c*rho)]
        f[2,:,4,0]=[near(b*c*rho**2),near(b*s*rho**2)]
    return m.real_field(f)


def sequence_of(q):
    x=np.vstack([q["before"],q["after"][0]])
    cuts,_=phase.angles(x)
    need(list(cuts[cuts>=50])==[60,70,82,91],"clock")
    need(np.all(x[82:91]==x[82]),"not one forcing segment")
    arc(x)
    return x


def emit(t,z,r,poly,err):
    key=hashlib.sha256(z.astype("<i8",copy=False).tobytes()).hexdigest()
    return dict(t=t,state=key,radii=r.copy(),poly=poly.copy(),error=err)


def tick(z,r,f,gap,poly,err,transform):
    for _ in range(10):
        z,r=v.step(z,r,f,gap,transform)
    if len(r)==2:
        (a,b),(ea,eb)=v.payment(z,r)
        need(len(poly)==len(a)==len(b),"polynomial length")
        poly=[x+y-w for x,y,w in zip(poly,b,a)]
        err+=ea+eb
    return z,r,poly,err


def history(q, transform=m.fft, progress=False):
    x=sequence_of(q)
    w=field(q["initial"])[:,None]
    j=field(q["jets"])
    r=[31*v.UNIT]
    fee=sum(number(u)**2 for u in q["action"])/800
    poly,err=[0],0
    rows=[emit(0,w,r,poly,err)]
    start=time.monotonic()
    for t in range(82):
        drive=forcing(x[t])[None]
        if t<49:
            drive[0,0]+=command(q["control"][t],j)
        else:
            drive=drive.repeat(2,axis=0)
            if t==49:
                w=w.repeat(2,axis=0)
                r=r*2
                drive[1,0]+=command(q["action"],j)
                poly,err=[near(fee,Z)],1
        w,r,poly,err=tick(w,r,drive,0,poly,err,transform)
        rows.append(emit(t+1,w,r,poly,err))
        if progress and (t in (0,48,49,81) or (t+1)%5==0):
            print("prefix",t+1,"seconds",round(time.monotonic()-start,2),flush=True)
    return w,dict(source=SOURCE,cell=-1,den=Z,n=N,steps=(490+2*330),trace=rows)


def continue_from(q,origin,j,transform=m.fft,progress=False):
    x=sequence_of(q)
    w0,meta=origin
    last=meta["trace"][-1]
    check(meta,-1)
    verify_field(w0,last)
    op=center(x,j)
    gap=m.ceildiv(((op[1]+F(1,2**126))**3*Z).numerator,
                  ((op[1]+F(1,2**126))**3*Z).denominator*6)
    r=last["radii"].copy()
    w=np.zeros((2,3,2,64,64),np.int64)
    w[:,0]=w0[:,0]
    poly,err=last["poly"]+[0]*4,last["error"]
    rows=[emit(82,w,r,poly,err)]
    start=time.monotonic()
    for t in range(82,100):
        f=np.zeros_like(w)
        if t<91:
            f[:]=forcing(x[t],op)
        else:
            f[:,:1]=forcing(x[t])
        w,r,poly,err=tick(w,r,f,gap if t<91 else 0,poly,err,transform)
        rows.append(emit(t+1,w,r,poly,err))
        if progress and (t in (82,90,99) or (t+1)%5==0):
            print("cell",j,"period",t+1,"seconds",round(time.monotonic()-start,2),flush=True)
    return dict(source=SOURCE,cell=j,den=Z,n=N,parent=last["state"],gap=gap,steps=360,trace=rows)


def check(meta,j):
    need(meta["cell"]==j and meta["n"]==N and meta["den"]==Z and meta["source"]==SOURCE,
         "source or unit")
    rows=meta["trace"]
    need([x["t"] for x in rows]==list(range(83) if j<0 else range(82,101)),"incomplete trace")
    need(meta["steps"]==(1150 if j<0 else 360),"wrong number of steps")
    before=0
    for row in rows:
        t=row["t"]
        need(len(row["radii"])==(1 if t<50 else 2) and len(row["poly"])==(1 if j<0 else 5),
             "state or degree")
        need(len(row["state"])==64 and int(row["state"],16)>0,"missing record")
        need(all(type(x) is int for x in (*row["poly"],row["error"],*row["radii"])),"non-integer")
        need(all(0<=x<Z for x in row["radii"]) and before<=row["error"],"invalid radius or bound")
        before=row["error"]
        if t<50:
            need(row["poly"]==[0] and not before,"unexpected charge")
    return rows[-1]


def verify_field(w,row):
    need(w.shape==(2,1,2,64,64),"prefix shape")
    m.check_state(w)
    need(emit(82,w,[],[],0)["state"]==row["state"],"parent state mismatch")


def main():
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--cells",nargs="*",type=int,default=[])
    args=p.parse_args()
    need(len(set(args.cells))==len(args.cells) and all(0<=j<N for j in args.cells),"duplicate or invalid cell")
    args.out.mkdir(exist_ok=False,parents=True)
    q=phase.read(args.inputs,"jets")
    w,d=history(q,progress=True)
    verify_field(w,check(d,-1))
    def write(name,obj):
        (args.out/(name+".json")).write_text(json.dumps(obj,sort_keys=True,separators=(",",":")),encoding="utf8")
    write("initial",d)
    for j in args.cells:
        info=continue_from(q,(w,d),j,progress=True)
        check(info,j)
        write(f"cell{j:02d}",info)


if __name__=="__main__":
    main()
