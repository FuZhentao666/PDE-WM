"""Separate, recentered RK4 work models on supported rotation sectors. Prior fields only."""
import argparse
import itertools
import math
import os
from pathlib import Path
import time

import numpy as np
if __package__:
    from . import risk_rkcert as base_work
else:
    import risk_rkcert as base_work

audit=base_work.audit
rr,need=audit.rr,audit.need
ACC,SHIFT,MAX=base_work.ACC,base_work.SHIFT,base_work.MAX
PAIR,WEIGHTS=base_work.PAIR,base_work.WEIGHTS
up,both,quad=base_work.up,base_work.both,base_work.quad
envelope,product,magnitude=base_work.envelope,base_work.product,base_work.magnitude
SECTORS=(None,*itertools.product((-1,0,1),repeat=2))
REFERENCE=1.05
SCALE=7./16.
OLD=13./64.
COS=0.6691306063588582
SIN=0.7431448254773942
BOUND=.9135


def directions(initial):
    a=initial.reshape(2,2)
    norms=np.linalg.norm(a,axis=1)
    need(((norms>.7)&(norms<1.4)).all(),"invalid phase")
    return a/norms[:,None]


def middle(old,key):
    """Local arc represented as a pi-centered rotation from this direction."""
    if key is None:
        return old.copy()
    k=np.array(key)
    return np.where(k==0,1.,COS)[:,None]*old+SIN*k[:,None]*np.stack((-old[:,1],old[:,0]),axis=1)


def chart(initial,index):
    need(index in range(10),"sector")
    key=SECTORS[index]
    mid=middle(directions(initial),key)
    coeff=mid.ravel()*(REFERENCE if index==0 else -REFERENCE)
    scale=OLD if index==0 else SCALE
    for b in (audit.MIN[0],audit.MAX[0]):
        angle=1. if index==0 else BOUND
        distance=(b-REFERENCE)**2+2*b*REFERENCE*(1.-angle)
        need(distance+1.e-7<(scale*MAX[0])**2,"sector outside chart")
    return mid,coeff,scale


def setup(spec,center,scale):
    original=base_work.setup(spec["grid"],spec["cutoff"],spec["reynolds"],spec["dt"])
    force=original[3]
    shift=np.sum(center[:,None,None]*force,axis=0)
    cols=scale*force
    need(audit.norm(shift)+MAX[0]*np.sum(audit.norm(cols))<12.,"source expansion")
    return (*original[:3],cols,*original[4:],shift)


# The following three recurrences retain the frozen audit sequence. The new
# constant force column requires a larger sparse-source rounding allowance,
# and the rate uses the actual full amplitude. Only row zero is used here.
def evaluate_stage(x, params):
    mask, packed, damp, source, visc, beta, low, high, k, n, shift = params
    velocity, gradient = audit.fft2(x[None]*packed[:, None, None])
    u, v = velocity.real, velocity.imag
    gx, gy = gradient.real, gradient.imag
    diag = -(u*gx+v*gy)
    linear = -(u[:, :1]*gx[:, 1:]+v[:, :1]*gy[:, 1:]
               +u[:, 1:]*gx[:, :1]+v[:, 1:]*gy[:, :1])
    left, right = (idx+1 for idx in PAIR)
    mixed = -(u[:, left]*gx[:, right]+v[:, left]*gy[:, right]
              +u[:, right]*gx[:, left]+v[:, right]*gy[:, left])
    q = np.concatenate((diag[:, 1:], mixed), axis=1)
    raw = np.concatenate((diag[:, :1], linear), axis=1).astype(np.complex128)
    coeff = audit.fft2(raw, reverse=True)
    physical = x*damp
    physical[:, 0] += shift
    physical[:, 1:] += source
    f = physical+.5*(coeff+audit.reflect(coeff))*mask
    # Norms of the affine field, pressure-free velocity and gradient.
    W = up(envelope(np.max(np.sqrt(both(velocity.real)**2+both(velocity.imag)**2), axis=(-2, -1)))+1.e-6)
    G = both(gradient)
    G2 = up(envelope(audit.norm(G)/n)+1.e-5)
    Ginf = up(envelope(np.max(np.sqrt(G.real*G.real+G.imag*G.imag), axis=(-2, -1)))+1.e-5)
    gamma = up(np.sqrt(np.min((low*G2[..., None])**2+(high*Ginf[..., None])**2, axis=-1)))
    flow = up(math.sqrt(2)*k*W+gamma)
    size = audit.major(audit.norm(x))
    need(np.all(size < 128.) and np.all(audit.major(audit.norm(f)) < 2.e4),
         "Outside the checked stage range")
    # Defect of the stored affine slope at the ideal stage X0 + h*a*F_prev.
    allowance = (4*audit.EPS*(n+10)*k*size**2 + audit.EPS*(12+visc*size)
                 + SHIFT*(visc+beta*(2*size+SHIFT)))
    gap = up(np.stack((allowance[:, 0], allowance[:, 1], allowance.sum(1)), axis=1))
    lap = magnitude(x*damp)
    polynomial = product(x, physical)
    matrix_error = up(ACC*np.sum(size*(visc*size+12), axis=1))
    return f, q, gamma, flow, gap, lap, polynomial, matrix_error


def bound_stage(x, r, dx, previous, params):
    visc, beta = params[4:6]
    f, q, gamma, flow, gap, lap, polynomial, matrix_error = evaluate_stage(x, params)
    C = up(quad(q)+gap)
    ext = up((visc+flow+beta*r)*r+C)
    work = up((gamma*r+C)*r)
    z, p, d = r.T
    additive = up(flow[:, 2]*z+C[:, 2])
    ext[:, 2] = np.minimum(up(ext[:, 0]+ext[:, 1]),
                           up((visc+flow[:, 1]+beta*(z+p))*d+additive))
    work[:, 2] = up(((gamma[:, 1]+beta*p)*d+additive)*d)
    # Charge against the stored stage, not the ideal affine combination.
    e, a, b = up(r+np.array([SHIFT, SHIFT, 2*SHIFT])).T
    rate = up((math.sqrt(10)*MAX[0]+2*lap[:, 1]+visc*(e+a))*b+2*lap[:, 2]*e+matrix_error)
    diff = delta_f = None
    if previous is not None:
        old_x, old_q, old_r, old_f, old_ext, old_gap = previous
        change = up(2*beta*(magnitude(x-old_x)+4*SHIFT))
        change_q = up(quad(q-old_q)+gap+old_gap)
        diff = up((visc+flow+beta*(r+old_r))*dx+change*old_r+change_q)
        z0, _, d0 = old_r.T
        diff[:, 2] = up((visc+flow[:, 1]+beta*(p+z0))*dx[:, 2]
                        +(flow[:, 2]+beta*d)*dx[:, 0]+beta*d0*dx[:, 1]
                        +change[:, 1]*d0+change[:, 2]*z0+change_q[:, 2])
        diff = np.minimum(diff, up(ext+old_ext))
        diff[:, 2] = np.minimum(diff[:, 2], up(diff[:, 0]+diff[:, 1]))
        delta_f = f-old_f
    return (x, q, r, f, ext, gap), work, rate, polynomial, diff, delta_f


def rk4(params, h, base, r0):
    approx, combined = base.copy(), np.zeros((2, 5, 5))
    r, en, work = r0.copy(), r0**2, np.zeros(2)
    df, dH, dk = [], np.zeros_like(r), np.zeros_like(r)
    prev = diff = None
    for i, w in enumerate(WEIGHTS):
        if not i:
            x, R, dx = base, r0, None
        else:
            s = h if i == 3 else .5*h
            x = base+s*prev[3]
            R = up(r0+s*prev[4])
            if i == 1:
                dx = up(.5*h*prev[4])
            elif i == 2:
                dx = up(.5*h*diff)
            else:
                dx = up(.5*h*(diff+prev[4]))
        prev, inner, rate, mat, diff, delta_f = bound_stage(x, R, dx, prev, params)
        approx += h*w*prev[3]
        r += h*w*prev[4]
        en += 2*h*w*inner
        work += h*w*rate
        combined += h*w*mat
        if i:
            dH += diff**2
            dk += magnitude(delta_f)**2
            df.append(delta_f)
    need(np.all(audit.major(audit.norm(approx)) < 128.), "Outside checked update range")
    first, mid, last = df
    # 36 times the RK defect matrix on consecutive differences.
    rows = (first-3*mid-last, -3*(first+mid+last), last-3*mid-first)
    for row, weighted in zip(df, rows, strict=True):
        combined += (h*h/72)*product(row, weighted)
    z, p, d = np.sqrt(dH).T
    _, lp, ld = np.sqrt(dk).T
    work = up(work+(h*h/6)*(lp*d+ld*z+.5*(p+z)*d)+ACC*(h*h)*dk[:, :2].sum(1))
    r = up(np.minimum(r, np.sqrt(en+(h*h/12)*dH))+np.array([SHIFT, SHIFT, 2*SHIFT]))
    r[:, 2] = np.minimum(r[:, 2], up(r[:, 0]+r[:, 1]))
    return approx, r, combined[1]-combined[0], work


def model(pair,initial,spec,index):
    n=spec["grid"]
    h=spec["dt"]
    count=spec["substeps"]
    _,center,scale=chart(initial,index)
    params=setup(spec,center,scale)
    y,change=audit.canonical(pair)
    need(y.shape[-1]==n and not y[:,~params[0]].any() and np.all(audit.norm(y)<64.) and 1<=count<=80,
         "scope")
    x=np.zeros((2,5,n,n),np.complex128)
    x[:,0]=y
    r=np.zeros((2,3))
    matrix=np.zeros((5,5))
    error=0.
    exhausted=0
    for j in range(count):
        if np.any(r>4096.):
            exhausted=j+1
            break
        x,r,inc,charge=rk4(params,h,x,r)
        matrix+=inc
        error=up(error+charge[0])
        need(np.isfinite(r).all() and np.isfinite(matrix).all() and np.isfinite(error),"nonfinite enclosure")
    need(exhausted or np.abs(matrix).sum()<32.,"coefficient sum")
    return dict(matrix=matrix,center=center,scale=scale,charge=error if not exhausted else np.inf,
                radius=r[0],exhausted=exhausted,change=change)


def source(folder,i,lo,hi,index):
    job=rr.ledger(folder)["jobs"][i]
    need(job["config"]["env"]=="turb" and index in range(10) and
         0<=lo<hi<=job["config"]["n"],"unexpected assignment")
    label=rr.part(job["name"],lo,hi)
    fields,meta=rr.load(folder,label)
    need(meta["index"]==i and meta["lo"]==lo and meta["hi"]==hi and meta["spec"]==job["spec"]
         and meta["input_sha256"]==rr.sha(folder/(job["name"]+"_source.npz")),"input receipt")
    notice=dict(job=job,i=i,lo=lo,hi=hi,index=index,source=meta["sha256"],guard=rr.sha(audit.__file__),
                work=rr.sha(base_work.__file__),code=rr.sha(__file__))
    return label+f"_c{index}",fields,notice


def part(folder,out,i,lo,hi,index):
    tic=time.perf_counter()
    name,a,info=source(folder,i,lo,hi,index)
    if (out/(name+".json")).is_file():
        _,q=rr.load(out,name)
        need(all(q[k]==v for k,v in info.items()),"existing sector link")
        print(name,"already checked",flush=True)
        return
    print("started",name,os.getpid(),flush=True)
    spec=info["job"]["spec"]
    with np.errstate(over="raise",invalid="raise",divide="raise"):
        rows=[model(x,p,spec,index) for x,p in zip(a["pair"],a["initial"],strict=True)]
    need(len(rows)==hi-lo,"missing starts")
    payload={k:np.stack([z[k] for z in rows]) for k in rows[0]}
    seconds=time.perf_counter()-tic
    out.mkdir(parents=True,exist_ok=True)
    rr.save(out,name,payload,dict(info,pid=os.getpid(),seconds=seconds))
    print("complete",name,hi-lo,round(seconds,3),flush=True)


def roster(folder,size):
    log=rr.ledger(folder)
    for i,lo,hi in rr.chunks(folder,size):
        if log["jobs"][i]["config"]["env"]=="turb":
            for sector in range(len(SECTORS)):
                yield i,lo,hi,sector


def merge(folder,out,dest,size):
    log=rr.ledger(folder)
    jobs=[(i,j) for i,j in enumerate(log["jobs"]) if j["config"]["env"]=="turb"]
    links=[]
    names=set()
    series=[]
    for index,job in jobs:
        rows=[]
        for lo in range(0,job["config"]["n"],size):
            hi=min(job["config"]["n"],lo+size)
            sectors=[]
            for k in range(10):
                label,fields,info=source(folder,index,lo,hi,k)
                q,meta=rr.load(out,label)
                need(all(meta[t]==v for t,v in info.items()) and label not in names and
                     q["matrix"].shape==(hi-lo,5,5) and q["charge"].shape==(hi-lo,),"sector provenance")
                names.add(label)
                links.append([label,meta["sha256"],meta["source"],meta["pid"],meta["seconds"]])
                sectors.append(q)
            rows.append({key:np.stack([a[key] for a in sectors],axis=1) for key in sectors[0]}
                        |dict(initial=fields["initial"]))
        series.append({k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    for ext in ("npz","json"):
        need(names=={p.stem for p in out.glob("*."+ext)},"sector roster")
    arrays={k:np.stack([v[k] for v in series]) for k in series[0]}
    dest.mkdir(exist_ok=False,parents=True)
    rr.save(dest,"sectors",arrays,dict(jobs=[j for _,j in jobs],links=links,lap=size,revision=log["revision"],
            guard=rr.sha(audit.__file__),work=rr.sha(base_work.__file__),code=rr.sha(__file__),
            ledger=rr.sha(folder/"ledger.json")))
    print(len(names),"verified chunks",arrays["matrix"].shape,round(sum(z[-1] for z in links),2),"process seconds")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--size",type=int,default=4)
    p=cli.add_mutually_exclusive_group(required=True)
    p.add_argument("--part",nargs=4,type=int)
    p.add_argument("--merge",type=Path)
    p.add_argument("--list",action="store_true")
    opt=cli.parse_args()
    if opt.part:
        part(opt.folder,opt.out,*opt.part)
    elif opt.list:
        for row in roster(opt.folder,opt.size):
            print(*row)
    else:
        merge(opt.folder,opt.out,opt.merge,opt.size)
