"""A paired rotation from exact controlled shear to interacting vorticity.

A single run carries all three forcing phases and all information sets.
The untreated field is used in the audit, never for selecting actions.
"""
from __future__ import annotations

from itertools import product
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from pde_wm.wave10.common import atomic, hashes, ident
from pde_wm.wave10.physical import _device
from pde_wm.wave10_galerkin import FourierFlow, require

STUDY=Path(os.getenv("WAVE10_SHEAR_OUTPUT","outputs/wave10_shear"))
N,H,SEED=32,500,181083031
Q,R,B=.9,.01,.1
ETA=.056
NU=-math.log(Q)/16
F=(1.028,.101,-1.129)
ENDS=(20,50,100,200,500)
SCHEMES={"low":(64,21,40),"wide":(128,42,40),"fine":(128,42,80),"stokes":(64,21,40)}
AMPLITUDES=(.0625,.25,1.)
INFO=("modal_drive","modal_lag","point","noisy")
RULES=("clip","half","quarter","linear","reset","robust","plan")
RAW=("mode","point","energy","high","observed","yhat","action","gap_error","mpc2","mpc3")
TERMS=("quadratic","gradient","estimation","local","transport")


def contexts(scheme):
    if scheme!="stokes":
        yield "none",0.
        for a in AMPLITUDES:
            yield "parallel",a
    for a in AMPLITUDES:
        yield "transverse",a


def labels(n=N):
    return [("zero","zero",-1)]+[(info,p,i) for info in INFO for i in
           (range(n) if info=="noisy" else [-1]) for p in RULES]


def noise(n=N,h=H,seed=SEED):
    rng=np.random.Generator(np.random.PCG64(seed))
    return (.02*(2.*rng.integers(0,2,(n,h),dtype=np.int64)-1.)).astype("<f8")


def load_table(h):
    return np.array([[F[(t+i)%3] for i in range(3)] for t in range(h+2)],np.float64)


def scheme_info(scheme):
    n,k,s=SCHEMES[scheme]
    return dict(side=n,cutoff=k,substeps=s,period=1.,reynolds=1./NU,viscosity=NU,
                dtype="complex128",advection=scheme!="stokes")


def geometry(side,axis,amplitude):
    """Prescribed Fourier series, DC and Nyquist identically zero."""
    require(axis in ("none","parallel","transverse") and (axis=="none")== (amplitude==0)
            and amplitude>=0 and side>=14 and side%2==0,"Invalid input")
    mode=torch.zeros((side,side//2+1),dtype=torch.complex128)
    background=torch.zeros_like(mode)
    mode[4,0]=mode[-4,0]=1./math.sqrt(2.)
    c=amplitude/math.sqrt(2.)
    if axis=="parallel":
        background[1,0],background[-1,0]=-1j*c,1j*c
    if axis=="transverse":
        background[0,1]=-1j*c
    return mode,background


def inputs(axis,amplitude,side,n=N,h=H):
    mode,background=geometry(side,axis,amplitude)
    return dict(mode=mode,background=background,noise=torch.from_numpy(noise(n,h)),
                forcing=torch.from_numpy(load_table(h)))


def mpc_parameters():
    """Affine optimum on every face of the three-dimensional box."""
    M=np.array([[1.,0.,0.],[Q,1.,0.],[Q*Q,Q,1.]])
    A=M.T@M+2*R*np.eye(3)
    faces=[]
    for signs in product((-1,0,1),repeat=3):
        s=np.asarray(signs)
        u=B*s
        free=s==0
        P=np.zeros((3,3))
        if np.any(free):
            P[np.ix_(free,free)]=-np.linalg.inv(A[np.ix_(free,free)])
        faces.append(np.column_stack((P,u+P@A@u)))
    return M,A,np.stack(faces)


def mpc(m,f,pars):
    """Optimize estimated quadratic cost over the full box, no terminal term."""
    M,A,faces=pars
    start=f.clone()
    start[...,0]+=Q*m
    h=(start@M.T)@M
    features=torch.cat([h,torch.ones_like(m).unsqueeze(-1)],-1)
    cand=(features@faces.reshape(-1,4).T).reshape(*m.shape,27,3)
    allowed=(cand.abs()<=B+1.e-11).all(-1)
    cand=cand.clamp(-B,B)
    vals=((.5*(cand@A)+h.unsqueeze(-2))*cand).sum(-1)
    pos=vals.masked_fill(~allowed,float("inf")).argmin(-1)
    return cand.gather(-2,pos[...,None,None].expand(*pos.shape,1,3)).squeeze(-2)


class Control:
    """For a lagged policy, inputs end at the state immediately before the command."""
    def __init__(self,n,device):
        self.cols=labels(n)
        self.masks={name:torch.tensor([p==name for _,p,_ in self.cols],device=device)
                    for name in RULES}
        self.modal=torch.tensor([s.startswith("modal") for s,_,_ in self.cols],device=device)
        self.priv=torch.tensor([s=="modal_drive" for s,_,_ in self.cols],device=device)
        self.noisy=torch.tensor([i+1 for _,_,i in self.cols],dtype=torch.long,device=device)
        self.pars=tuple(torch.from_numpy(v).to(device) for v in mpc_parameters())
        self.memory=[]

    def observe(self,x,point,eps):
        perturb=torch.cat((eps.new_zeros(1),eps)).index_select(0,self.noisy)
        return torch.where(self.modal,x,point)+perturb

    def command(self,t,obs,current_load,v):
        if t<3:
            return torch.zeros_like(obs),torch.zeros_like(obs),obs.new_zeros((*obs.shape,2))
        estimates=torch.stack(self.memory,dim=-1)
        pred=torch.where(self.priv[:,None],current_load[:,None,:],estimates)
        yhat=Q*obs+pred[...,0]
        clip=(-yhat/(1+2*R)).clamp(-B,B)
        act=torch.zeros_like(yhat)
        for tag,x in (("clip",clip),("half",.5*clip),("quarter",.25*clip),
                      ("linear",(-.14*yhat).clamp(-B,B))):
            act=torch.where(self.masks[tag],x,act)
        for tag,radius in (("reset",0.),("robust",ETA)):
            a=yhat+(1+2*R)*v
            d=a.sign()*(a.abs()-radius).clamp_min(0.)/(1+2*R)
            x=(v-d.clamp(-B/Q,B/Q)).clamp(-B,B)
            act=torch.where(self.masks[tag],x,act)
        # The 7th column of each group is a planner. Column zero is untreated.
        use=slice(len(RULES),None,len(RULES))
        plan=mpc(obs[:,use],pred[:,use],self.pars)
        act[:,use]=plan[...,0]
        later=yhat.new_zeros((*yhat.shape,2))
        later[:,use]=plan[...,1:]
        return act,yhat,later

    def record(self,before,after,action):
        self.memory=(self.memory+[after-Q*before-action])[-3:]


def project_mode(w):
    return (w[...,4,0].real+w[...,-4,0].real)/math.sqrt(2.)


def simulate(bank,physics,device="cuda",heartbeat=True):
    n,h=bank["noise"].shape
    side,k,s=(physics[x] for x in ("side","cutoff","substeps"))
    flow=FourierFlow(side,k,1./NU,1./s,device)
    ctrl=Control(n,device)
    width=len(ctrl.cols)
    mode,background,load,eps=(bank[x].to(device) for x in ("mode","background","forcing","noise"))
    require(load.shape==(h+2,3) and mode.shape==background.shape==(side,side//2+1),
            "Physical sources or schedules changed")
    drive_mode=(16*NU/(1-Q))*mode
    w=background[None].repeat(3*width,1,1)
    advance=flow.step
    if not physics["advection"]:
        # RK4 on a fixed linear diagonal operator with constant drive.
        p=flow.visc/s
        weight=(1.+p/2+p.square()/6+p**3/24)/s
        advance=lambda x,r:x+(x*flow.visc+r)*weight
    v=eps.new_zeros((3,width))
    records=[]
    start=time.monotonic()
    for t in range(h):
        x=project_mode(w).reshape(3,width)
        point=(flow.physical(w)[:,0,0]/math.sqrt(2.)).reshape(3,width)
        observed=ctrl.observe(x,point,eps[:,t])
        if t:
            ctrl.record(last,observed,u)
        u,model,later=ctrl.command(t,observed,load[t:t+3].T,v)
        last=observed
        d=v-u
        v=Q*d
        source=(u+load[t,:,None]).reshape(-1,1,1)*drive_mode+NU*background
        for _ in range(s):
            w=advance(w,source)
        actual=project_mode(w).reshape(3,width)
        point_out=(flow.physical(w)[:,0,0]/math.sqrt(2.)).reshape(3,width)
        norm,high=flow.energy(w)
        ref=w.view(3,width,*mode.shape)[:,:1]
        gap=(ref-w.view(3,width,*mode.shape)-d[...,None,None]*mode).flatten(0,1)
        gap_error=(2*flow.energy(gap)[0]).sqrt().reshape(3,width)
        records.append(torch.stack((actual,point_out,norm.reshape(3,width),high.reshape(3,width),
                                    observed,model,u,gap_error,later[...,0],later[...,1]),-1))
        if heartbeat and (t in (0,9) or (t+1)%25==0):
            if device=="cuda":
                torch.cuda.synchronize()
            print("Period",t+1,"of",h,"elapsed",round(time.monotonic()-start,1),flush=True)
    return torch.stack(records).cpu().contiguous()


def compare(x,y,message,tol=5.e-10):
    require(np.allclose(x,y,rtol=tol,atol=tol,equal_nan=True),message)


def first(mask):
    require(mask.dtype==bool and mask.ndim==3,"Bad alarm shape")
    return np.where(mask.any(0),1+mask.argmax(0),-1).tolist()


def store_values(a):
    a=np.asarray(a,dtype=np.float64)
    return np.where(np.isfinite(a),a,None).tolist()


def audit(trace,amplitude,eps,ends=ENDS):
    """Reconstruct the protocol using NumPy. Plan KKT uses a backward sweep."""
    n,h=eps.shape
    tags=labels(n)
    require(trace.shape==(h,3,len(tags),len(RAW)) and trace.dtype==torch.float64 and
            min(ends)>3 and max(ends)==h and tuple(sorted(set(ends)))==tuple(ends),
            "Incomplete raw ledger")
    z=trace.numpy()
    x,point,E,high,m,y,u,gap,next2,next3=z.transpose(3,0,1,2)
    f=load_table(h)
    mode=np.array([s.startswith("modal") for s,_,_ in tags])
    priv=np.array([s=="modal_drive" for s,_,_ in tags])
    def group(p):
        return np.array([r==p for _,r,_ in tags])
    sensor_id=np.array([i+1 for _,_,i in tags])
    delayed=lambda a: np.concatenate((np.zeros_like(a[:1]),a[:-1]))
    lag=lambda a,i: np.concatenate((np.zeros_like(a[:i]),a[:-i]))
    noise_bank=np.vstack((np.zeros(h),eps))[sensor_id].T[:,None,:]
    last=delayed(x)
    obs=np.where(mode,last,delayed(point))+noise_bank
    compare(m,obs,"Wrong probe, noise or observation timestamp")
    require(np.all(u[:3]==0.) and np.all(u[:,:,0]==0.) and np.all(y[:3]==0.),
            "Nonzero warmup, untreated command or early forecast")
    compare(E[:3],E[:3,:,:1],"Prefix does not share the same physical state")
    compare(x[:3],x[:3,:,:1],"Prefix modal mismatch")
    compare(point[:3],point[:3,:,:1],"Prefix sensor mismatch")
    require(((E>=0)|~np.isfinite(E)).all() and ((high<=E*(1+1.e-11))|~np.isfinite(E)).all() and
            ((x*x<=2*E+1.e-9*(1.+E))|~np.isfinite(E)).all(),"Field energy mismatch")
    require(((np.abs(u)<=B+1.e-11)|~np.isfinite(u)).all() and
            ((gap>=0)|~np.isfinite(gap)).all(),"Box or predicted gap violation")
    delta=m-Q*delayed(m)-delayed(u) # entry t is transition from t-1 to t
    forecasts=[]
    for j in range(3):
        recorded=delta if j==2 else lag(delta,2-j)
        forecasts.append(np.where(priv,f[j:h+j,:,None],recorded))
    pred=Q*m+forecasts[0]
    compare(y[3:],pred[3:],"Wrong estimated drive")
    v=np.zeros_like(u)
    for i in range(1,h):
        v[i]=Q*(v[i-1]-u[i-1])
    d=v-u
    c=np.clip(-pred/(1+2*R),-B,B)
    for name,cmd in (("clip",c),("half",.5*c),("quarter",.25*c),
                     ("linear",np.clip(-.14*pred,-B,B))):
        ix=group(name)
        compare(u[3:,:,ix],cmd[3:,:,ix],"Ordinary command mismatch")
    for name,rad in (("reset",0.),("robust",ETA)):
        ix=group(name)
        center=pred+(1+2*R)*v
        best=(center-np.clip(center,-rad,rad))/(1+2*R)
        expect=np.clip(best,np.maximum(v-B,-B/Q),np.minimum(v+B,B/Q))
        compare(d[3:,:,ix],expect[3:,:,ix],"Invalid reset policy")
        cap=Q*np.abs(d[:,:,ix])
        require(((cap<=B+1.e-10)|~np.isfinite(cap)).all(),"Reset command not feasible")
    j=group("plan")
    require(np.all((next2[:,:,~j]==0.) & (next3[:,:,~j]==0.)),"Nonplanner got extra commands")
    states=[]
    path=m[3:,:,j]
    commands=[z[3:,:,j] for z in (u,next2,next3)]
    for future,cmd in zip(forecasts,commands):
        path=Q*path+future[3:,:,j]+cmd
        states.append(path)
    gradient=0.
    kkt=0.
    for state,cmd in zip(reversed(states),reversed(commands)):
        gradient=state+Q*gradient
        residual=cmd-np.clip(cmd-(gradient+2*R*cmd),-B,B)
        valid=np.isfinite(residual)
        kkt=max(kkt,float(np.max(np.abs(residual[valid]),initial=0.)))
    require(kkt<1.e-9,"MPC first-order test failed")
    # z_t is the concurrently integrated untreated field. The final term
    # uses its energy and the exact expansion of the predicted field shift.
    fq=Q*last+f[:h,:,None]
    terms=dict(quadratic=(.5+R)*d*d-R*v*v,gradient=(y+(1+2*R)*u)*d,
               estimation=(fq-y)*d,local=(x-fq-u)*d,
               transport=E[:,:,:1]-E-x*d-.5*d*d)
    fee=R*u*u
    charge=E+fee
    target=E[:,:,:1]-charge
    fin=np.isfinite(target)&np.isfinite(z).all(-1)
    closure=np.abs(sum(terms.values())-target)/(1.+np.abs(E[:,:,:1])+np.abs(charge))
    bounded=fin&np.isfinite(closure)
    err=float(np.max(closure[bounded],initial=0.))
    require(err<=1.e-9,"Stage saving identity failed")
    diff=2*(E[:,:,:1]+E-2*np.sqrt(E[:,:,:1]*E))
    # Reverse triangle inequality for the norm of the full displacement.
    lower=np.sqrt(np.maximum(0.,diff))-np.abs(d)
    require(np.all((lower<=gap+5.e-7*(1.+np.sqrt(E)))|~fin),"Invalid displacement norm")
    physical=~np.isfinite(E)|(E>100*max(1.,.5*amplitude**2))
    predicted=np.maximum.reduce([np.abs(m),np.abs(y),np.abs(d),gap,
                                   *(np.where(np.arange(h)[:,None,None]>=3,np.abs(a),0.) for a in forecasts)])
    monitor=(predicted>100)|~np.isfinite(predicted)
    bad=~np.isfinite(z).all(-1)|~np.isfinite(predicted)|~np.isfinite(charge)
    out={}
    for stop in ends:
        take=slice(0,stop)
        values={k:w[take].sum(0) for k,w in dict(cost=charge,state=E,effort=fee,high=high,**terms).items()}
        values.update(peak_gap=np.max(gap[take],0),final_gap=gap[stop-1],
                      rms_gap=np.sqrt(np.mean(gap[take]**2,0)),
                      rms_local=np.sqrt(np.mean((x[take]-fq[take]-u[take])**2,0)),
                      rms_estimation=np.sqrt(np.mean((fq[3:stop]-y[3:stop])**2,0)),
                      saturated=(np.abs(u[take])>=B-1.e-12).mean(0),
                      rms_action=np.sqrt(np.mean(u[take]**2,0)),
                      peak_mode=np.max(np.abs(x[take]),0))
        chk=values["cost"][:,:1]-values["cost"]
        use=~bad[take].any(0)&~bad[take,:,:1].any(0)&np.isfinite(chk)
        compare(sum(values[k] for k in TERMS)[use],chk[use],"Prefix closure",2.e-8)
        out[str(stop)]={k:store_values(t) for k,t in values.items()}
    from pde_wm.wave10.common import tensor_id
    return dict(by_horizon=out,first_physical=first(physical),first_monitor=first(monitor),
                first_nonfinite=first(bad),trace=tensor_id(trace),kkt=kkt,closure=err,
                labels=ident(tags),branches=3*len(tags),periods=3*len(tags)*h)


def run(out,c):
    device=_device("cuda")
    bank=inputs(c["axis"],c["amplitude"],c["physics"]["side"])
    require(c["inputs"]==hashes(bank),"Unexpected solver inputs")
    trace=simulate(bank,c["physics"])
    with np.errstate(invalid="ignore",over="ignore"):
        data=audit(trace,c["amplitude"],bank["noise"].numpy())
    atomic(out/"trace.pt",trace)
    return dict(**data,device_name=device)
