"""A linear state-space comparator with exactly the recurrent observer's data.

Fit x+ = A x + B a + b + e and y = C x + d + v in standardized coordinates.
The two registered states contain POD coordinates or POD plus the eight
instantaneous actuator coordinates. All fitting uses train-only teacher
streams. The inference module accepts full sensor frames, never true fields.
"""
from __future__ import annotations

import torch
from torch import nn

from .common import atomic, hashes, ident, load
from .observer import labels, observer_path

FIXED = 42
OBJECTIVES = ("kf_state","kf_joint")
RIDGE = 1.e-5
FLOOR = 1.e-6
LIMIT = 500


def affine(x,y):
    """Center before ridge so the intercept is not penalized."""
    u,v = x.mean(0),y.mean(0)
    dx,dy = x-u,y-v
    xx = dx.T @ dx / len(dx)
    xy = dx.T @ dy / len(dx)
    xx.diagonal().add_(RIDGE)
    w = torch.linalg.solve(xx,xy)
    eps = dy-dx@w
    cov = eps.T @ eps / (len(eps)-1.)
    cov.diagonal().add_(FLOOR)
    return w,v-u@w,cov


def gains(A,C,Q,R,P,steps):
    """Time-dependent precomputable Kalman gains with the Joseph covariance update."""
    # A and C are stored for row-vector multiplication.
    I=torch.eye(len(A),dtype=A.dtype)
    result=[]
    for _ in range(steps):
        v = P @ C
        K = torch.linalg.solve(C.T@v+R,v.T)
        M = I-C@K
        post = M.T@P@M+K.T@R@K
        P = A.T@post@A+Q
        P = .5*(P+P.T)
        result.append(K)
    return torch.stack(result)


class Continuation(nn.Module):
    def __init__(self,d,m,a):
        super().__init__()
        for label,value in dict(A=(d,d),B=(a,d),b=(d,),C=(d,m),intercept=(m,),initial=(d,),
                                 K=(LIMIT,m,d),center=(d,),spread=(d,),readout=(d,a)).items():
            self.register_buffer(label,torch.zeros(value))

    def forward(self,y,prev_y,mask,prev_mask,previous,memory=None):
        if y.ndim!=3 or y.shape[1]!=1 or previous.shape[:2]!=y.shape[:2]:
            raise ValueError("The linear observer expects a single current frame")
        if memory is None:
            prior=self.initial.expand(len(y),-1)
            k=0
        else:
            k=memory[1]
            prior=memory[0]@self.A+previous[:,0]@self.B+self.b
        # This gain sequence requires the same complete sensor frame at every time.
        # The panel gate rejects missing observations before entering the loop.
        innovation=y[:,0]-prior@self.C-self.intercept
        state=prior+innovation@self.K[k]
        output=(state*self.spread+self.center)@self.readout
        return state[:,None],output[:,None],(state,k+1)


@torch.no_grad()
def fit(data,w,noise,objective):
    if objective not in OBJECTIVES or noise<=0:
        raise ValueError("Unregistered continuation model")
    valid=data["valid"].bool()
    if not valid[:,0].all() or (valid[:,1:] & ~valid[:,:-1]).any():
        raise ValueError("Teacher validity must be prefix-closed")
    d,a=w.shape
    z=data["z"]
    if objective=="kf_joint":
        z=torch.cat((z,data["work"]),dim=-1)
    good=valid[:,:-1] & valid[:,1:]
    all_z=z[valid].double()
    center=all_z.mean(0)
    spread=all_z.std(0).clamp_min(1.e-4)
    current=(z[:,:-1][good].double()-center)/spread
    after=(z[:,1:][good].double()-center)/spread
    action=data["action"][good].double()
    dynamics,b,Q=affine(torch.cat((current,action),dim=1),after)
    A,B=dynamics.split((len(center),a))
    C,intercept,R=affine((all_z-center)/spread,data["clean"][valid].double())
    R.diagonal().add_(noise**2)
    start=(z[:,0].double()-center)/spread
    P=torch.cov(start.T)
    P.diagonal().add_(FLOOR)
    K=gains(A,C,Q,R,P,LIMIT)
    if objective=="kf_joint":
        readout=torch.cat((torch.zeros_like(w),torch.eye(a,dtype=w.dtype)))
    else:
        readout=w
    shapes=(len(center),C.shape[1],a)
    net=Continuation(*shapes)
    for name,v in dict(A=A,B=B,b=b,C=C,intercept=intercept,K=K,initial=start.mean(0),
                       center=center,spread=spread,readout=readout).items():
        getattr(net,name).copy_(v)
    if not all(torch.isfinite(p).all() for p in net.buffers()):
        raise FloatingPointError("Nonfinite fitted linear filter")
    info=dict(shapes=list(shapes),rows=int(valid.sum()),transitions=int(good.sum()),
              invalid=int((~valid).sum()),noise=float(noise),spectral_radius=float(torch.linalg.eigvals(A).abs().max()),
              covariance_ids=hashes(dict(P=P,Q=Q,R=R)),end_gain_change=float((K[-1]-K[-2]).norm()))
    return net,info


def spec(env,ds,objective,coverage,sensors):
    if objective not in OBJECTIVES or coverage not in ("offline","extended"):
        raise ValueError("Unregistered fit")
    return dict(env=env,ds=ds,objective=objective,coverage=coverage,sensors=sensors,device="cpu",
                seed=FIXED,protocol=1,ridge=RIDGE,floor=FLOOR,deterministic=True,limit=LIMIT)


def read(dest,key):
    pack=load(dest)
    r=pack["summary"]
    if any(r.get(k)!=v for k,v in key.items()) or ident(hashes(pack["model"]))!=r["state_id"]:
        raise ValueError("Continuation checkpoint mismatch")
    net=Continuation(*r["shapes"])
    net.load_state_dict(pack["model"],strict=True)
    return net.eval().requires_grad_(False),r


def train(out,*,env,ds,seed,objective,coverage,sensors="default",device="cpu",protocol=1):
    if device!="cpu" or seed!=FIXED or protocol!=1:
        raise ValueError("Fit the deterministic continuation baseline exactly once")
    key=spec(env,ds,objective,coverage,sensors)
    data,w,_,gid,aid,noise=labels(env,ds,coverage,sensors)
    key.update(stream_id=gid,anchor_id=aid)
    dest=observer_path(env,ds,seed,objective,coverage,sensors)
    if dest.exists():
        return read(dest,key)[1]
    model,stats=fit(data,w,noise,objective)
    state=model.state_dict()
    info=dict(**key,**stats,path=str(dest),state_id=ident(hashes(state)))
    atomic(dest,dict(summary=info,model=state))
    return info


def restore_observer(env,ds,seed,objective,coverage,sensors="default",device="cpu"):
    key=spec(env,ds,objective,coverage,sensors)
    net,r=read(observer_path(env,ds,FIXED,objective,coverage,sensors),key)
    return net.to(device),r
