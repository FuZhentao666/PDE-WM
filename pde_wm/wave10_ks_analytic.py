"""Frozen, training-free checks on stationary KS. No trajectory or label enters the designs."""
from __future__ import annotations

import math

import numpy as np
import torch

from .wave10 import bank, common as cm, telemetry
from .wave10.physical import maps

ARMS = ("zero","static","interpolate","fourier","lqr","tracking","shuffled")
OBJECTIVES = ("interpolate","fourier","lqr","tracking")
LIMIT = .6
STUDY = cm.ROOT.parent/"wave10_ks_analytic"


def operators(env,sensors):
    """Seven real nondecaying Fourier modes and the sampled linearized dynamics."""
    from scipy.linalg import solve_discrete_are
    n = env.n_grid
    idx = np.asarray(sensors,dtype=int)
    if n!=128 or len(idx)!=8 or not np.all(np.diff(idx)>0) or idx[0]!=0 or idx[-1]!=n-1:
        raise ValueError("Unexpected sensor design")
    # Piecewise linear interpolant, including the one-cell interval around the periodic boundary.
    interp = np.stack([np.interp(np.arange(n),idx,row,period=n) for row in np.eye(len(idx))])
    theta = 2*np.pi*np.arange(n)/n
    phi = np.stack([np.ones(n),*(np.sqrt(2)*f(m*theta) for m in (1,2,3) for f in (np.cos,np.sin))],axis=1)
    sampling = phi[idx]
    left = np.linalg.pinv(sampling)
    if not np.allclose(left@sampling,np.eye(7),atol=1.e-11) or not np.allclose(phi.T@phi/n,np.eye(7),atol=1.e-11):
        raise ValueError("Invalid modal basis")
    freq = np.array([0,1,1,2,2,3,3])
    k = env.k_rfft.double().numpy()[freq]
    lam = k**2-k**4
    if np.any(lam<0) or env.k_rfft[4]<=1.:
        raise ValueError("Different linear spectrum")
    # Hold the action through every physical substep and include the neutral mode.
    factor = (1+.5*env.dt*lam)/(1-.5*env.dt*lam)
    amp = env.dt/(1-.5*env.dt*lam)*sum(factor**j for j in range(env.substeps))
    a = np.diag(factor**env.substeps)
    injection = env.actuator_basis.double().numpy().T
    force = env.mu*env.static_forcing_cos.double().numpy().reshape(n)
    b = amp[:,None]*(phi.T@injection/n)
    affine = amp*(phi.T@force/n)
    cancel = -np.linalg.lstsq(injection,force,rcond=None)[0]
    q = np.eye(len(k))
    r = np.eye(b.shape[1])*(.01/b.shape[1])
    p = solve_discrete_are(a,b,q,r)
    gain = np.linalg.solve(r+b.T@p@b,b.T@p@a)
    radius = float(abs(np.linalg.eigvals(a-b@gain)).max())
    # Least-cost constant equilibrium of the projected affine model.
    matrix = np.concatenate((q-a,-b),axis=1)
    inv = np.diag(1/np.r_[np.diag(q),np.diag(r)])
    design = inv @ matrix.T
    optimum = design @ np.linalg.solve(matrix @ design,affine)
    feed = optimum[7:]+gain@optimum[:7]
    if radius>=1. or not np.allclose(matrix @ optimum,affine,atol=1.e-11):
        raise ValueError("Linear design check failed")
    project = maps(env)[0].double().numpy()
    weights = {"interpolate":-.5*interp@project,"fourier":-.5*left.T@phi.T@project,
               "lqr":-left.T@gain.T,"tracking":-left.T@gain.T}
    summary = dict(sensors=idx.tolist(),mode_rank=int(np.linalg.matrix_rank(sampling)),
                   condition=float(np.linalg.cond(sampling)),radius=radius,
                   linear_rate=lam.tolist(),constant=cancel.tolist(),centering=feed.tolist(),
                   residual=float(np.linalg.norm(injection@cancel+force)/np.linalg.norm(force)),
                   sample_map=left.tolist(),actuation=b.tolist(),growth=np.diag(a).tolist(),
                   lqr_gain=gain.tolist(),equilibrium=optimum.tolist(),affine=affine.tolist())
    return {k:torch.tensor(v,dtype=torch.float32) for k,v in weights.items()},torch.tensor(
        cancel,dtype=torch.float32),torch.tensor(feed,dtype=torch.float32),summary


def simple(y,weights,cancel,feed):
    """y has four independent batches of eight readings. No cross-arm feedback."""
    values = [v@weights[k] for k,v in zip(OBJECTIVES,y,strict=True)]
    values[-1] = values[-1]+feed
    zero = torch.zeros_like(values[0])
    requested = torch.stack([zero,cancel.expand_as(zero),*values,values[1].roll(1,0)])
    return requested.clamp(-LIMIT,LIMIT),requested


@torch.no_grad()
def diversity(x):
    """Audit field diversity after policy design. No controller consumes these data."""
    data = cm.load(cm.dataset("ks",x["ds"]))
    init = x["initial"].double().flatten(1)
    if not torch.equal(init,data["test_id"]["u"][:len(init),0].double().flatten(1)):
        raise ValueError("Not a test prefix")
    train = data["train_100"]["u"].double().flatten(2)
    val = data["val_id"]["u"][:,0].double().flatten(1)
    def nearest(other,self_match=False):
        dist = torch.cdist(init,other)
        if self_match:
            dist.fill_diagonal_(float("inf"))
        return (dist.min(1).values/init.norm(dim=1).clamp_min(1.e-6)).tolist()
    spectrum = torch.fft.rfft(init,norm="forward").abs().square()
    spectrum[:,1:-1] *= 2
    ratio = spectrum[:,:4].sum(1)/spectrum.sum(1)
    sx = torch.linalg.svdvals(init-init.mean(0)).square()
    return dict(train=nearest(train[:,0]),validation=nearest(val),test=nearest(init,True),
                any_training_snapshot=nearest(train.flatten(0,1)),energy=init.square().mean(1).tolist(),
                low_frequency_fraction=ratio.tolist(),variance=sx.tolist(),
                effective_rank=float(sx.sum().square()/sx.square().sum()),
                sha256=cm.sha(cm.dataset("ks",x["ds"])),initial=cm.tensor_id(x["initial"]),
                train_hash=cm.ident(cm.hashes(data["train_100"])))


@torch.no_grad()
def simulate(x):
    n,h = x["n"],x["horizon"]
    if (x["env"],x["schedule"],x["param"],x["forcing"],x["meta"]["num_sensors"])!=(
            "ks","stationary",None,None,8) or not (x["mask"]==1).all():
        raise ValueError("Stationary ID with complete observations required")
    env = cm.environment(x["meta"])
    idx = env.sensor_indices(x["initial"],8)
    weights,cancel,feed,design = operators(env,idx.numpy())
    narm = len(ARMS)
    state = x["initial"].repeat(narm,1,1)
    threshold = 100.*bank.energy(state).clamp_min(1.)
    previous = state.new_zeros(narm*n,8)
    total = state.new_zeros(narm*n)
    record = {}
    for k in range(h):
        # Policy reads only its own sensors, after the exogenous noise has been added.
        y = state[2*n:6*n,0].index_select(1,idx).view(len(OBJECTIVES),n,8) + x["noise"][:,k][None]
        action,requested = simple(y,weights,cancel,feed)
        action = action.view(-1,8)
        requested = requested.view(-1,8)
        new = torch.cat([bank.step(env,v,u,None,None) for v,u in zip(state.split(n),action.split(n),strict=True)])
        field,effort = bank.energy(new),bank.effort(action)
        cost = field+effort
        total = total+cost
        code = telemetry.event_codes(None,None,None,action,new,total)
        code[~bank.finite(requested)] = telemetry.MODULES.index("action")
        code[2*n:6*n][~bank.finite(y.flatten(0,1))] = telemetry.MODULES.index("observation")
        row = dict(action=action,field=field,effort=effort,cost=cost,cumulative=total,module=code,
                   saturation=(requested.abs()>=LIMIT).float().mean(1),action_norm=action.norm(dim=1),
                   action_change=(action-previous).norm(dim=1),
                   physical_flag=~bank.finite(new)|~torch.isfinite(total)|(field>threshold))
        for key,val in row.items():
            record.setdefault(key,[]).append(val)
        previous,state = action,new
    rows = {}
    tracks = {k:torch.stack(v,1) for k,v in record.items()}
    torch.testing.assert_close(tracks["field"][:n],x["zero"],rtol=0,atol=0,equal_nan=True)
    for j,label in enumerate(ARMS):
        tr = {k:v[j*n:(j+1)*n] for k,v in tracks.items()}
        rows[label] = telemetry.summarize(tr,x)
        rows[label]["action_sha256"] = cm.tensor_id(tr["action"])
    return dict(rows=rows,design=design,pair_id=x["pair_id"],zero_id=x["zero_id"],input_id=x["input_id"],
                trace_id=cm.ident(cm.hashes(tracks))), tracks


def execute(out,c):
    x = bank.case("ks",c["ds"],"stationary",cohort=c["cohort"],n=c["n"],horizon=c["horizon"])
    stats,tr = simulate(x)
    stats["diversity"] = diversity(x)
    cm.atomic(out/"trace.pt",tr)
    return stats
