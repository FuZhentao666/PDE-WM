"""Separate sensor-by-actuator intervention on two periodically forced flows.

The frozen main confirmation never imports this module. Input coordinates
are (y,x) and indices wrap on the same 64 by 64 physical domain.
"""
from __future__ import annotations

from copy import deepcopy
import math
import time

import torch

from .wave10.bank import case,energy,effort,finite,step
from .wave10.common import ENVS,SPECS,environment,hashes,ident,tensor_id,atomic
from .wave10.forcing import coefficients,feedback,geometry,load_map
from .wave10.harmonics import coordinates
from .wave10.observer import Causal
from .wave10.physical import _device,actuator
from .wave10.telemetry import event_codes,list_finite,summarize
from scripts.run_wave9_long_closed_loop import _sample_forcing_and_noise

TASKS=("turb","jets")
GRIDS=(0,4)
ACTUATORS=(0,4)
H=500
AMP_SECOND=(.8**2+.8*1.3+1.3**2)/3.
VAR=AMP_SECOND/2.
BLOCKS=tuple(7_100_399+971*i for i in range(32))
EVALUATION={d:77_000_001+971*i for i,d in enumerate(BLOCKS)}
TRAIN_DS=42
# Hashes of the fixed cosine-grid, dataset-42 training products on the study host.
FROZEN_IDS=dict(turb="905c5df82898d2fd6e6b6081ba2f53cbf87cc79045e471a94e243c553b8bf9ee",
                jets="bce636bcbc8f5591e8b00637f17ef3539700067f270ca6c4320d675728bba6f7")


def metadata(env):
    if env not in TASKS:
        raise ValueError("Expected one of the two planar flows")
    return dict(env=ENVS[env],num_sensors=SPECS[env][2],noise_std=SPECS[env][3],
                spatial_dim=2,spatial_shape=(64,64))


def points(meta,g):
    return (coordinates(meta,"cosine_grid")+g)%64


def translate(pde,offset):
    new=deepcopy(pde)
    new.ctrl_curls.copy_(pde.ctrl_curls.roll((offset,offset),dims=(-2,-1)))
    return new


def harmonic_decoder(pde,meta):
    """Static linear least-squares decoder for the nominal two observed quadratures.

    The observation difference has noise variance twice the frame variance.
    Account for each sensor's sign and preserve the off-diagonal design moment
    when 36 points do not produce equally frequent sign combinations.
    """
    order=points(meta,0)
    if not torch.all(order%8==0):
        raise ValueError("Expected exact opposite-phase sites")
    signs=1.-2.*((order//8)%2).double()
    z=-float(pde.kf)*pde.dt*pde.substeps*signs*torch.tensor([1.,.5],dtype=torch.double)
    ridge=2.*meta["noise_std"]**2/VAR
    decode=torch.linalg.solve(z.T@z+ridge*torch.eye(2,dtype=torch.double),z.T).T.contiguous()
    return z,decode


def measured_components(g,k=4):
    angle=2.*math.pi*k*g/64
    c,b=math.cos(angle),-math.sin(angle)
    return torch.tensor([[c,b,0.,0.],[0.,0.,c,b]],dtype=torch.double)


def operators(env,jet,refine=1,device="cpu"):
    """No field samples, training trajectories or test parameters are used here."""
    meta=metadata(env)
    nominal=environment(meta,refine)
    pde=translate(nominal,jet)
    z,q=harmonic_decoder(nominal,meta)
    origin,report=geometry(nominal,"cpu")
    if report["rank"]!=2:
        raise ValueError("Unexpected forcing span")
    native=origin["map"][[0,2]].clone()
    full=load_map(pde)
    projector=origin["forcing_span"]
    if not torch.allclose(full@projector,full,atol=3.e-6,rtol=1.e-5):
        raise ValueError("Translation changed the forcing subspace")
    ref=dict(env=env,jet=jet,precision="float32",nominal_design=tensor_id(z),
             inverse=tensor_id(q.float()),native=tensor_id(native),load=tensor_id(full),
             actuator=tensor_id(pde.ctrl_curls),projector=tensor_id(projector),arrays={})
    maps={}
    for g in GRIDS:
        coord=points(meta,g)
        ids=64*coord[:,0]+coord[:,1]
        response=actuator(pde)[:,ids].contiguous()
        # Given a measured pure phase c_g, this is the conditional mean of
        # its current load. The hidden quadrature has zero conditional mean.
        known=(measured_components(g)@full.double()).float()
        if g==jet:
            if not torch.allclose(known,native,rtol=3.e-5,atol=2.e-6):
                raise ValueError("Joint translation is inconsistent")
            known=native
        elif known.norm()>.03*native.norm():
            raise ValueError("The off-axis nominal response did not attenuate")
        ref["arrays"][str(g)]=dict(points=coord.tolist(),ids=tensor_id(coord),response=tensor_id(response),
                                  readout=tensor_id(known),ratio=float(known.norm()/native.norm()))
        maps[g]=dict(coords=coord.to(device),response=response.to(device),known=known.to(device))
    return pde.to(device),dict(arrays=maps,decode=q.float().to(device),native=native.to(device),
                                forcing_span=projector.to(device),full=full.to(device)),ref


class SparseRule:
    """All actions use only current and past sensor readings and executed controls."""
    def __init__(self,mode,g,ops,frozen=None):
        if mode not in ("inverse","shared","raw","frozen"):
            raise ValueError(mode)
        self.mode=mode
        self.old=None
        site=ops["arrays"][g]
        self.response=site["response"]
        self.decoder=ops["decode"]
        self.proj=ops
        self.matrix=site["known"] if mode in ("inverse","raw") else ops["native"]
        if mode=="frozen":
            model=deepcopy(frozen).eval().requires_grad_(False)
            model.response.copy_(self.response)
            self.frozen=Causal(model)

    @torch.no_grad()
    def act(self,k,y,previous):
        if self.mode=="frozen":
            _,q=self.frozen.update(k,y,torch.ones_like(y),previous)
        else:
            if self.old is None:
                if k:
                    raise ValueError("Missing history")
                q=torch.zeros_like(previous)
            else:
                difference=y-self.old
                if self.mode!="raw":
                    difference=difference-previous@self.response
                q=difference@self.decoder@self.matrix
            self.old=y
        return -feedback(q,"forcing_span",self.proj),q


def inputs(env,ds,n,horizon,split):
    if split in ("pilot","development"):
        if ds not in (42,202709) or n>64:
            raise ValueError("Development endpoints cannot access reserved data")
        v=case(env,ds,"multi_jump",n=n,horizon=horizon)
        return v["initial"],v["forcing"],v["noise"],v["eval_seed"]
    if split!="independent" or ds not in EVALUATION or (n,horizon)!=(256,H):
        raise ValueError("Unexpected independent sample")
    meta=metadata(env)
    model=environment(meta)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(ds)
        x=model.sample_initial_state(n,torch.device("cpu"))
    fp,noise=_sample_forcing_and_noise(model,meta["env"],n,horizon,meta["noise_std"],
                         meta["num_sensors"],"multi_jump",torch.device("cpu"),EVALUATION[ds])
    return x,fp,noise,EVALUATION[ds]


def policies(jet):
    if jet not in ACTUATORS:
        raise ValueError("Unregistered actuator shift")
    # When the arrays align, 'shared' and 'inverse' coincide exactly.
    arms=[("zero",None)]
    for g in GRIDS:
        arms.extend((mode,g) for mode in ("inverse","raw","frozen","lag"))
        if g!=jet:
            arms.append(("shared",g))
    arms.append(("oracle",None))
    return arms


def key(mode,g):
    return mode if g is None else mode+str(g)


@torch.no_grad()
def simulate(env,jet,refine,u0,fp,noise,frozen,device="cpu",horizon=H,heartbeat=False):
    """Same unshifted initial fields, load trajectories and sensor noise in every cell."""
    meta=metadata(env)
    pde,ops,info=operators(env,jet,refine,device)
    arms=policies(jet)
    n=len(u0)
    if (fp.shape[:2]!=(n,horizon) or noise.shape[:2]!=(n,horizon+1)
            or noise.shape[2]!=meta["num_sensors"] or len(arms)!=11):
        raise ValueError("Inconsistent experiment inputs")
    solvers={key(a,g):SparseRule(a,g,ops,frozen) for a,g in arms if a not in ("zero","lag","oracle")}
    noise,fp=noise.to(device),fp.to(device)
    state=u0.to(device).repeat((len(arms),1,1,1))
    prev=state.new_zeros((len(state),8))
    accumulated=state.new_zeros(len(state))
    cap=100*energy(state).clamp_min(1.)
    series={}
    start=time.monotonic()
    reads={g:measured_components(g).T.contiguous().float().to(device) for g in GRIDS}
    for t in range(horizon):
        actions,estimates={},{}
        for j,(mode,g) in enumerate(arms):
            name=key(mode,g)
            if name not in solvers:
                continue
            rows=slice(j*n,(j+1)*n)
            y,mask=pde.observe_sparse(state[rows],meta["num_sensors"],noise_std=0.,
                       sensor_coords=ops["arrays"][g]["coords"],noise_override=noise[:,t])
            actions[name],estimates[name]=solvers[name].act(t,y,prev[rows])
        # The three privileged references are outside the deployed-policy loop.
        z=torch.zeros_like(prev[:n])
        actions["zero"]=estimates["zero"]=z
        last=coefficients(fp[:,t-1]) if t else None
        true=coefficients(fp[:,t])@ops["full"]
        for g in GRIDS:
            q=last@reads[g]@ops["native"] if t else z
            name=key("lag",g)
            estimates[name]=q
            actions[name]=-feedback(q,"forcing_span",ops)
        estimates["oracle"]=true
        actions["oracle"]=-feedback(true,"forcing_span",ops)
        a=torch.cat([actions[key(mode,g)] for mode,g in arms])
        q=torch.cat([estimates[key(mode,g)] for mode,g in arms])
        u1=step(pde,state,a,fp[:,t].repeat(len(arms),1))
        e,fee=energy(u1),effort(a)
        cost=e+fee
        accumulated=accumulated+cost
        code=event_codes(None,None,None,a,u1,accumulated)
        code[~finite(q)]=3
        control_error=(q-true.repeat(len(arms),1)).norm(dim=1)
        step_info=dict(module=code,field=e,effort=fee,cost=cost,cumulative=accumulated,action=a,
                       physical_flag=~finite(u1)|~accumulated.isfinite()|(e>cap),
                       readout_flag=~finite(q)|(q.abs()>100).any(1),control_error=control_error,
                       saturation=(a.abs()>=1.2-1.e-5).float().mean(1),action_norm=a.norm(dim=1))
        for name,x in step_info.items():
            series.setdefault(name,[]).append(x)
        prev,state=a,u1
        if heartbeat and t%50==0:
            if device=="cuda":
                torch.cuda.synchronize()
            print("step",t,round(time.monotonic()-start,3),flush=True)
    return {k:torch.stack(v,1).cpu() for k,v in series.items()},info


def run(out,*,env,ds,jet,refine,n,horizon,split,device):
    from .wave10.load_filter import restore_observer
    from .wave10.telemetry import signed_first
    name=_device(device)
    frozen,source=restore_observer(env,TRAIN_DS,42,"load_filter","forcing","cosine_grid",device)
    if source["state_id"]!=FROZEN_IDS[env]:
        raise ValueError("Unexpected development checkpoint")
    x,fp,noise,seed=inputs(env,ds,n,horizon,split)
    paths=hashes(dict(initial=x,forcing=fp,noise=noise))
    signature=ident(paths)
    traces,report=simulate(env,jet,refine,x,fp,noise,frozen,device,horizon,True)
    zero=traces["field"][:n]
    pde=environment(metadata(env),refine)
    period=pde.dt*pde.substeps
    common=dict(input_id=signature,zero=tensor_id(zero),dt=pde.dt,substeps=pde.substeps,
                period=period,device=device,n=n,horizon=horizon,env=env,ds=ds)
    bank=dict(**{k:v for k,v in common.items() if k!="zero"},pair_id=ident(common),
              offset=0,eval_seed=seed,zero=zero)
    result={}
    for j,(mode,g) in enumerate(policies(jet)):
        seg={k:v[j*n:(j+1)*n] for k,v in traces.items()}
        m=summarize(seg,bank)
        m["first_readout"]=signed_first(seg["readout_flag"]).tolist()
        m["action_sha256"]=tensor_id(seg["action"])
        m["readout_l2"]=list_finite(seg["control_error"].mean(1))
        m["mean_norm"]=list_finite(seg["action_norm"].mean(1))
        m["privileged"]=mode in ("lag","oracle")
        result[key(mode,g)]=m
    atomic(out/"trace.pt",dict(paths=paths,trace=traces,labels=list(result)))
    return dict(common=common,rows=result,design=report,source=source,device_name=name,
                inputs=paths,starts=[tensor_id(v) for v in x],evaluation_seed=seed)
