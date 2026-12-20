"""Exploratory repeated continuations on fixed historical development histories."""
import math
import time
import torch
from pde_wm import wave10_risk_panels as panel
from pde_wm.wave10 import common

V,S=panel.v,panel.s
CUT=50
H=500
TRAJECTORIES=32


def roster(name,parent=None):
    assert name in ("probe","suffix") and parent is None
    pilot=name=="probe"
    base=[q for q in panel.config("factors") if q["variant"]=="base"]
    # Only the continuation RNG is new. Never observe a confirmation panel.
    return [dict(q,role="future_development",backend="cpu",origin=i,
                 periods=[CUT],stage="continuation",draws=4 if pilot else TRAJECTORIES,
                 future_seed=733459431+int(q["env"]=="jets")*100019+q["fit"]*503+i,
                 stop=100 if pilot else H,precision="complex128 solver, float32 observer")
            for env in ("turb","jets") for i in ([63] if pilot else range(32))
            for q in base if q["env"]==env and (not pilot or not q["fit"])]


def raw(c,proof):
    """Recover the exact original float32 parameters, including phase rounding."""
    _,_,_,sensors,sd=V.PHYSICS[c["env"]]
    env=f'ns2d_{c["env"]}_switch'
    pde=common.environment(dict(env=env,spatial_dim=2,spatial_shape=(64,64)))
    fp,noise=V._sample_forcing_and_noise(pde,env,c["n"],H,sd,sensors,"multi_jump",
                                         torch.device("cpu"),c["noise"])
    assert common.tensor_id(fp)==proof["inputs"]["forcing"]
    assert common.tensor_id(noise)==proof["inputs"]["noise"]
    assert common.tensor_id(S.selectors(fp))==proof["inputs"]["drive"]
    return fp[c["origin"]].clone()


def cuts(history):
    assert history.shape==(CUT,3) and history.dtype==torch.float32 and history.isfinite().all()
    change=history[1:,:2]!=history[:-1,:2]
    assert torch.equal(change[:,0],change[:,1])
    same=~change[:,0]
    assert (history[1:,2][same]==history[:-1,2][same]).all()
    times=change[:,0].nonzero().flatten()+1
    assert len(times)>0 and 7<=times[0]<=12
    delta=times.diff()
    assert ((delta>=9)&(delta<=14)).all() and times[-1]+14>=CUT
    return times


def renew(history,n,seed,stop):
    """Input excludes even the first period after CUT. Simulate residual life conditional on survival."""
    assert isinstance(n,int) and 0<n and CUT<stop<=H
    g=torch.Generator(device="cpu").manual_seed(seed)
    last=int(cuts(history)[-1])
    start=last+torch.randint(max(9,CUT-last),15,(n,),generator=g)
    init=history[-1].expand(n,3).clone()
    out=init[:,None].expand(n,stop-CUT,3).clone()
    time=torch.arange(CUT,stop)
    state=init
    # Independent uniforms for the two rotations, amplitude and holding time.
    for _ in range(55):
        if not (start<stop).any():
            break
        sign=torch.randint(0,2,(n,2),generator=g,dtype=torch.float32)*2.-1.
        change=sign*(.6+.8*torch.rand(n,2,generator=g))*math.pi
        amp=torch.rand(n,1,generator=g)*.5+.8
        state=torch.cat((torch.remainder(state[:,:2]+change,2.*math.pi),amp),dim=1)
        out=torch.where((time[None]>=start[:,None])[:,:,None],state[:,None],out)
        start=start+torch.randint(9,15,(n,),generator=g)
    assert (start>=stop).all()
    return out


def fields(fp):
    g=64
    basis=S.spatial_map(S.forcing_basis(),g,"cpu")
    drive=S.selectors(fp).transpose(0,1).contiguous()
    return S.linear_combination(drive.reshape(-1,4),basis,g).reshape(*drive.shape[:2],g,-1)


def truncate(p,origin):
    """One common origin replicated across the original and sampled suffixes."""
    assert p.n==64 and p.h==H and p.g==64
    p.n=1
    p.init=p.init[origin:origin+1].clone()
    p.initial=p.initial[origin:origin+1].clone()
    p.noise=p.noise[:,origin:origin+1]
    p.force=p.force[:CUT,origin:origin+1].clone()


def identical(x):
    for value in x.values():
        torch.testing.assert_close(value,value[:,:1].expand_as(value),rtol=0.,atol=0.,equal_nan=True)


def stack(log):
    return {k:torch.stack([a[k] for a in log]) for k in log[0]}


def first(flag):
    event=flag.to(torch.int32).argmax(0)+1
    return torch.where(flag.any(0),event,0)


def audit(c,y):
    n=c["draws"]+1
    stop=c["stop"]
    assert stop>CUT and y["cost"].shape==(stop,n)
    for key in ("cost","zero","proposed","initial_free","bad","accepted","physical","reference","latent"):
        assert y[key].shape==(stop,n)
    i=CUT-1
    fee=.01*y["action"][i].square().mean(-1)
    for key in ("action","executed","y","direction","target"):
        assert y[key].shape[:2]==(CUT,n)
    identical({k:a[:CUT] for k,a in y.items() if k not in ("continuation","baseline","candidate","align","square")})
    expected=torch.where(y["accepted"],y["proposed"],y["initial_free"])
    torch.testing.assert_close(expected,y["cost"],rtol=2.e-10,atol=1.e-9,equal_nan=True)
    for key in ("candidate","baseline","align","square"):
        assert y[key].shape==(stop-i,n)
    finite=torch.isfinite(y["baseline"]+y["candidate"]+y["align"]+y["square"])
    paid=y["candidate"][0]+fee
    torch.testing.assert_close(y["proposed"][i],paid,rtol=2.e-10,atol=1.e-9,equal_nan=True)
    torch.testing.assert_close(y["initial_free"][i],y["baseline"][0],rtol=2.e-10,atol=1.e-9,equal_nan=True)
    torch.testing.assert_close((y["candidate"]-y["baseline"])[finite],
                               (y["align"]+y["square"])[finite],rtol=2.e-10,atol=1.e-9)
    assert (y["square"][finite]>=0).all()
    assert y["continuation"].shape==(n,stop-CUT,3)
    bad=(~finite).any(0)|(~fee.isfinite())|y["bad"][:CUT].any(0)
    failed=y["bad"]|~torch.isfinite(y["cost"]+y["zero"])
    check=~failed
    assert (expected[check]<=y["initial_free"][check]).all()
    return dict(pulse_invalid=int(bad.sum()),path_invalid=int(failed.any(0).sum()),
                alarm=int((y["physical"]|y["latent"]|y["reference"]).any(0).sum()),
                first_invalid=first(failed).tolist(),first_pulse_nonfinite=(first(~finite)+i*(~finite).any(0)).tolist())

def fork(p,n,w,free,pulse,prev):
    """Simulate the prefix once, and branch the actual controller memory with it."""
    assert p.n==1
    reader=p.readers["contrast"]
    assert reader.memory.ndim==3 and reader.memory.shape[1]==1
    reader.memory=reader.memory.repeat(1,n,1)
    reader.mask=reader.mask.repeat(n,1)
    reader.y=reader.y.repeat(n,1)
    p.n=n
    p.initial=p.initial.repeat(n)
    p.noise=p.noise.expand(-1,n,-1)
    return w.repeat(n,1,1),free.repeat(n,1,1),pulse.repeat(1,n,1,1),prev.repeat(n,1)


def pulse_cost(op,paths):
    untreated,proposed=paths
    d=proposed-untreated
    a=2*op.weight*(d.real*untreated.real+d.imag*untreated.imag)
    q=op.weight*V.squared(d)
    a,q=a.sum((-2,-1)),q.sum((-2,-1))
    base,charged=op.energy(paths)[0]
    return dict(align=a,square=q,baseline=base,candidate=charged)


def histories(p,c,continuation):
    n,stop=c["draws"]+1,c["stop"]
    env=p.op
    threshold=p.initial.clamp_min(1.)*100
    w=zero=p.init
    assert p.n==1
    prev=torch.zeros(1,8)
    before,output,branches=[],[],[]
    tic=time.monotonic()
    for t in range(stop):
        if t==CUT:
            w,zero,pulse,prev=fork(p,n,w,zero,trials,prev)
            load=fields(continuation)
        y,z,direction,act,latent,bad,field=p.observe(t,w,prev,"contrast")
        k=p.n
        now=t<CUT
        if now:
            drive=p.force[t]
            state=torch.cat((zero,w,w))
        else:
            drive=load[t-CUT]
            state=torch.cat((zero,w,w,pulse.flatten(0,1)))
        force=drive.repeat(3 if now else 5,1,1)
        force[2*k:3*k]+=p.force_action(act)
        states=p.advance(state,force)
        zero=states[:k]
        trials=states[k:3*k].reshape(2,k,p.g,-1)
        energies=env.energy(trials)[0]
        fee=.01*act.square().mean(-1)
        proposed=energies[-1]+fee
        bad=bad|~torch.isfinite(energies[0]+proposed)
        take=V.accept(proposed,energies[0],~bad)
        w=V.pair(take,trials[-1],trials[0])
        command=torch.where(take[:,None],act,0.)
        prev=command.float()
        cost=env.energy(w)[0]
        reference=env.energy(zero)[0]
        def keep(a):
            return a.expand((n,*a.shape[1:])).clone() if now else a
        if now:
            truth=field.flatten(1)@p.readout
            before.append(dict(y=keep(y),action=keep(act),executed=keep(command),direction=keep(direction),
                               target=keep(truth)))
        out=dict(energy=cost,cost=cost+fee*take,zero=reference,accepted=take,proposed=proposed,
                 initial_free=energies[0],latent=latent,bad=bad,reference=(reference>threshold)|~reference.isfinite(),
                 physical=(cost>threshold)|~cost.isfinite())
        output.append({key:keep(value) for key,value in out.items()})
        if t==CUT-1:
            branches.append({key:keep(value) for key,value in pulse_cost(env,trials).items()})
        elif t>=CUT:
            pulse=states[3*k:].reshape(2,k,p.g,-1)
            branches.append(pulse_cost(env,pulse))
        if t+1==CUT or (t+1)%25==0:
            print("paid",t+1,"of",stop,"fields",len(states),"seconds",round(time.monotonic()-tic,3),flush=True)
    return dict(**stack(before),**stack(output),**stack(branches),continuation=continuation)


@torch.no_grad()
def execute(c,target):
    assert c["stage"]=="continuation" and c["variant"]=="base" and c["policy"]=="veto"
    p=panel.Panel(c,"cpu")
    origin=c["origin"]
    fp=raw(c,p.proof)
    length=c["stop"]-CUT
    history=fp[:CUT]
    sampled=renew(history,c["draws"],c["future_seed"],c["stop"])
    stored=fp[None,CUT:c["stop"]]
    sequence=torch.cat((stored,sampled))
    original=fields(fp[None,:c["stop"]])
    torch.testing.assert_close(original[:,0],p.force[:c["stop"],origin],atol=5.e-15,rtol=1.e-14)
    truncate(p,origin)
    entry=dict(before=history,initial=p.init,noise=p.noise,original=stored,sampled=sampled)
    record=histories(p,c,sequence)
    result=audit(c,record)
    return record,dict(**p.info,**result,entry=common.hashes(entry),hashes_out=common.hashes(record),
                       schedule_ids=[common.tensor_id(x) for x in sequence],
                       prefix_cuts=cuts(history).tolist(),period_steps=3*CUT+5*len(sequence)*length)
