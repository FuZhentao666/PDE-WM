"""Branch labels and prospective features on assigned development paths."""
from __future__ import annotations
import time
import torch
from pde_wm import wave10_risk_tree as r
from pde_wm.wave10.common import ident,hashes,load,base,tensor_id

v,s,margin=r.v,r.s,r.margin
SCALES=(0.,.25,.5,.75,1.)
DATES=(1,20,50,100,150,200,250,300,350,400,450,490,500)
PANELS=("base","damping","hold","weaker","weak_transport","layout")
ENDS=(20,50,100,200,500)


def config(group):
    assert group in ("trial","labels","factors","refine","calib","valuelabels")
    default=dict(stage="labels",env="turb",n=64,horizon=500,scheme="low",fit=0,
                 proposal="contrast",policy="veto",variant="base",periods=DATES)
    def spec(role,j,env="turb",proposal="contrast",**updates):
        ds=330181001+(1000003 if env=="jets" else 0)+5003*role+j*239
        c=dict(default,env=env,proposal=proposal,initial=ds,noise=ds+20000023,fit=j)
        c.update(updates)
        return c
    if group=="trial":
        return [spec(0,0,e,m,horizon=50,n=16,periods=(1,20,50),policy=k)
                for e in ("turb","jets") for m in ("contrast","direct") for k in ("veto","raw")]
    if group=="labels":
        return [spec(1,b,e,m,policy="raw") for b in range(3) for e in ("turb","jets")
                for m in ("contrast","direct")]
    if group=="calib":
        return [spec(2,b,e,m,policy="raw") for b in range(3) for e in ("turb","jets")
                for m in ("contrast","direct")]
    if group=="factors":
        return [spec(3,b,e,variant=var,periods=(20,50,250)) for b in range(3)
                for var in PANELS for e in ("turb","jets")]
    if group=="refine":
        return [spec(4,0,e,scheme=k,n=4,periods=(20,50)) for e in ("turb","jets")
                for k in ("low","wide","fine")]
    return [spec(5,b,e,periods=DATES) for b in range(3) for e in ("turb","jets")]


def input_bank(c):
    """A subset is an exact prefix of a full outcome-independent input assignment.

    Generate before truncation. Changing n or h in the random sampler changes
    other draws, even with the same seed. Keep the parent proof in every job.
    """
    n,h=c["n"],c["horizon"]
    size=c.get("bank_n",n)
    horizon=c.get("bank_horizon",h)
    assert 0<n<=size and 0<h<=horizon
    bank,proof=v.inputs(c["env"],c["initial"],c["noise"],size,horizon)
    if size==n and h==horizon:
        return bank,proof
    used=dict(bank,initial=bank["initial"][:n].contiguous(),
              drive=bank["drive"][:n,:h].contiguous(),noise=bank["noise"][:n,:h].contiguous())
    before=proof["input_id"]
    return used,dict(proof,parent_input_id=before,used_hashes=hashes(used),
                     starts=proof["starts"][:n],projected=proof["projected"][:n],
                     subset=[0,n,h],parent_shape=[size,horizon])


class Panel:
    def __init__(self,c,device):
        self.c=c
        self.env=env=c["env"]
        self.h,self.n=h,n=c["horizon"],c["n"]
        self.device=device
        variant=c["variant"]
        self.spec=spec=v.settings(env,c["scheme"])
        self.op=op=r.Flow(spec,device,"damping" if variant=="shift_damp" else variant)
        self.g=g=op.n
        bank,self.proof=input_bank(c)
        self.fit=tuple(c["refit"]) if "refit" in c else v.SOURCES[c["fit"]]
        self.readers,self.ids=v.controllers(env,*self.fit,device)
        self.anchor=load(base(env,self.fit[0])/"anchor.pt")["anchor"]
        self.basis=self.anchor["pod_basis"].to(device)
        self.init=s.embed(bank["initial"],g).to(device)
        self.initial=op.energy(self.init)[0]
        self.noise=bank["noise"].transpose(0,1).contiguous().to(device)
        self.sites=bank["sites"].to(device)
        readout,antenna=bank["original_readout"],bank["jets"]
        if variant in ("single","mixed"):
            from pde_wm.wave10_risk_modes import replacement
            antenna,readout,_=replacement(antenna,spec["period"],variant)
        self.readout=readout.to(device)
        if variant in ("layout","shift_damp","mix_shift","mix_hidden"):
            self.sites=(self.sites+self.sites.new_tensor(c.get("shift",[5,7])))%64
        drive=bank["drive"].transpose(0,1).contiguous()
        from pde_wm.wave10_risk_phase import drive_transfer
        drive=drive_transfer(drive,variant)
        self.maps=s.spatial_map(antenna,g,device)
        source=s.spatial_map(s.forcing_basis(),g,device)
        self.force=s.linear_combination(drive.reshape(-1,4).to(device),source,g).reshape(h,n,g,-1)
        self.scales=torch.tensor(SCALES,device=device,dtype=torch.float64)
        self.info=dict(source=self.proof,weights={k:q["state_id"] for k,q in self.ids.items()},
                       fit=self.fit,solver=spec,hashes=hashes(dict(force=drive,sites=self.sites,
                       noise=self.noise,antenna=self.maps,readout=self.readout)))
    def observe(self,t,w,prev,name):
        f=self.op.physical(w)[:,::self.g//64,::self.g//64].float()
        y=f[:,self.sites[:,0],self.sites[:,1]]+self.noise[t]
        if name=="oracle":
            p=f.flatten(1)@self.readout
            z=p
            mon=p
        else:
            reader=self.readers[name]
            z,p=reader.update(t,y,torch.ones_like(y),prev)
            mon=torch.cat((z,p,reader.memory[0]),-1)
        bad=~torch.isfinite(mon).all(-1)|~torch.isfinite(y).all(-1)
        latent=bad|(mon.abs()>100).any(-1)
        proposal=-.25*p.clamp(-1.2,1.2)
        action=torch.where(bad[:,None],0.,proposal).double()
        return y,z,p,action,latent,bad,f
    def force_action(self,a):
        return s.linear_combination(a.reshape(-1,8).double(),self.maps,self.g)
    def advance(self,fields,forces):
        return margin.advance(self.op,fields,forces,self.spec["substeps"])


def features(y,previous,z,p,t,h,history):
    """Only the current and past measurements, executed commands and causal readout."""
    entry=torch.cat((y,previous),dim=-1).double()
    while len(history)<3:
        history.append(torch.zeros_like(entry))
    history.append(entry)
    del history[:-4]
    age=entry.new_full((*entry.shape[:-1],1),(h-t)/h)
    return torch.cat((*history,z.double(),p.double(),age),-1)

def labels(op,bank):
    zero=bank[:,:1]
    d=bank-zero
    a=(2*op.weight)*(d.real*zero.real+d.imag*zero.imag)
    q=op.weight*v.squared(d)
    return torch.stack((a.sum((-2,-1)),q.sum((-2,-1)),op.energy(bank)[0]),-1)


@torch.no_grad()
def execute(c,device="cuda"):
    p=Panel(c,device)
    op=p.op
    n,h,g=p.n,p.h,p.g
    zero=w=p.init
    prev=torch.zeros(n,8,device=device)
    hist=[]
    periods=tuple(c["periods"])
    assert list(periods)==sorted(set(periods)) and periods[0]>0 and periods[-1]<=h
    k=len(SCALES)
    live=w.new_empty(0,k,n,g,g//2+1)
    logged=[]
    panel=torch.zeros(len(periods),h,k,n,3,device=device,dtype=torch.float64)
    count=0
    tic=time.monotonic()
    for t in range(h):
        y,z,est,act,latent,bad,field=p.observe(t,w,prev,c["proposal"])
        feat=features(y,prev,z,est,t,h,hist)
        fresh=(t+1) in periods
        scales=p.scales if fresh else p.scales[::k-1]
        u=act[None]*scales[:,None,None]
        count+=n*(1+len(scales)+len(live)*k)
        state=torch.cat([zero,w.repeat(len(scales),1,1),live.flatten(0,2)],0)
        force=p.force[t].repeat(1+len(scales)+len(live)*k,1,1)
        stop=n*(1+len(scales))
        force[n:stop]+=p.force_action(u)
        states=p.advance(state,force)
        zero=states[:n]
        trials=states[n:stop].view(len(scales),n,g,-1)
        live=states[stop:].reshape(len(live),k,n,g,g//2+1)
        if fresh:
            live=torch.cat([live,trials[None]])
        if len(live):
            panel[:len(live),t]=labels(op,live)
        sums=op.energy(trials)[0]
        fee=.01*act.square().mean(-1)
        bad=bad|~torch.isfinite(sums[0]+sums[-1]+fee)
        take=v.accept(sums[-1]+fee,sums[0],~bad)
        if c["policy"]=="raw":
            take=torch.ones_like(take)
        else:
            assert c["policy"]=="veto"
        w=v.pair(take,trials[-1],trials[0])
        paid=op.energy(w)[0]
        ref=op.energy(zero)[0]
        command=torch.where(take[:,None],act,0.)
        prev=command.float()
        target=field.flatten(1)@p.readout
        true_z=field.flatten(1)@p.basis/len(p.basis)
        threshold=p.initial.clamp_min(1.)*100
        logged.append(dict(x=feat,action=act,executed=command,y=y,estimate=z,direction=est,
                           projected=true_z,target=target,zero=ref,energy=paid,fee=fee*take,
                           cost=paid+fee*take,initial_free=sums[0],proposed=sums[-1]+fee,
                           physical=(paid>threshold)|~torch.isfinite(paid),
                           reference=(ref>threshold)|~torch.isfinite(ref),
                           latent=latent,bad=bad,accepted=take))
        if (t+1)%10==0 or t+1==h:
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            print("step",t+1,"periods",count,"seconds",round(time.monotonic()-tic,3),flush=True)
    series={k:torch.stack([q[k] for q in logged]).cpu() for k in logged[0]}
    panel=panel.cpu()
    positions=torch.tensor(periods)-1
    series.update(branch=panel,positions=positions,initial=p.initial.cpu())
    stats=audit(series,c)
    return series,dict(**p.info,**stats,period_steps=count)


def audit(x,c):
    h,n=c["horizon"],c["n"]
    idx=x["positions"]
    K=len(SCALES)
    f=x["branch"]
    assert f.shape==(len(idx),h,K,n,3)
    assert idx.tolist()==[q-1 for q in c["periods"]]
    assert not f[(torch.arange(h)[None,:]<idx[:,None])].any()
    a,q,e=f.unbind(-1)
    source=e[:,:,:1]
    ok=torch.isfinite(e)&torch.isfinite(source)
    assert torch.allclose((a+q)[ok],(e-source)[ok],atol=1.e-9,rtol=2.e-10)
    trial=e[torch.arange(len(idx)),idx]
    assert torch.allclose(trial[:,0],x["initial_free"][idx],equal_nan=True)
    fee=.01*x["action"][idx].square().mean(-1)
    assert torch.allclose(trial[:,-1]+fee,x["proposed"][idx],equal_nan=True)
    assert torch.allclose(x["cost"],x["energy"]+.01*x["executed"].square().mean(-1),equal_nan=True)
    if c["policy"]=="veto":
        expect=v.accept(x["proposed"],x["initial_free"],~x["bad"])
        assert torch.equal(x["accepted"],expect)
    valid=~x["bad"].any(0)&torch.isfinite(x["cost"]+x["zero"]).all(0)&(x["zero"].sum(0)>0)
    signed=(x["cost"]-x["zero"]).sum(0)
    return dict(valid=int(valid.sum()),alarms=int((x["latent"]|x["physical"]|x["reference"]).any(0).sum()),
                invalid_targets=int((~ok.all(1)).sum()),losses=int(((signed>0)&valid).sum()),
                gain=None if not valid.all() else float((-100*signed/x["zero"].sum(0)).mean()))
