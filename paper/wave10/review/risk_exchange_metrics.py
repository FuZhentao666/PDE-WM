"""Block-paired effects for the fixed-command and sensor-transfer interventions."""
from collections import namedtuple
import math
import numpy as np
if __package__:
    from . import risk_tables as rt
else:
    import risk_tables as rt

need=rt.require
ORIGINS=("base","single","mixed")
DEST=ORIGINS+("opposite","halfpower")
RULES=("contrast","fir")
LAYOUT=("frozen","geometry","contrast","fir")
PAIRS=tuple((s,r,t) for s in ORIGINS for r in RULES for t in DEST)
ORDER=PAIRS+tuple(("layout",r,"layout") for r in LAYOUT)
HORIZONS=(20,50,100,200,500)
Block=namedtuple("Block","gains losses usable")
CODES=("G1","G2","G3","G4")


def power(n=32,q=24,p=.5):
    return sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(q,n+1))


def check(x,keys):
    shape=x["cost"].shape
    need(tuple(keys) in (PAIRS,ORDER) and len(shape)==4 and shape[1:3]==(5,len(keys)),"layout")
    for k in ("zero","gain","effort","nonzero","valid","invalid_numerator","invalid_reference","adverse",
              "negative","latent_alarm","physical_alarm","reference_alarm","alarm"):
        need(x[k].shape==shape,"fields "+k)
    need((np.diff(x["nonzero"],axis=1)>=0).all() and (x["effort"]>=0).all(),"negative action accounting")
    np.testing.assert_allclose(x["zero"],np.broadcast_to(x["zero"][:,:,:1],shape),
                               rtol=2.e-10,atol=2.e-8,equal_nan=True)
    for i in range(0,len(PAIRS),len(DEST)):
        for key in ("effort","nonzero","latent_alarm"):
            v=x[key][:,:,i:i+len(DEST)]
            np.testing.assert_array_equal(v,np.broadcast_to(v[:,:,:1],v.shape))
    return shape


def scores(x,keys):
    check(x,keys)
    valid=x["valid"][:,-1].all(-1)
    loss=np.where(valid,x["negative"][:,-1].mean(-1),np.nan)
    def bank(a):
        return {k:a[:,i] for i,k in enumerate(keys)}
    return Block(bank(np.where(valid,x["gain"][:,-1].mean(-1),np.nan)),bank(loss),bank(valid))


def parts(g,o,i,r):
    # First swap the receiver or first change the commands. The total is the same.
    a,b,c,d=g[i,r,i],g[o,r,o],g[i,r,o],g[o,r,i]
    return dict(total=a-b,receiver_with_new=a-c,commands_on_old=c-b,receiver_with_old=d-b,
                commands_on_new=a-d,interaction=(a-c)-(d-b))


def components(env,b):
    g=b.gains
    for r in RULES:
        for i in ("single","mixed"):
            for label,v in parts(g,"base",i,r).items():
                yield "base_to_"+i,r,label,v
        for i in ORIGINS:
            plus,minus,low,one=(g[i,r,t] for t in ("mixed","opposite","halfpower","single"))
            yield i,r,"mean_high",.5*(plus+minus)-low
            yield i,r,"signed_high",.5*(plus-minus)
            yield i,r,"low_attenuation",low-one
            yield i,r,"mixed_minus_single",plus-one
    for i in ORIGINS:
        yield i,"comparison","C_minus_FIR",g[i,"contrast",i]-g[i,"fir",i]
    if ("layout","fir","layout") in g:
        get=lambda r:g["layout",r,"layout"]
        for left,right in (("contrast","frozen"),("contrast","geometry"),("geometry","frozen"),
                           ("contrast","fir")):
            yield "layout","comparison",left+"_minus_"+right,get(left)-get(right)
        yield "layout","comparison","C_minus_original",get("contrast")-g["base","contrast","base"]
        yield "layout","comparison","FIR_minus_original",get("fir")-g["base","fir","base"]


def criteria(env,b):
    """Positive oriented margins, including the thresholds in the registered units."""
    need(env in ("jets","turb"),"environment")
    g=b.gains
    if env=="turb":
        x,y={},{}
        for r in RULES:
            base,single,receiver=(g["base",r,"base"],g["single",r,"single"],g["single",r,"base"])
            x.update({r+"_base_loss":-base,r+"_single_gain":single,r+"_change":single-base-10.})
            y.update({r+"_single_gain":single,r+"_same_command":single-receiver-2.})
        return {"G1":x,"G3":y}
    x={}
    for r in RULES:
        base,single=g["base",r,"base"],g["single",r,"single"]
        x.update({r+"_base":base-30.,r+"_decline":base-single-20.})
    old,c,firm=[("layout",r,"layout") for r in ("frozen","contrast","fir")]
    return {"G2":x,"G4":dict(recovery=g[c]-g[old]-10.,fewer_losses=100*(b.losses[old]-b.losses[c]),
                               positive_C=g[c],positive_FIR=g[firm])}


def tests(env,b,w):
    details=[]
    summary=[]
    factors=[]
    for test,vals in criteria(env,b).items():
        matrix=np.stack(list(vals.values()),axis=1)
        need(matrix.shape[0]==32,"all 32 blocks")
        ok=np.isfinite(matrix).all(axis=1)
        passed=ok&(matrix>0).all(axis=1)
        k=int(passed.sum())
        pv=power(q=k)
        summary.append(dict(env=env,test=test,blocks=len(passed),invalid=int((~ok).sum()),
                            successes=k,p=pv,p12=min(1.,12*pv),passes=pv<=.05/12))
        for j,(case,v) in enumerate(vals.items()):
            avg,lo,hi=rt.interval(v,w)
            factors.append(dict(env=env,test=test,component=case,n=32,invalid=int((~np.isfinite(v)).sum()),
                         passes=int((np.isfinite(v)&(v>0)).sum()),mean_margin=avg,lo=lo,hi=hi))
            for i,val in enumerate(v):
                details.append(dict(env=env,test=test,block=i,component=case,margin=val,pass_all=passed[i]))
    return dict(tests=summary,requirements=factors,decisions=details)


def analyze(env,x,confirm=False):
    keys=ORDER if confirm else PAIRS
    n,k,m,size=check(x,keys)
    need((n,size)==((32,256) if confirm else (3,64)),"predefined analysis units")
    w=rt.weights(n,401183+int(confirm)*100019+int(env=="jets"))
    ends=[]
    fits=[]
    for j,(source,method,receiver) in enumerate(keys):
        for l,h in enumerate(HORIZONS):
            kind="feedback" if source==receiver else "fixed_commands"
            tags=dict(env=env,source=source,observer=method,receiver=receiver,mode=kind,h=h)
            row=rt.evaluate(lambda a:x[a][:,l,j],h)
            g=x["gain"][:,l,j]
            avg,lo,hi=rt.interval(g.mean(1),w)
            need((avg is None and row["gain"] is None) or
                 (avg is not None and row["gain"] is not None and np.isclose(avg,row["gain"])),"block averaging")
            ends.append(dict(tags,**row,lo=lo,hi=hi))
            for i in range(n):
                z=rt.evaluate(lambda a:x[a][i,l,j],h)
                fits.append(dict(tags,fit=i,**z))
    b=scores(x,keys)
    diffs=[]
    blocks=[]
    for origin,r,label,v in components(env,b):
        tags=dict(env=env,origin=origin,observer=r,term=label)
        avg,lo,hi=rt.interval(v,w)
        diffs.append(dict(tags,mean=avg,lo=lo,hi=hi,higher=int((v>0).sum()),lower=int((v<0).sum()),
                          equal=int((v==0).sum()),invalid=int((~np.isfinite(v)).sum())))
        for j,step in enumerate(v):
            blocks.append(dict(tags,fit=j,change=step))
    out=dict(endpoints=ends,fits=fits,differences=diffs,changes=blocks)
    if confirm:
        out.update(tests(env,b,w))
    return out
