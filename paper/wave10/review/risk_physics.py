"""Fixed physical factors, mechanisms and held observer checks on the old development panels."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
if __package__:
    from . import risk_tables as rt
else:
    import risk_tables as rt

SCALES=(0.,.25,.5,.75,1.)
GROUPS=("factors","phase","modes","fieldmodes","transportfit","phasefine","refine","senstrain","sensx")
KEY={"factors":"main","phase":"main","modes":"main","fieldmodes":"field",
     "phasefine":"refine","refine":"refine","transportfit":"different_fit","senstrain":"raw","sensx":"raw_new"}


def endpoints(row,x,idx):
    ends=[]
    for t,h in enumerate(rt.ENDS):
        values=rt.evaluate(lambda k:x[k][idx,t],h)
        ends.append(dict(row,h=h,**values))
    return ends


def rich_summary(row,x,idx,dates,windows):
    """All scales contribute to verification. Only the full proposal enters this table."""
    out=[]
    total=x["net"][idx]
    valid=x["valid_branch"][idx]
    summed=(x["alignment"][idx]+x["square"][idx])+x["fee"][idx]
    rt.require(total.shape==valid.shape and valid.shape[1:3]==(len(dates),5),"pulse clocks")
    rt.require(valid.dtype==bool and np.isfinite(total[valid]).all(),"incomplete pulse label")
    rt.require((x["square"][idx][valid]>=0).all(),"negative squared term")
    one_fee=.01*(x["proposed"][idx]**2).mean(-1)
    fee=one_fee[:,:,None,:]*np.square(SCALES)[None,None,:,None]
    np.testing.assert_allclose(x["fee"][idx][valid],fee[valid],atol=1.e-15,rtol=2.e-11)
    np.testing.assert_allclose(total[:,:,0][valid[:,:,0]],0.,atol=1.e-10)
    np.testing.assert_allclose(total[valid],summed[valid],atol=2.e-8,rtol=2.e-10)
    for m in windows:
        s=x["S"+str(m)][idx]
        t=x["T"+str(m)][idx]
        np.testing.assert_allclose(total[valid],(t-s)[valid],atol=2.e-8,rtol=2.e-10)
        for k,date in enumerate(dates):
            ok=valid[:,k,-1].ravel()
            local=s[:,k,-1].ravel()
            tail=t[:,k,-1].ravel()
            loss=total[:,k,-1].ravel()
            p=local>0
            extra=loss>0
            b=(~ok).sum()
            out.append(dict(row,period=date,window=m,n=len(ok),invalid=b,selected=x["accepted"][idx,k].sum(),
                       local_win=(p&ok).sum(),long_loss=(extra&ok).sum(),both=(p&extra&ok).sum(),
                       local=local.mean() if not b else None,tail=tail.mean() if not b else None,
                       net=loss.mean() if not b else None,signed=x["alignment"][idx,k,-1].mean() if not b else None,
                       square=x["square"][idx,k,-1].mean() if not b else None,
                       fee=x["fee"][idx,k,-1].mean() if not b else None,
                       amplified=(x["amplification"][idx,k,-1]>1.000001).sum(),
                       undefined_amplification=(~np.isfinite(x["amplification"][idx,k,-1])).sum()))
    return out


def compare(bank):
    def whole(x):
        return x.mean() if np.isfinite(x).all() else None
    for i,e in enumerate(rt.ENV):
        for key,q in bank.items():
            group,env,variant,scheme=key
            if env!=e or variant=="base":
                continue
            parent=("main" if group=="field" else group,env,"base",scheme)
            ref=bank[parent]
            other="base"
            if group=="field":
                ref=bank["main",env,variant,scheme]
                other="frozen_control_"+variant
            rt.require(ref["input_ids"]==q["input_ids"] and ref["fit_ids"]==q["fit_ids"],"unpaired factor")
            rt.require(q["gain"].shape==ref["gain"].shape,"unpaired sizes")
            ok=np.isfinite(q["gain"])&np.isfinite(ref["gain"])
            change=np.full_like(q["gain"],np.nan,dtype=float)
            np.subtract(q["gain"],ref["gain"],out=change,where=ok)
            width=len(change)
            if width==3:
                avg,lo,hi=rt.interval(change.mean(-1),rt.weights(width,8010500+i))
            else:
                avg,lo,hi=whole(change),None,None
            with np.errstate(invalid="ignore"):
                delta=np.where(ok,q["cost"]-ref["cost"],np.nan)
                dz=q["zero"]-ref["zero"]
            yield dict(group=group,env=e,variant=variant,grid=scheme,comparator=other,n=change.size,blocks=width,
                       invalid=(~np.isfinite(change)).sum(),average=avg,lo=lo,hi=hi,higher=(change>0).sum(),
                       lower=(change<0).sum(),tied=(change==0).sum(),cost_difference=whole(delta),
                       zero_difference=whole(dz),excess_difference=whole(delta-dz),
                       **{"fit_"+str(k):whole(change[k]) if k<width else None for k in range(3)})


def run(root,out):
    bank={}
    outcomes,branches=[],[]
    for label in GROUPS:
        m,x=rt.panel(root,label)
        if "net" in x:
            dates=(20,50) if KEY[label]=="refine" else (20,50,250)
            rt.require(tuple(m["dates"])==dates and tuple(m["windows"])==(1,2,4,8,16)
                       and tuple(m["scales"])==SCALES,"pulse plan")
        data=defaultdict(list)
        for j,job in enumerate(m["jobs"]):
            c=job["config"]
            data[c["env"],c["variant"],c["scheme"]].append(j)
        for (env,name,grid),ix in data.items():
            cfgs=[m["jobs"][j]["config"] for j in ix]
            fits=3 if label in ("factors","phase","modes","fieldmodes","senstrain") else 1
            rt.require([c["fit"] for c in cfgs]==list(range(fits)),"partial factors")
            group=KEY[label]
            for c in cfgs:
                rt.require(c["horizon"]==500 and c["n"]==(4 if group=="refine" else 64)
                           and c["proposal"]==("oracle" if group=="field" else "contrast"),"changed study")
                if "net" not in x:
                    rt.require(c["arms"]==["raw"],"unexpected sensor arm")
                if "net" in x:
                    rt.require(c["policy"]=="veto" and tuple(c["periods"])==dates,"wrong pulse policy")
            head=dict(panel=label,group=group,env=env,variant=name,grid=grid,fits=fits)
            idx=np.array(ix)
            outcomes.extend(endpoints(head,x,idx))
            if "net" in x:
                branches.extend(rich_summary(head,x,idx,m["dates"],m["windows"]))
            def get(k):
                return x[k][idx,-1].reshape(fits,-1)
            key=(group,env,name,grid)
            rt.require(key not in bank,"duplicate factor")
            bank[key]=dict(input_ids=[m["jobs"][j]["inputs"] for j in ix],
                          fit_ids=[m["jobs"][j]["weights"] for j in ix],gain=get("gain"),
                          cost=np.where(get("invalid_numerator"),np.nan,get("cost")),
                          zero=np.where(get("invalid_reference"),np.nan,get("zero")))
    pairs=list(compare(bank))
    for key,rows in (("physics",outcomes),("branches",branches),("factors",pairs)):
        rt.write_table(out/(key+".csv"),rows)
        print(key,len(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    run(a.root,a.out)
