"""Check matched-radius probe decisions separately from genuine receding-horizon reruns."""
import argparse
from pathlib import Path
import numpy as np
if __package__:
    from . import risk_tables as rt
    from .risk_crossmodel import DATES,choices
else:
    import risk_tables as rt
    from risk_crossmodel import DATES,choices

ARMS=("proposal","proposal_min","field_min","field","orient")
PAIRS=((1,0),(2,1),(3,2),(3,0),(4,0),(2,4))


def probe(a,b):
    """Different menus. Compare cost of each menu's best command, without indexing across menus."""
    i,active=choices(a)
    j,ok=choices(b)
    valid=active&ok
    np.testing.assert_allclose(a[...,0],b[...,0],atol=2.e-10,rtol=2.e-10,equal_nan=True)
    diff=a.min(-1)-b.min(-1)
    return dict(n=valid.size,missing=(~valid).sum(),lower=(valid&(diff<0)).sum(),
                higher=(valid&(diff>0)).sum(),tied=(valid&(diff==0)).sum(),
                mean_difference=diff.mean() if valid.all() else None,
                first_accept=(valid&(i>0)).sum(),second_accept=(valid&(j>0)).sum())


def audit_length(x):
    a,b,d=x["u_norm"],x["v_norm"],x["inner"]
    rt.require(a.shape==b.shape==d.shape==x["menu_length"].shape==(6,500,4,16),"trajectory dimensions")
    rt.require((a>=0).all() and (b>=0).all() and (np.abs(d)<=a*b+1.e-12).all(),"direction norm or angle")
    smaller=np.minimum(a,b)
    expected=np.stack((smaller[:,:,0],smaller[:,:,1],b[:,:,2],a[:,:,3]),2)
    np.testing.assert_allclose(expected,x["menu_length"],atol=2.e-12,rtol=2.e-12)
    np.testing.assert_allclose(a[:,:,0,:][:,0],a[:,:,1,:][:,0],atol=1.e-6,rtol=1.e-6)
    np.testing.assert_allclose(b[:,:,0,:][:,0],b[:,:,1,:][:,0],atol=1.e-6,rtol=1.e-6)
    code=x["code"]
    rt.require(code.shape==(6,500,5,16) and ((code>=0)&(code<=4)).all(),"assignment")
    fees=((expected*code[:,:,1:]/4)**2).sum(1)/8.
    np.testing.assert_allclose(fees,x["effort"][:,-1,1:],rtol=1.e-10,atol=1.e-10)
    q=x["probe"][:,:,1]
    codes,ok=choices(q)
    np.testing.assert_array_equal(codes[ok],code[:,np.array(DATES)-1,1][ok])
    rt.require(np.isfinite(x["time"]).all() and (x["time"]>=0).all() and x["time"].shape==(6,5,500),
               "choice times")


def calculate(root):
    m,x=rt.panel(root,"direction")
    prev,y=rt.panel(root,"crossmodel")
    rt.require(tuple(m["arms"])==ARMS and tuple(m["periods"])==DATES and len(m["jobs"])==6,"roster")
    for j,k in zip(m["jobs"],prev["jobs"],strict=True):
        rt.require(j["inputs"]==k["inputs"] and j["weights"]==k["weights"] and
                   j["source"]["attempts"][-1]["records"]==k["attempts"][-1]["records"],"wrong comparator")
        rt.require(j["account"]==dict(period_steps=364080,paid=40000,forecast=319680,probes=4400),
                   "workload")
    for key in ("cost","gain","valid","effort","zero","alarm","adverse","invalid_numerator","invalid_reference"):
        np.testing.assert_array_equal(x[key][:,:,0],y[key][:,:,-1])
    audit_length(x)
    outcomes,contrasts,menus=[],[],[]
    for i,env in enumerate(rt.ENV):
        idx=np.array([j for j,p in enumerate(m["jobs"]) if p["config"]["env"]==env])
        rt.require([m["jobs"][j]["config"]["fit"] for j in idx]==[0,1,2],"missing refits")
        w=rt.weights(len(idx),7913291+i)
        for k,arm in enumerate(ARMS):
            for j,h in enumerate(rt.ENDS):
                row=rt.evaluate(lambda key:x[key][idx,j,k],h)
                time=x["time"][idx,k,:h]
                hidx=(idx,slice(0,h),k-1)
                outcomes.append(dict(env=env,arm=arm,h=h,**row,choice_mean_ms=time.mean(),
                    choice_p95_ms=np.quantile(time,.95),acceptance=(x["code"][idx,:h,k]>0).mean(),
                    oppose=(x["inner"][hidx]<0).mean() if k else None,
                    field_alarm=x["privileged_alarm"][hidx].any(1).sum() if k else None,
                    bypass=x["bypass"][idx,:h].any(1).sum() if k==3 else None))
        for a,b in PAIRS:
            diff=x["gain"][idx,-1,a]-x["gain"][idx,-1,b]
            mean,lo,hi=rt.interval(diff.mean(-1),w)
            contrasts.append(dict(env=env,first=ARMS[a],second=ARMS[b],n=diff.size,missing=(~np.isfinite(diff)).sum(),
                                  higher=(diff>0).sum(),tied=(diff==0).sum(),lower=(diff<0).sum(),
                                  mean=mean,lo=lo,hi=hi,**{"block_"+str(k):q.mean() for k,q in enumerate(diff)}))
            for j,t in enumerate(DATES):
                scores=x["probe"][idx,j]
                menus.append(dict(env=env,first=ARMS[a],second=ARMS[b],period=t,
                                  **probe(scores[:,a],scores[:,b])))
    return dict(direction_outcomes=outcomes,direction_contrasts=contrasts,direction_probes=menus)


def run(root,out):
    for name,rows in calculate(root).items():
        rt.write_table(out/(name+".csv"),rows)
        print(name,len(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    opt=cli.parse_args()
    run(opt.root,opt.out)
