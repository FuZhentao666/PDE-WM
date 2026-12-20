"""Matched menu, same-state scoring and independent feedback in the development simulator."""
import argparse
from pathlib import Path

import numpy as np

if __package__:
    from . import risk_tables as rt
else:
    import risk_tables as rt

ARMS=("affine_est","affine_proj","linear_est","linear_proj","pde_est","pde_proj","pde_full",
      "energy_full","preview_full")
# Each contrast changes one named input, holding the proposer fixed on probes.
PAIRS=[("affine_proj","affine_est"),("linear_proj","linear_est"),("linear_est","affine_est"),
       ("linear_proj","affine_proj"),("pde_est","linear_est"),("pde_proj","linear_proj"),
       ("pde_proj","pde_est"),("pde_full","pde_proj"),("energy_full","pde_full"),
       ("preview_full","energy_full")]
DATES=(1,20,50,250,499,500)


def choices(scores):
    rt.require(scores.shape[-1]==5,"five fractions required")
    good=np.isfinite(scores).all(-1)
    return np.where(good,scores.argmin(-1),0),good


def paired_probe(a,b,oracle):
    """Each method is applied to the exact same five options, before the next observation."""
    i,valid=choices(a)
    j,v=choices(b)
    r,q=choices(oracle)
    ok=valid&v&q
    def regret(indices):
        if not ok.all():
            return None
        charge=np.take_along_axis(oracle,indices[...,None],axis=-1)[...,0]
        gap=charge-oracle.min(-1)
        rt.require((gap>=0).all(),"negative menu regret")
        return gap.mean()
    return dict(n=ok.size,missing=int((~ok).sum()),changes=int((ok&(i!=j)).sum()),
                from_zero=int((ok&(j==0)&(i>0)).sum()),to_zero=int((ok&(j>0)&(i==0)).sum()),
                first_vs_preview=int((ok&(r!=i)).sum()),second_vs_preview=int((ok&(r!=j)).sum()),
                first_regret=regret(i),second_regret=regret(j))


def compare(root):
    m,x=rt.panel(root,"crossmodel")
    rt.require(tuple(m["arms"])==ARMS and tuple(m["periods"])==DATES,"assigned arms and dates")
    rt.require(len(m["jobs"])==6 and x["code"].shape==(6,500,len(ARMS),16),"job bank")
    rt.require(x["probe"].shape==(6,len(DATES),len(ARMS),16,5),"fixed probes")
    if not ((x["code"]>=0)&(x["code"]<5)).all():
        raise ValueError("unknown executed action code")
    for j in m["jobs"]:
        c=j["config"]
        rt.require(c["role"]=="development" and (c["bank_n"],c["n"],c["horizon"])==(64,16,500),
                   "development only")
        rt.require(j["inputs"]==j["source"]["inputs"] and j["weights"]==j["source"]["weights"]
                   and j["account"]==dict(period_steps=484000,paid=80000,prediction=399600,probe=4400),
                   "mismatched inputs or budget")
    outcomes,contrasts,probes,width=[],[],[],[]
    for eidx,env in enumerate(rt.ENV):
        idx=[i for i,j in enumerate(m["jobs"]) if j["config"]["env"]==env]
        rt.require([m["jobs"][i]["config"]["fit"] for i in idx]==[0,1,2],"fit count")
        idx=np.asarray(idx)
        ref=x["probe"][idx]
        same,ok=choices(ref[:,:,0])
        actual=x["code"][idx][:,np.array(DATES)-1,0]
        np.testing.assert_array_equal(same[ok],actual[ok])
        w=rt.weights(len(idx),7913211+eidx)
        for i,arm in enumerate(ARMS):
            times=x["time"][idx,:,i]
            rt.require(times.shape==(3,500) and np.isfinite(times).all() and (times>=0).all(),"latency")
            for t,h in enumerate(rt.ENDS):
                summary=rt.evaluate(lambda k:x[k][idx,t,i],h)
                latency=times[:,:h]
                outcomes.append(dict(env=env,arm=arm,h=h,**summary,selection_ms=latency.mean(),
                                     p95_ms=np.quantile(latency,.95),p99_ms=np.quantile(latency,.99),
                                     n_invalid_menu=x["failed"][idx,:h,i].sum(),
                                     n_invalid_reader=x["read_bad"][idx,:h,i].sum(),
                                     options=5*16*3*h,model_periods=5*16*3*(2*h-int(h==500))))
        for first,second in PAIRS:
            a,b=(ARMS.index(k) for k in (first,second))
            diff=x["gain"][idx,-1,a]-x["gain"][idx,-1,b]
            common=np.isfinite(diff)
            avg,lo,hi=rt.interval(diff.mean(-1),w)
            contrasts.append(dict(env=env,first=first,second=second,n=diff.size,invalid=(~common).sum(),
                             higher=(diff>0).sum(),tied=(diff==0).sum(),lower=(diff<0).sum(),
                             mean=avg,lo=lo,hi=hi))
            for j,t in enumerate(DATES):
                stat=paired_probe(ref[:,j,a],ref[:,j,b],ref[:,j,-1])
                probes.append(dict(env=env,first=first,second=second,period=t,**stat))
        for k in idx:
            p=x["parent_cost"][k]
            q=x["parent_zero"][k]
            valid=x["parent_valid"][k]&np.isfinite(p)&np.isfinite(q)&(q>0)&x["valid"][k,-1,0]
            original=np.divide(100*(q-p),q,where=valid,out=np.full_like(q,np.nan))
            rerun=x["gain"][k,-1,0]
            width.append(dict(env=env,fit=m["jobs"][k]["config"]["fit"],
                              first_error=x["action_delta"][k,0].max(),max_error=x["action_delta"][k].max(),
                              zero_diff=x["zero_delta"][k].max(),missing=(~valid).sum(),
                              code_changes=(x["code"][k,:,0]!=x["parent_choice"][k]).sum(),
                              sign_changes=(((rerun<0)!=(original<0))&valid).sum(),
                              largest_gain_diff=np.abs(rerun-original).max()))
    return dict(model_outcomes=outcomes,model_contrasts=contrasts,model_probes=probes,model_width=width)


def run(root,out):
    for name,records in compare(root).items():
        rt.write_table(out/(name+".csv"),records)
        print(name,len(records))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    opt=cli.parse_args()
    run(opt.root,opt.out)
