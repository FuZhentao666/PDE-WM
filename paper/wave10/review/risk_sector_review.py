"""Reconstruct sectorwise one-period priors, then compare them with the realized flux responses."""
from contextlib import nullcontext
from pathlib import Path
import argparse
import zipfile

import numpy as np
if __package__:
    from . import risk_rksector as sim, risk_rotation_law as law, risk_tables as rt
else:
    import risk_rksector as sim, risk_rotation_law as law, risk_tables as rt

BLO,BHI=sim.audit.MIN[0],sim.audit.MAX[0]
PAD=2.**-26
ARC=law.A/3
NA=np.nan


def form(m,e,center,scale):
    rt.require(m.shape==(5,5) and np.isfinite(m).all() and e>=0. and
               (not np.isfinite(e) or np.abs(m).sum()<32.),"terminal matrix")
    h=(m[1:,0]+m[0,1:])/scale
    gram=.5*(m[1:,1:]+m[1:,1:].T)
    q=2.*BHI**2*np.linalg.norm(gram)
    constant=m[0,0]-h@center
    return h,constant,(e+q)*(1.+sim.ACC)


def sector(bound,held,old,mid):
    j,c,ej=bound
    k,d,eh=held
    g=j.reshape(2,2)
    q=np.stack(((g*mid).sum(1),g[:,1]*mid[:,0]-g[:,0]*mid[:,1]),axis=-1)
    contrast=j@mid.ravel()-k@old.ravel()
    beta=c-d
    cost=ej+eh+PAD
    # Angular outer hull for strict signs. Enlarge the nominal arc for rounded rotations.
    left,right=law.support(q,np.arccos(sim.BOUND))
    left+=contrast
    right+=contrast
    low=np.nextafter(beta+min(BLO*left,BHI*left)-cost,-np.inf)
    high=np.nextafter(beta+max(BLO*right,BHI*right)+cost,np.inf)
    if low>0.:
        lower=upper=1.
    elif high<0.:
        lower=upper=0.
    elif not np.isfinite(cost):
        lower,upper=0.,1.
    else:
        left=contrast+min((beta-cost)/BLO,(beta-cost)/BHI)
        right=contrast+max((beta+cost)/BLO,(beta+cost)/BHI)
        p=law.probability(q,[-left,-right],arc=ARC)
        lower,upper=p[0,0],p[1,1]
    rt.require(low<=high and 0<=lower<=upper+1.e-12 and upper<=1.,"invalid interval")
    return np.array([low,high,lower,max(lower,upper)])


def prediction(x):
    old=sim.directions(x["initial"])
    parts=[]
    for i in range(10):
        mid,c,s=sim.chart(x["initial"],i)
        rt.require(s==x["scale"][i] and np.max(abs(c-x["center"][i]))<2.e-15,"wrong center")
        rt.require(bool(x["exhausted"][i])==bool(np.isinf(x["charge"][i])),"overflow accounting")
        this=form(x["matrix"][i],x["charge"][i],x["center"][i],s)
        if i==0:
            original=this
        else:
            parts.append(sector(this,original,old,mid))
    cells=np.stack(parts)
    region=np.array([np.min(cells[:,0]),np.max(cells[:,1]),cells[:,2].mean(),cells[:,3].mean()])
    return cells,region


def combine(new,baseline):
    a=np.minimum(new[1::2],baseline[1::2])
    b=np.maximum(new[::2],baseline[::2])
    rt.require((a+1.e-11>=b).all(),"disjoint priors")
    return np.column_stack((np.minimum(a,b),np.maximum(a,b))).ravel()


def value(m,u):
    y=np.r_[1.,u]
    return y@m@y


def test_case(x,drive,flux,recorded,cells,all_ranges):
    old=sim.directions(x["initial"])
    mag=np.linalg.norm(drive[:2])
    units=drive.reshape(2,2)/mag
    rt.require(BLO<=mag<=BHI and abs(np.linalg.norm(units[1])-1.)<2.e-12,"new amplitude")
    angle=np.arctan2(-old[:,0]*units[:,1]+old[:,1]*units[:,0],-(units*old).sum(1))
    rt.require(np.all(abs(angle)<=law.BAND),"arc")
    present=[i for i,t in enumerate(sim.SECTORS) if t is not None and
             np.max(abs(angle-np.asarray(t)*2*ARC))<=ARC+2.e-5+1.e-12]
    rt.require(present,"no compatible sector")
    used=[]
    def calc(i,v):
        u=(v-x["center"][i])/x["scale"][i]
        rt.require(np.max(np.linalg.norm(u.reshape(2,2),axis=1))<=BHI,"drive coordinate")
        return value(x["matrix"][i],u)
    base=calc(0,mag*old.ravel())
    for i in present:
        q=cells[i-1]
        err=abs(calc(i,drive)-base-flux)
        cap=x["charge"][i]+x["charge"][0]+PAD
        used.append((i,err,cap,err>cap,flux<q[0] or flux>q[1],recorded<q[0] or recorded>q[1]))
    row=dict(sector=present[0],sectors=len(present),poly_error=max(v[1] for v in used),
             actual_allowance=max(v[2] for v in used),poly_miss=any(v[3] for v in used),
             sector_miss=any(v[4] for v in used),gpu_sector_miss=any(v[5] for v in used))
    flags=[]
    for tag,r in all_ranges.items():
        lo,hi,pl,ph=r
        directed=(lo>0) or (hi<0)
        forecast=(pl>.5) or (ph<.5)
        certain=directed and ((lo>0)!=(flux>0) or flux==0)
        miss=(flux<lo) or (flux>hi)
        rt.require(not directed or forecast,"law inconsistent with support")
        flags.append(dict(method=tag,low=lo,high=hi,width=hi-lo,infinite=not np.isfinite([lo,hi]).all(),
                          decided=directed,positive=lo>0,wrong=certain,miss=miss,
                          probability_lower=pl,probability_upper=ph,probability_width=ph-pl,
                          majority=forecast,majority_errors=forecast and ((pl>.5)!=(flux>0)),
                          vacuous=pl<1.e-12 and ph>1-1.e-12,conditional_error_floor=min(pl,1-ph)))
    return row,flags


def tally(items):
    out=dict(n=len(items))
    for k in ("poly_miss","sector_miss","gpu_sector_miss","infinite","decided","positive",
              "wrong","miss","majority","majority_errors","vacuous"):
        out[k]=sum(int(v[k]) for v in items)
    for k in ("probability_lower","probability_upper","probability_width","conditional_error_floor"):
        out[k]=np.mean([v[k] for v in items])
    w=[v["width"] for v in items]
    out.update(width=np.mean(w),median=np.median(w),max_poly_error=max(r["poly_error"] for r in items),
               max_allowance=max(r["actual_allowance"] for r in items))
    return out


def run(root,rk,linear,sectors,out,starts=None):
    prior,raw=law.read_npz(sectors,"sectors")
    # All local predictions, including those for sectors that will not occur, precede access to outcomes.
    assigned={}
    for ix,j in enumerate(prior["jobs"]):
        name=j["name"]
        rt.require(name not in assigned and j["config"]["env"]=="turb","Turb identity")
        members=[]
        for n in range(j["config"]["n"]):
            x={k:v[ix,n] for k,v in raw.items()}
            cells,angle=prediction(x)
            members.append((x,cells,angle))
        assigned[name]=members
    jobs,data,observations=law.check_work(rk,linear)
    rt.require(prior["jobs"]==[j for j in jobs if j["config"]["env"]=="turb"],"work roster")
    parent={j["name"]:i for i,j in enumerate(jobs)}
    original=starts is None
    manager=nullcontext(starts) if original or starts.is_dir() else zipfile.ZipFile(starts)
    details=[]
    all_cells=[]
    summaries=[]
    with manager as folder:
        for name,conf,arr in law.cells(root,original,folder):
            if conf["env"]!="turb":
                continue
            j=parent[name]
            group=assigned.pop(name)
            key=dict(env="turb",grid=conf["scheme"],fit=conf["fit"],job=name)
            rows=[]
            for n,(x,cells,new) in enumerate(group):
                index=dict(key,slot=n)
                np.testing.assert_array_equal(x["initial"],arr["initial"][n])
                np.testing.assert_array_equal(x["initial"],data["initial"][j,n])
                term=data["terminal"][j,n]
                prob,_,_=law.advance(data["components"][j,n],term)
                baseline=np.r_[term[0,:2],prob[0]]
                ranges=dict(global_work=baseline,local_work=new,intersection=combine(new,baseline))
                y=observations[j,n,0]
                raw_delta=arr["next_excess"][0,0,n]
                rt.require(np.isfinite(y+raw_delta),"invalid response")
                diag,flags=test_case(x,arr["after"][n],y,raw_delta,cells,ranges)
                for q in flags:
                    rows.append(dict(index,flux=y,recorded=raw_delta,**diag,**q))
                for k,v in enumerate(cells):
                    all_cells.append(dict(index,sector=k+1,low=v[0],high=v[1],
                                          probability_lower=v[2],probability_upper=v[3],
                                          exhausted=x["exhausted"][k+1],held=x["exhausted"][0]))
            details.extend(rows)
            for tag in ("global_work","local_work","intersection"):
                summaries.append(dict(key,method=tag,**tally([v for v in rows if v["method"]==tag])))
    rt.require(not assigned and len(summaries)==(18 if original else 192),"incomplete work")
    for name,data in (("sector_starts",details),("sector_cases",all_cells),("sector_summary",summaries)):
        rt.write_table(out/(name+".csv"),data)
        print(name,len(data))
    rt.require(not any(r[k] for r in summaries for k in ("poly_miss","sector_miss","gpu_sector_miss",
               "wrong","miss")),"retained sector counterexample")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","rk","linear","sectors","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--starts",type=Path)
    q=cli.parse_args()
    run(q.root,q.rk,q.linear,q.sectors,q.out,q.starts)
