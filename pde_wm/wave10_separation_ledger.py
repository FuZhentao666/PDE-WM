"""Array-only accounting for the distance between two free successors."""
from __future__ import annotations

import numpy as np

FIELDS=("zero","free","paid_field","pulse","before","after","alignment","transport","viscous","effort")
TERMS=("separation","alignment","saving","net","transport","viscous","defect","injection")
EXTRA=("reference","charge","pulse","effort","distance","max_increment","max_defect",
       "sum_abs_defect","cost_error","distance_error","alignment_error","terminal")
FIRST=("first_growth","first_guard","first_stage","first_loss")
COUNTS=("periods_growing","periods_guarded")
FLAGS=("unavailable","numerical","physical","latent","lost")
KEYS=(*TERMS,*EXTRA,*FIRST,*COUNTS,*FLAGS)
H=500
N=16
A=8


def need(test,message):
    if not test:
        raise ValueError(message)


def first(mask,valid):
    """One-based clock, -1 for no observation, -2 if the comparison is unavailable."""
    return np.where(valid,np.where(mask.any(-1),mask.argmax(-1)+1,-1),-2).astype(np.int16)


def validate_shape(x,k=A,n=N,h=H):
    need(set(x)==set(FIELDS), "Missing or extra history column")
    for key,t in x.items():
        need(t.shape==((n,h) if key=="zero" else (k,n,h)) and t.dtype==np.float64,
             "Incorrect shape or precision for "+key)
        if key in ("zero","free","paid_field","pulse","before","after","effort"):
            need((t[np.isfinite(t)]>=0).all(),"Negative energy")
    need((x["viscous"][np.isfinite(x["viscous"])]<=0).all(),"Positive viscous work")


def alarms(m,labels,n=N,h=H):
    out={}
    for name in ("numerical","physical","latent"):
        times=np.asarray([m["rows"][k][name] for k in labels])
        need(times.shape==(len(labels),n) and ((times==-1)|((times>=1)&(times<=h))).all(),"Invalid alarm time")
        out[name]=(times[1:]>0)|(times[:1]>0)
    return out


def compute(x,flags,h=H):
    """Exact algebra, independent of the controller, for the recorded finite-step dynamics."""
    E,Y,X,U,B,D,C,T,V,F=(x[k] for k in FIELDS)
    arms,n,t=X.shape
    validate_shape(x,arms,n,h)
    need(t==h and set(flags)=={"physical","latent","numerical"} and
         all(q.dtype==np.bool_ and q.shape==(arms,n) for q in flags.values()), "Wrong alarm coverage")
    w=np.arange(h,0,-1,dtype=np.float64)
    incoming=np.zeros_like(D)
    incoming[...,1:]=D[...,:-1]
    growth=B-incoming
    residual=growth-T-V
    injection=D-B
    price=X+F
    saving=Y-price
    # Preserve the sequential summation used for the charged total, including near ties.
    paid=np.cumsum(price,axis=-1)
    ref=np.cumsum(E,axis=-1)
    excess=paid-ref
    tol=np.maximum(1.,np.maximum(B,incoming))
    tol=1.e-9*np.maximum(tol,np.maximum(E,Y))
    guard=growth>np.abs(residual)+tol
    has=np.isfinite(excess).all(-1)&(ref[:,-1]>0)&~flags["numerical"]
    available=has & np.isfinite(residual).all(-1)
    for col in x.values():
        available &= np.isfinite(col).all(-1)
    need(np.all(~guard[available]|(T[available]>-V[available])),"Inconsistent guarded growth")
    term=dict(separation=B.sum(-1),alignment=C.sum(-1),saving=saving.sum(-1),
              net=excess[...,-1],transport=(w*T).sum(-1),viscous=(w*V).sum(-1),
              defect=(w*residual).sum(-1),injection=((w-1)*injection).sum(-1))
    cost_error=term["net"]-(term["separation"]+term["alignment"]-term["saving"])
    sum_terms=sum(term[k] for k in ("transport","viscous","defect","injection"))
    distance_error=term["separation"]-sum_terms
    alignment_error=np.abs(Y-E-B-C)
    need((alignment_error[available]<=1.e-11*np.maximum(1.,Y+E+B)[available]).all(),
         "Free-field inner product did not close")
    valid_terms={**term, "reference":np.broadcast_to(ref[:,-1], (arms,n)), "charge":paid[...,-1],
                 "pulse":U.sum(-1),"effort":F.sum(-1),"distance":D.sum(-1),
                 "max_increment":growth.max(-1),"max_defect":np.abs(residual).max(-1),
                 "sum_abs_defect":np.abs(residual).sum(-1),"terminal":D[...,-1],
                 "cost_error":np.abs(cost_error),"distance_error":np.abs(distance_error),
                 "alignment_error":alignment_error.max(-1)}
    out={k:np.where(available,v,np.nan) for k,v in valid_terms.items()}
    out.update(first_growth=first(growth>0,available),first_guard=first(guard,available),
               first_stage=first(price>E,available),first_loss=first(excess>0,available),
               unavailable=~available,lost=available&(term["net"]>0), **flags)
    for k,b in zip(COUNTS,(growth>0,guard),strict=True):
        out[k]=np.where(available,b.sum(-1),-2).astype(np.int16)
    validate(out,arms,n,h)
    return out


def validate(record,a=A,n=N,h=H):
    need(set(record)==set(KEYS), "Unexpected ledger")
    for k,t in record.items():
        dtype=np.bool_ if k in FLAGS else np.int16 if k in FIRST+COUNTS else np.float64
        need(t.dtype==dtype and t.shape==(a,n), "Wrong layout for "+k)
    ok=~record["unavailable"]
    need(not (record["numerical"]&ok).any() and not (record["lost"]&~ok).any(),"Bad availability")
    for k in TERMS+EXTRA:
        t=record[k]
        need(np.isfinite(t[ok]).all() and np.isnan(t[~ok]).all(), "Lost unavailable marks for "+k)
    for k in FIRST+COUNTS:
        v=record[k]
        need((v[~ok]==-2).all() and (((v[ok]>=1)&(v[ok]<=h))|(v[ok]==(-1 if k in FIRST else 0))).all(),
             "Invalid period count or first time for "+k)
    x={k:t[ok] for k,t in record.items()}
    need(np.all(x["reference"]>0) and np.all(x["viscous"]<=0) and
         np.all(x["lost"]==(x["net"]>0)) and np.all(~x["lost"]|(x["first_loss"]>0)),
         "Inconsistent cost sign or alarm")
    for date,count in zip(FIRST[:2],COUNTS,strict=True):
        need(((x[date]>0)==(x[count]>0)).all() and
             (x[count]<=h+1-np.maximum(1,x[date])).all(),"Inconsistent onset count")
    need((x["periods_guarded"]<=x["periods_growing"]).all() and
         ((x["first_guard"]<0)|(x["first_growth"]<=x["first_guard"])).all(),"Non-nested events")
    need(all((x[k]>=0).all() for k in ("charge","pulse","effort","distance","terminal","separation",
                                      "max_defect","sum_abs_defect","cost_error","distance_error","alignment_error")),
         "Negative distance, cost or discrepancy")
    need((x["terminal"]<=x["distance"]).all() and (x["max_defect"]<=x["sum_abs_defect"]).all(),
         "Inconsistent distance or defect")
    scale=np.maximum(1.,x["reference"]+x["charge"]+x["separation"]+abs(x["alignment"])+abs(x["saving"]))
    mass=np.maximum(1.,sum(abs(x[k]) for k in ("transport","viscous","defect","injection"))+x["separation"])
    need((x["cost_error"]<=2.e-11*scale).all() and (x["distance_error"]<=2.e-11*mass).all(),
         "Telescoping error")
    need((x["net"]==x["charge"]-x["reference"]).all() and
         (x["cost_error"]==abs(x["net"]-(x["separation"]+x["alignment"]-x["saving"]))).all() and
         (x["distance_error"]==abs(x["separation"]-sum(x[k] for k in ("transport","viscous","defect","injection")))).all(),
         "Sum inconsistent with stored error")


def validate_parent(record,metrics,labels,n=N,h=H):
    validate(record,len(labels)-1,n,h)
    flags=alarms(metrics,labels,n,h)
    for k,v in flags.items():
        need(np.array_equal(record[k],v),"Changed failure classification")
    rows=metrics["rows"]
    z=np.asarray(rows[labels[0]]["by_horizon"][str(h)]["cost"],float)
    for j,arm in enumerate(labels[1:]):
        source=rows[arm]["by_horizon"][str(h)]
        ok=~record["unavailable"][j]
        need((~ok|(~flags["numerical"][j]&np.isfinite(z)&(z>0))).all(), "Invalid reference")
        for key,v in (("charge",source["cost"]),("reference",z),("saving",source["instant"]),("effort",source["fee"]),
                      ("pulse",np.asarray(source["base"],float)-np.asarray(source["fee"],float))):
            want=np.asarray(v,float)
            need(want.shape==(n,) and np.allclose(want[ok],record[key][j,ok],rtol=2.e-11,atol=1.e-10),
                 "Mismatch of parent "+key)


def bound(x,gamma):
    """An a posteriori application of the fixed-contraction square identity."""
    valid=~x["unavailable"]
    d,b=x["distance"],x["separation"]
    u,e=x["pulse"],x["effort"]
    full=valid & (gamma==1)
    need(np.all(x["saving"][full]>=u[full]+e[full]-1.e-10*np.maximum(1.,u[full]+e[full])),
         "Full margin violated")
    same=valid&(b==0)&(d==0)
    q2=np.divide(b,d,out=np.full_like(b,np.nan),where=valid&(d>0))
    price=np.divide(e,2*u,out=np.full_like(u,np.nan),where=valid&(u>0))
    defined=full&(b<d)&(u>0)
    # For a zero untreated distance at every free successor, the charges compare directly.
    direct=full&(b==0)
    applicable=defined|direct
    factor=np.full_like(b,np.nan)
    factor[direct]=1.
    q,r=q2[defined],price[defined]
    factor[defined]=1.+q/((1.-q)*(1.+2*r*(1.+q)))
    need(np.isfinite(factor[applicable]).all() and
         (x["charge"][applicable]<=(factor[applicable]+1.e-10)*x["reference"][applicable]+1.e-11).all(),
         "Realized price and distance bound failed")
    return dict(coincident=same,ratio=q2,price=price,applicable=applicable,factor=factor,
                useful=applicable&(factor<=2.))


def orders(row,event):
    """Compare two first times without assigning an artificial time to censored paths."""
    x,y=row["first_guard"],row[event]
    key=event.removeprefix("first_")
    return {key+"_"+k:v for k,v in dict(earlier=(y>0)&(x>0)&(y<x),same=(y>0)&(x==y),
                    later=(y>0)&(x>0)&(y>x),alone=(y>0)&(x<0),guard_only=(x>0)&(y<0),
                    neither=(x==-1)&(y==-1)).items()}


def events(x,gamma):
    valid=~x["unavailable"]
    cut=x["first_guard"]
    outcome=x["lost"]
    y=bound(x,gamma)
    flags={k:x[k] for k in FLAGS}
    flags.update(alarm=x["numerical"]|x["physical"]|x["latent"],
                 growth=x["first_growth"]>0,guard=cut>0,
                 ever_stage=x["first_stage"]>0,ever_loss=x["first_loss"]>0,
                 lost_no_guard=outcome&(cut<0),lost_before_guard=outcome&(cut>0)&(x["first_loss"]<cut),
                 lost_no_growth=outcome&(x["first_growth"]<0),
                 aggregate_contracts=valid&(x["distance"]>x["separation"]),
                 **orders(x,"first_loss"),**orders(x,"first_stage"))
    for name in ("coincident","applicable","useful"):
        flags[name]=y[name]
    for event in ("first_loss","first_stage"):
        need((sum(mask.astype(int) for mask in orders(x,event).values())==valid.astype(int)).all(),
             "Failed to partition the timings")
    return flags
