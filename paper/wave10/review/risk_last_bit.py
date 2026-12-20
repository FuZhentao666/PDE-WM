"""Cost of an independent noisy warning of renewal. Fixed binary action, then zero."""
from fractions import Fraction as F
import argparse
import itertools
from pathlib import Path
if __package__:
    from . import risk_last_review as audit
else:
    import risk_last_review as audit

core,need,Z,law=audit.core,audit.need,audit.Z,audit.law


def pair(out,label,lo,hi):
    need(lo<=hi,"order")
    for v,s in ((lo,"lo"),(hi,"hi")):
        n=F(v)*10**12
        k=n//1 if s=="lo" else -((-n)//1)
        out[label+"_"+s]=("-" if k<0 else "")+str(abs(k)//10**12)+"."+str(abs(k)%10**12).zfill(12)


def extrema(x,y,quantity):
    """The diagonal may be a maximum of the smaller-part ratio or the preview value."""
    need(0<x[0]<=x[1] and 0<y[0]<=y[1],"positive weights")
    candidates=[quantity(a,b) for a,b in itertools.product(x,y)]
    for q in (*x,*y):
        if x[0]<=q<=x[1] and y[0]<=q<=y[1]:
            candidates.append(quantity(q,q))
    return min(candidates),max(candidates)


def price(x,y,denominator):
    """x and y are prior-weighted absolute category means. Their signs disagree."""
    need(denominator in range(2,7),"duration law")
    out={"denominator":denominator}
    pair(out,"prior_error",F(1,denominator),F(1,denominator))
    pair(out,"hold_weight",*x)
    pair(out,"renew_weight",*y)
    pair(out,"cost_threshold",*extrema(x,y,lambda a,b:min(a,b)/(a+b)))
    for prob,label in ((F(0),"exact"),(F(1,4),"quarter")):
        pair(out,label,*extrema(x,y,lambda a,b:max(0,min(a,b)-prob*(a+b))))
        out[label+"_error"]=str(min(prob,F(1,denominator)))
    return out


def record(f,j,index,v,age,a):
    audit.check_model(a,v,age+500-a["t"]<=14)
    tag=dict(fit=f,start=j,t=a["t"],id=index,local_path=0 in a["arms"],guard_path=3 in a["arms"])
    outputs=[]
    if a["interval"] is None:
        return [],None,None
    replies=[r for r in a["series"] if "eligible" in r]
    base=replies[0]
    for r in replies:
        need(r["bills"]==base["bills"] and r["prior_error"]==base["prior_error"],"different reference")
    cost=base["bills"][0]
    for k,t in enumerate(base["bills"][1:]):
        cost+=t
        e=base["prior_error"]
        row=dict(tag,through=a["t"]+k)
        pair(row,"D",F(cost-e,Z),F(cost+e,Z))
        outputs.append(row)
    # At this clock the earliest possible replacement is exactly the terminal payment.
    cnt=15-max(age,9)
    need(len(outputs)==500-a["t"]==max(9,age)-age+1,"prefix length")
    renewal=(F(max(q["renewal"][0] for q in replies),Z),F(min(q["renewal"][1] for q in replies),Z))
    holding=[]
    for q in replies:
        value=core.evaluate(q["poly"],v)
        holding.append(((value-q["error"])/Z,(value+q["error"])/Z))
    for w in a["witness"]:
        if not w["trial"] and "lower" in w:
            holding.append((F(w["lower"],Z),F(w["upper"],Z)))
    held=(max(x for x,y in holding),min(y for x,y in holding))
    info=dict(tag,age=age,through=len(outputs),prior_pass=all(F(q["D_hi"])<0 for q in outputs),
              renewal=signed(renewal),hold=signed(held) if cnt>1 else None,
              total=signed(a["interval"]),denominator=cnt)
    pair(info,"renew",*renewal)
    if cnt>1:
        pair(info,"hold",*held)
    else:
        info.update(hold_lo=None,hold_hi=None)
    post=None
    if cnt>1 and signed(renewal)*signed(held)==-1:
        probs=law.condition(a,v,age)
        need(probs["denominator"]==cnt,"hazard")
        mean=(F(probs["renew_mean_lo"],law.S),F(probs["renew_mean_hi"],law.S))
        need(signed(mean)==signed(renewal),"integration")
        x=sorted((cnt-1)*abs(w)/cnt for w in held)
        y=sorted(abs(w)/cnt for w in mean)
        post=dict(tag,positive_if_held=signed(held)>0,**price(x,y,cnt))
    return outputs,info,post


def signed(x):
    need(x[0]<=x[1],"support")
    return int(x[0]>0)-int(x[1]<0)


def review(root,out,pilot=False):
    bank,_=audit.inventory(root,pilot)
    seq,limits,prices=[],[],[]
    for (fit,j),(_,y,raw,table) in sorted(bank.items()):
        for index,a in enumerate(table):
            i=a["t"]-493
            rows,totals,contract=record(fit,j,index,y["future"][i],int(y["age"][i,0]),a)
            seq.extend(rows)
            if totals:
                limits.append(totals)
            if contract:
                prices.append(contract)
    stem="last_pilot_" if pilot else "last_"
    for k,rows in (("history",seq),("clock",limits),("bit",prices)):
        if rows:
            audit.rt.write_table(out/(stem+k+".csv"),rows)
        print(k,len(rows))
    return seq,limits,prices


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    review(args.root,args.out,args.pilot)
