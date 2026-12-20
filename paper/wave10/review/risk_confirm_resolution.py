"""Paired numerical sensitivity on the registered controls, pulse labels and first jumps."""
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
import argparse
import json
import zipfile

import numpy as np
if __package__:
    from . import risk_tables as rt, risk_start_audit as audit, risk_block_audit as blocks
    from . import risk_confirm_control as ctl
else:
    import risk_tables as rt, risk_start_audit as audit, risk_block_audit as blocks
    import risk_confirm_control as ctl

GRIDS={"low":"checked","wide":"wide","fine":"fine"}
CHANGES={"turb":"weaker","jets":"phase_hold"}
NA=np.nan


def rates(fields,w):
    """Per-fit averages and paired block intervals. The last axis covers the assigned starts."""
    out={}
    for k,x in fields.items():
        rt.require(x.ndim==2 and x.shape[0]==w.shape[1],"block axis")
        z=np.mean(x,axis=1)
        out[k],out[k+"_lo"],out[k+"_hi"]=rt.interval(z,w)
    return out


def ratio(above,total,w):
    rt.require(np.all((above>=0)&(above<=total)),"exceeds denominator")
    k=np.column_stack((above.sum(1),total.sum(1)))
    draws=w@k
    val=above.sum()/total.sum() if total.any() else NA
    lo,hi=np.quantile(draws[:,0]/draws[:,1],(.025,.975)) if (draws[:,1]>0).all() else (NA,NA)
    return dict(rate=val,lo=lo,hi=hi,empty_draws=int((draws[:,1]==0).sum()))


def grid_panel(x,width=4):
    e={k:x[k][:,:width] for k in ("valid","gain","cost","zero","alarm","negative",
                                 "invalid_numerator","invalid_reference","nonzero")}
    e["gap"]=e["cost"]-e["zero"]
    first=x["first_invalid"][None,:width]
    for k in ("accepted","net","valid_branch","S1","local_base","proposed"):
        z=x[k]
        if k in ("valid_branch","net","S1"):
            z=z[:,-1]
        e[k]=z[:2,:width]
    e["usable"]=e["valid_branch"]&((first<0)|(first>np.array([20,50])[:,None]))
    return e


def stack(xs):
    return {k:np.stack([x[k] for x in xs]) for k in xs[0]}


def changes(a,b):
    """A change of loss indicator, a change of the three-way sign and a strict reversal differ at ties."""
    rt.require(a.shape==b.shape,"pair shape")
    good=np.isfinite(a)&np.isfinite(b)
    return dict(n=good.size,invalid=(~good).sum(),negative_one=(good&(a<0)).sum(),
                negative_two=(good&(b<0)).sum(),loss_flip=(good&((a<0)!=(b<0))).sum(),
                sign_flip=(good&(np.sign(a)!=np.sign(b))).sum(),opposite=(good&(np.sign(a)*np.sign(b)<0)).sum(),
                tie_one=(good&(a==0)).sum(),tie_two=(good&(b==0)).sum())


def shift_values(base,other,k):
    a,b=(z[k][:,-1] for z in (base,other))
    ok=base["valid"][:,-1]&other["valid"][:,-1]
    return np.where(ok,b-a,NA)


def grid_view(env,data,w):
    alt=CHANGES[env]
    details=[]
    outcomes=[]
    signs=[]
    pulses=[]
    costs={}
    for label,panel in data.items():
        a,b=panel["base"],panel[alt]
        gain,gap=(shift_values(a,b,k) for k in ("gain","gap"))
        costs[label]=dict(gain_change=gain,gap_change=gap)
        for name,z in panel.items():
            g=z["gain"][:,-1]
            costs[label][name]=g
            for j in range(len(g)):
                for i in range(g.shape[1]):
                    row=dict(env=env,fit=j,slot=i,grid=label,condition=name)
                    row.update({k:z[k][j,-1,i] for k in ("gain","gap","cost","zero","valid","alarm",
                                                         "negative","nonzero","invalid_numerator","invalid_reference")})
                    details.append(row)
        for t,h in enumerate(rt.ENDS):
            s={k:np.where(z["valid"][:,t],z["gain"][:,t],NA) for k,z in panel.items()}
            g0,g1=s["base"],s[alt]
            d=g1-g0
            e=[np.where(z["valid"][:,t],z["gap"][:,t],NA) for z in (a,b)]
            raw=e[1]-e[0]
            cols=dict(base=g0,changed=g1,gain_shift=d,base_gap=e[0],changed_gap=e[1],gap_shift=raw)
            ok=np.isfinite(d)
            first_to_gain=ok&(g0<0)&(g1>0)
            first_to_loss=ok&(g0>0)&(g1<0)
            block_win=(g1.mean(1)>0)&(g0.mean(1)<0)&(d.mean(1)>5) if env=="turb" else (
                (g1.mean(1)<0)&(g0.mean(1)>0)&(d.mean(1)<-10))
            row=dict(env=env,grid=label,condition=alt,h=h,blocks=len(d),n=d.size,invalid=(~ok).sum(),
                     losses0=(g0<0).sum(),losses1=(g1<0).sum(),alarm0=a["alarm"][:,t].sum(),
                     alarm1=b["alarm"][:,t].sum(),to_gain=first_to_gain.sum(),to_loss=first_to_loss.sum(),
                     lift=(d>0).sum(),drop=(d<0).sum(),zero=(d==0).sum(),
                     fee_lift=(raw>0).sum(),fee_drop=(raw<0).sum(),
                     raw_relative_disagree=(ok&(np.sign(raw)!=-np.sign(d))).sum(),
                     complete=ok.all(1).sum(),block_pass=block_win.sum() if h==500 else NA,**rates(cols,w))
            outcomes.append(row)
    rt.require(set(data)==set(GRIDS),"missing grid")
    for g,l in combinations(GRIDS,2):
        for k,a in costs[g].items():
            b=costs[l][k]
            d=dict(env=env,first=g,second=l,outcome=k)
            u=dict(change=b-a,absolute=np.abs(b-a))
            signs.append(dict(d,**changes(a,b),**rates(u,w)))
        for axis in ("base",alt):
            a,b=data[g][axis],data[l][axis]
            for t,date in enumerate((20,50)):
                v1,v2=[np.where(z["usable"][:,t],z["net"][:,t],NA) for z in (a,b)]
                av,bv=[z["accepted"][:,t] for z in (a,b)]
                ok=np.isfinite(v1)&np.isfinite(v2)
                same=av&bv&ok
                diff=a["proposed"][:,t]-b["proposed"][:,t]
                k=dict(env=env,first=g,second=l,condition=axis,period=date)
                values=dict(pulse_shift=v2-v1,abs_shift=abs(v2-v1),
                            local_shift=b["S1"][:,t]-a["S1"][:,t],
                            action_change=np.linalg.norm(diff,axis=-1))
                pulses.append(dict(k,**changes(-v1,-v2),decision_flip=((av!=bv)&ok).sum(),
                                   cleared_both=same.sum(),costlier_first=(same&(v1>0)).sum(),
                                   costlier_second=(same&(v2>0)).sum(),
                                   costlier_flip=(same&((v1>0)!=(v2>0))).sum(),**rates(values,w)))
    return dict(grid_starts=details,grid_outcomes=outcomes,grid_signs=signs,grid_pulses=pulses)

def switch_panel(x,n):
    select=("certificate","unknown","outside","wrong","direction","valid","prior_valid","alarm",
            "upper","lower","observed","proxy","mean","switch")
    return {k:x[k][:n] for k in select}|{k:x[k][...,:n] for k in ("future_valid","next_excess")}


def switch_view(env,panels,w):
    instant=[]
    retention=[]
    matched=[]
    for label,x in panels.items():
        pre=x["prior_valid"]
        ok=x["valid"]
        cert=x["certificate"]
        s=x["direction"]
        u=x["observed"]
        rt.require(np.array_equal(cert,pre&(s!=0)),"selection")
        n=cert.size
        key=dict(env=env,grid=label,n=n,blocks=len(cert),certified=cert.sum())
        width=np.where(pre,x["upper"]-x["lower"],NA)
        fields=dict(width=width,coverage=cert,mean_error=np.where(ok,np.abs(x["mean"]-u),NA),
                    proxy_error=np.where(ok,np.abs(x["proxy"]-u),NA))
        instant.append(dict(key,unknown=x["unknown"].sum(),invalid=(~ok).sum(),pre_invalid=(~pre).sum(),
                      wrong=x["wrong"].sum(),outside=x["outside"].sum(),alarm=x["alarm"].sum(),
                      positive=(cert&(s>0)).sum(),undecided=(pre&~cert).sum(),**rates(fields,w)))
        for j,h in enumerate(audit.HS):
            for i,scale in enumerate((1.,.5)):
                good=x["future_valid"][:,j,i]
                delta=x["next_excess"][:,j,i]
                keep=cert&good&(s*delta>0)
                missing=cert&~good
                other=cert&good&~keep
                rt.require(keep.sum()+missing.sum()+other.sum()==cert.sum(),"retention accounting")
                retention.append(dict(key,h=h,scale=scale,match=keep.sum(),wrong=other.sum(),missing=missing.sum(),
                                      tie=(other&(delta==0)).sum(),invalid=(~good).sum(),**ratio(keep,cert,w),
                                      **rates(dict(unconditional=keep),w)))
    a,b=panels["low16"],panels["fine"]
    z=a["certificate"]&b["certificate"]
    d=a["direction"]!=b["direction"]
    rt.require(np.array_equal(a["switch"],b["switch"]),"switch schedule")
    common=dict(env=env,n=z.size,both=z.sum(),low_only=(a["certificate"]&~z).sum(),
                fine_only=(b["certificate"]&~z).sum(),prior_opposite=(z&d).sum())
    for j,h in enumerate(audit.HS):
        for i,scale in enumerate((1.,.5)):
            raw=[np.where(q["future_valid"][:,j,i],q["next_excess"][:,j,i],NA) for q in (a,b)]
            l,r=raw
            ok=np.isfinite(l)&np.isfinite(r)
            accepted=z&ok&~d
            sign=a["direction"]
            matched.append(dict(common,h=h,scale=scale,usable=accepted.sum(),invalid=(~ok).sum(),
                                effect_flip=(ok&(np.sign(l)!=np.sign(r))).sum(),
                                cert_effect_flip=(accepted&(np.sign(l)!=np.sign(r))).sum(),
                                both_match=(accepted&(sign*l>0)&(sign*r>0)).sum(),
                                both_wrong=(accepted&(sign*l<=0)&(sign*r<=0)).sum(),
                                **rates(dict(drift=r-l,absolute=np.abs(r-l)),w)))
    return dict(jump_instant=instant,jump_retention=retention,jump_matched=matched)


def collect(rows,folder,pairs,env):
    data=blocks.blocks(rows)
    parts={g:{k:[] for k in ("base",CHANGES[env])} for g in GRIDS}
    jumps={g:[] for g in ("low","low16","fine")}
    for j in range(blocks.N):
        reference=pairs[env+"_"+str(j)]
        for g,tag in GRIDS.items():
            for k,bucket in parts[g].items():
                x=audit.archive(folder,data[env,j,tag,k])
                val=grid_panel(x)
                for field in ("gain","gap","valid","alarm"):
                    audit.compare_array(val[field][-1],reference[tag][k][field])
                bucket.append(val)
        for g,n in (("low",256),("fine",16)):
            tag="jump_"+g
            x=audit.archive(folder,data[env,j,tag,"base"])
            rt.require(x["direction"].shape==(n,),"jump assignment")
            for key,val in reference[tag].items():
                k="next_excess" if key=="effect" else key
                audit.compare_array(x[k][...,:16],val)
            jumps[g].append(switch_panel(x,n))
            if g=="low":
                jumps["low16"].append(switch_panel(x,16))
    return {g:{k:stack(v) for k,v in q.items()} for g,q in parts.items()},{g:stack(z) for g,z in jumps.items()}


def run(root,source,out):
    rows,_=blocks.load(root)
    pairs=json.loads((root/"confirmation"/"pairs.json").read_bytes())
    manager=nullcontext(source) if source.is_dir() else zipfile.ZipFile(source)
    tables={}
    with manager as folder:
        for env in rt.ENV:
            grid,jump=collect(rows,folder,pairs,env)
            w=ctl.weights(env)
            for key,items in (grid_view(env,grid,w)|switch_view(env,jump,w)).items():
                tables.setdefault(key,[]).extend(items)
    for name,items in tables.items():
        rt.write_table(out/(name+".csv"),items)
        print(name,len(items))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("starts",type=Path)
    cli.add_argument("out",type=Path)
    q=cli.parse_args()
    run(q.root,q.starts,q.out)
