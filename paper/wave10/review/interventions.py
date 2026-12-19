"""Recalculate matched intervention effects from anonymized per-start outcomes with NumPy."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

STUDIES=("veto","margin")
TASKS=("jets","turb")
SOLVERS=("low","wide","fine")
PROPOSALS=("contrast","oracle","state","direct","fir")
VETO=tuple(p+s for p in PROPOSALS for s in ("","_veto"))
WITHDRAW=("contrast_veto","oracle_veto")
MARGINS={"local":0.,"half":.5,"full":1.,"continuation":1.}
GRID=tuple(p+"_"+m for p in PROPOSALS[:2] for m in MARGINS)
N={"veto":64,"margin":16}
ARMS={"veto":("zero",*VETO,*(p+"_"+str(k) for p in WITHDRAW for k in (50,250))),
      "margin":("zero",*GRID)}
HORIZONS={"veto":(20,50,100,200,250,500),"margin":(20,50,100,200,500)}
ALARMS=("numerical","physical","latent")
KEY=("study","table","env","scheme","horizon","arm","other","metric")
FIELDS=(*KEY,"mean","ci_low","ci_high")
WORK=("external","control","viscous","residual","absolute_residual")
WINDOW=("next","two","drop","min_one","min_next","min_two","worse_one","worse_next","worse_two",
        "first_gap","second_gap","shift","sum_abs","max_abs","residual","roundoff")
CROSSING=("valid","first","crossings","incoming","untreated","free","paid","positive","new","inherited")


def require(test,message):
    if not test:
        raise ValueError(message)


def layout(study,arm):
    """Each arm has its own data fields. Both 'path' and 'window' have a prefix axis."""
    require(arm in ARMS[study],"Unassigned arm")
    if study=="veto":
        data={"time":ALARMS,"path":("cost","fee")}
        if arm in VETO:
            data["path"]+=("immediate","accepted")
            data["time"]+=("first_worse","first_trial_invalid")
            data["order"]=CROSSING
            if arm in VETO[:4]:
                data["order"]+=("external","viscous","defect")
        if arm in ("zero",*VETO[:4]):
            data["work"]=WORK
    else:
        data={"time":ALARMS,"path":("cost",)}
        if arm!="zero":
            data["path"]+=("fee","instant","base","slack","nonzero","amplitude",
                           "count0","count1","count2","count3","count4")
            if arm.endswith(("_full","_continuation")):
                data["path"]+=("changed","regret","improvement")
                data["time"]+=("next_bad",)
                data["window"]=WINDOW
    if arm=="zero":
        data["time"]+=("initial",)
    return data


def schema():
    for s in STUDIES:
        for task in TASKS:
            for arm in ARMS[s]:
                for part,cols in layout(s,arm).items():
                    prefix=(len(HORIZONS[s]),) if part in ("path","window") else ()
                    yield "_".join((s,task,arm,part)),(32,3,*prefix,N[s],len(cols))


def unpack(arrays,s,task,arm):
    out={}
    for part,cols in layout(s,arm).items():
        block=arrays["_".join((s,task,arm,part))]
        out[part]={key:block[...,i] for i,key in enumerate(cols)}
    return out


def relative(value,zero):
    with np.errstate(invalid="ignore",divide="ignore",over="ignore"):
        return np.where((zero>0)&np.isfinite(zero),value/zero*100.,np.nan)


def tick(t):
    require(np.isin(t,np.r_[-1,1:501]).all(),"Invalid alarm time")
    return t[...,None,:] if t.ndim==3 else t


def through(t,ends):
    t=tick(t)
    return (t>0)&(t<=np.array(ends)[None,None,:,None])


def pulse_check(w,p,ok,z,h,arm):
    """Rebuild the two-period events from costs, signed differences and extrema."""
    x=p["cost"]
    s=p["instant"]
    require(all(np.array_equal(np.isfinite(v),ok) for v in w.values()),"Wrong window availability")
    q=w["two"]
    tol=2.e-11*np.maximum.reduce([np.ones_like(x),z,x,s,np.abs(w["next"]),np.abs(w["drop"])])
    check=lambda a,b:np.all((np.abs(a-b)<=tol)[ok])
    require(check(s+w["next"],q) and check(z-x-q-w["drop"],w["residual"]) and
            check(w["first_gap"]+w["second_gap"]+w["shift"]+w["roundoff"],w["residual"]) and
            check(w["roundoff"],0.),"Unbalanced two-period charges")
    require(np.all(((w["max_abs"]>=0)&(w["sum_abs"]>=w["max_abs"])&
                   (w["sum_abs"]+tol>=np.abs(w["shift"])+np.abs(w["first_gap"])+np.abs(w["second_gap"]))&
                   (np.abs(w["first_gap"])<=w["max_abs"])&(np.abs(w["second_gap"])<=w["max_abs"])&
                   (w["sum_abs"]<=(h+1)*w["max_abs"]+tol))[ok]),"Incorrect roundoff audit")
    for name,value,length in (("one",s,h),("two",q,h),("next",w["next"],h-1)):
        count=w["worse_"+name]
        smallest=w["min_"+name]
        require(np.all(((count==np.floor(count))&(count>=0)&(count<=length)&
                        ((count==0)==(smallest>=0))&(smallest*length<=value+tol))[ok]),
                "Invalid comparison minimum")
    require(np.all(w["min_one"][ok]>=0) and
            (not arm.endswith("_continuation") or np.all(w["min_two"][ok]>=0)),"Dominated pulse")
    event=ok&(s>0)&(q>0)&(w["min_one"]>=0)&(w["min_two"]>=0)&(x>z)
    guard=w["sum_abs"]+1.e-9*np.maximum(1.,np.maximum(x,z))
    events=dict(joint=event,pointwise=event&(w["min_next"]>=0),guarded=event&(q>guard)&(x-z>guard))
    fields=dict(**w,saving=np.where(ok,z-x,np.nan),instant=np.where(ok,s,np.nan))
    for k in ("saving","instant","next","two","drop","residual"):
        fields[k+"_pp"]=relative(fields[k],z)
    for k in ("two","next"):
        fields["any_"+k]=np.where(ok,w["min_"+k]<0,np.nan)
    per_block={k:t.mean(-1) for k,t in fields.items()}
    shared={}
    missing=~ok.all(axis=1)
    for k,v in dict(**events,missing=~ok).items():
        per_block[k]=v.mean(-1)
        per_block[k+"_count"]=v.sum(-1)
        same=v.all(axis=1) if k!="missing" else missing
        shared[k]=same.mean(-1)
        shared[k+"_count"]=same.sum(-1)
        if k!="missing":
            shared[k+"_majority"]=(~missing.any(-1))&(same.sum(-1)>8)
            shared[k+"_different"]=(~missing&v.any(axis=1)&~same).mean(-1)
    for k in ("max_abs","sum_abs","roundoff","residual"):
        per_block["largest_"+k]=np.abs(w[k]).max(-1)
    return per_block,shared


def check_paths(s,arm,rows):
    p,t=rows[arm]["path"],rows[arm]["time"]
    h=HORIZONS[s]
    end=np.asarray(h)[None,None,:,None]
    flags=[through(t[a],h) for a in ALARMS]
    raw=p["cost"]
    fee=p.get("fee",np.zeros_like(raw))
    require(np.all(~np.isfinite(raw)|((raw>=0)&(raw+1.e-10>=fee)&(fee>=0))),"Invalid field or effort cost")
    require(np.all(np.isfinite(raw)|flags[0]),"Unreported invalid cost")
    require(not (np.diff(raw,axis=2)<-1.e-10).any(),"Decreasing cumulative charge")
    z=rows["zero"]["path"]["cost"]
    if s=="margin":
        z=np.where(through(rows["zero"]["time"]["numerical"],h),np.nan,z)
    adjusted=np.where(flags[0],np.nan,raw)
    gain=relative(z-adjusted,z)
    valid=np.isfinite(gain)
    if arm=="zero":
        require((fee==0).all() and (t["latent"]==-1).all(),"Untreated controller")
    failed=np.logical_or.reduce(flags)|~valid
    if s=="margin":
        failed|=through(rows["zero"]["time"]["physical"],h)
    ordered=np.sort(gain,axis=-1)
    ranks=np.arange(N[s])
    weights=np.maximum(0,np.minimum(10,N[s]-10*ranks))/N[s]
    cvar=(ordered*weights).sum(-1)
    shared={"gain":gain.mean(-1),"adverse":((gain<0)|~valid).mean(-1),
            "cvar10":cvar,"failure":failed.mean(-1),"invalid":(~valid).mean(-1),
            "cost":(raw if s=="veto" else adjusted).mean(-1)}
    for key,v in zip(ALARMS,flags):
        shared[key]=v.mean(-1)
    result=dict(policy=shared,gain=gain,valid=valid,paid=raw,fee=fee,zero=z)
    if arm not in (*VETO,*GRID):
        return result

    if s=="veto":
        rejected=through(t["first_trial_invalid"],h)
        worse=through(t["first_worse"],h)
        inst=np.where(rejected,np.nan,p["immediate"])
        count=p["accepted"]
        require(((count>=0)&(count<=end)&(count==np.floor(count))).all() and
                np.all(np.diff(count,axis=2)>=0),"Bad action counts")
        if arm.endswith("_veto"):
            require(np.array_equal(worse,rejected) and (inst[~rejected]>=0).all() and
                    np.array_equal(inst[~rejected]>0,count[~rejected]>0),"Veto increased local cost")
        else:
            require((count==end).all(),"Missing ordinary action")
        valid=valid&np.isfinite(inst)
        sign=valid&(inst>0)&(gain<0)
        strict=sign&~worse
        stage=dict(strict=strict.mean(-1),accepted=(count/end).mean(-1),
                   trial_invalid=rejected.mean(-1),never_worse=(~worse).mean(-1))
    else:
        gamma=MARGINS[arm.split("_")[-1]]
        inst=np.where(valid,p["instant"],np.nan)
        slack=p["slack"]
        base=p["base"]
        require((base[valid]>=0).all() and (slack[valid]>=-1.e-12).all() and
                np.allclose(slack[valid],(inst-gamma*base)[valid],rtol=1.e-10,atol=2.e-11),
                "Failed cumulative margin check")
        choices=np.stack([p[f"count{i}"] for i in range(5)])
        require(np.all(choices==np.floor(choices)) and (choices>=0).all() and
                np.all(choices.sum(0)==end) and np.all(np.diff(choices,axis=3)>=0),
                "Fraction counts do not partition decisions")
        require(np.array_equal(np.einsum("i,i...->...",np.arange(5)/4.,choices),p["amplitude"]),
                "Inconsistent average amplitude")
        strict=sign=valid&(inst>0)&(gain<0)
        stage=dict(slack_pp=np.where(valid,relative(slack,z),np.nan).mean(-1),
                   base_pp=np.where(valid,relative(base,z),np.nan).mean(-1),
                   nonzero=np.where(valid,p["nonzero"]/end,np.nan).mean(-1),
                   amplitude=np.where(valid,p["amplitude"]/end,np.nan).mean(-1))
        if "next_bad" in t:
            ok=valid&~through(t["next_bad"],[u-1 for u in h])
            result["windows"],result["window_joint"]=pulse_check(rows[arm]["window"],p,ok,z,end,arm)
            changed,regret,improvement=(np.where(ok,p[key],np.nan)
                                       for key in ("changed","regret","improvement"))
            require((changed[ok]>=0).all() and (changed[ok]<=np.broadcast_to(end-1,raw.shape)[ok]).all()
                    and (regret[ok]>=0).all() and (improvement[ok]>=0).all(),"Invalid comparison of continuations")
            result["future"]=dict(disagreement=(changed/(end-1)).mean(-1),
                regret_pp=relative(regret,z).mean(-1),improvement_pp=relative(improvement,z).mean(-1),
                missing=(~ok).mean(-1))
    local=relative(inst,z)
    stage.update(reversal=sign.mean(-1),valid=valid.mean(-1),continuation_pp=(gain-local).mean(-1))
    stage["immediate_pp" if s=="veto" else "instant_pp"]=local.mean(-1)
    result.update(stage=stage,strict=strict,sign=sign,eligible=valid,immediate=inst)
    return result


def agreement(s,a):
    ok=a["eligible"].all(axis=1)
    strict=a["strict"].all(axis=1)
    rev=a["sign"].all(axis=1)
    out=dict(valid_all=ok.sum(-1),missing=(~ok).sum(-1),strict_count=strict.sum(-1),
             majority=(ok.all(-1)&(strict.sum(-1)>N[s]//2)).astype(int))
    if s=="margin":
        out["reversal"]=strict.mean(-1)
    else:
        out.update(reversals=rev.sum(-1),strict_rate=strict.mean(-1),reversal_rate=rev.mean(-1))
    return out


def first_loss(a,w):
    """A clean reversal must have a witness distinct from the cumulative sign change."""
    hit=w["first"]>0
    require(np.isin(w["first"],np.r_[-1,1:501]).all() and np.isin(w["valid"],(0.,1.)).all(),
            "Bad witness label")
    ok=a["eligible"][:,:,-1]
    event=a["strict"][:,:,-1]
    require((w["valid"][ok]==1).all() and (w["valid"][hit]==1).all(),"Unpaired witness")
    pre,free,paid,untreated=(w[k] for k in ("incoming","free","paid","untreated"))
    require(all(np.array_equal(np.isfinite(x),hit) for x in (pre,free,paid,untreated)),
            "Missing or invented first loss")
    require((paid[hit]>untreated[hit]).all() and (pre[event]>=0).all() and
            (free[event]>=paid[event]).all() and (w["first"][event]>1).all() and
            (w["crossings"][event]>=1).all(),"Missing first energy crossing")
    z=a["zero"][:,:,-1]
    parts=[w[k] for k in ("positive","new","inherited")]
    gap=z-a["paid"][:,:,-1]-a["immediate"][:,:,-1]
    require((parts[0][ok]>=0).all() and (parts[1][ok]<=0).all() and (parts[2][ok]<=0).all() and
            np.allclose(sum(parts)[ok],gap[ok],rtol=1.e-8,atol=1.e-8),"Broken continuation split")
    clear=event&((paid-untreated)>1.e-9*np.maximum(1.,np.maximum(free,untreated)))
    data=dict(clear=clear.mean(-1),strict=event.mean(-1),higher=(ok&hit).mean(-1),
              ever_cross=(ok&(w["crossings"]>0)).mean(-1))
    for key in ("positive","new","inherited"):
        data[key+"_pp"]=np.where(ok,relative(w[key],z),np.nan).mean(-1)
    result={"order":data}
    if "external" in w:
        ext,vis,err=(w[k] for k in ("external","viscous","defect"))
        require(np.allclose((pre+ext+vis+err)[hit],(untreated-free)[hit],atol=1.e-9,rtol=1.e-9),
                "Energy change during free step is inconsistent")
        result["witness"]=dict(external_negative=(event&(ext<0)).mean(-1),
                               viscous_negative=(event&(vis<0)).mean(-1),
                               both_negative=(event&(ext<0)&(vis<0)).mean(-1))
    return result


def work(a,terms,zero,init):
    fee,paid,gain,z=(a[k][:,:,-1] for k in ("fee","paid","gain","zero"))
    finite=np.isfinite(paid)
    total=sum(terms[k] for k in WORK[:-1])+500*init+fee
    require(np.allclose(total[finite],paid[finite],rtol=2.e-9,atol=2.e-9) and
            ((terms["absolute_residual"]+1.e-10>=abs(terms["residual"]))[finite]).all(),
            "Energy and charges do not reproduce total cost")
    ok=np.isfinite(gain)
    pieces={k:zero[k]-terms[k] for k in WORK[:-1]}
    pieces["effort"]=-fee
    require(np.allclose(relative(sum(pieces.values()),z)[ok],gain[ok],rtol=1.e-7,atol=1.e-6),
            "Unexplained difference in energy or effort")
    return {k+"_pp":np.where(ok,relative(x,z),np.nan).mean(-1) for k,x in pieces.items()}


def withdrawal(arms,policy):
    h=HORIZONS["veto"]
    full=arms[policy]
    denominator=full["zero"][:,:,-1]
    path=[arms["zero"]["gain"][:,:,-1]]
    instant=[np.zeros_like(path[0])]
    for stop in (50,250,500):
        trial=arms[policy+"_"+str(stop)] if stop<500 else full
        j=h.index(stop)
        for k in ("fee","paid"):
            require(np.array_equal(trial[k][:,:,:j+1],full[k][:,:,:j+1],equal_nan=True),
                    "Copied prefix differs")
        path.append(trial["gain"][:,:,-1])
        instant.append(relative(full["immediate"][:,:,j],denominator))
    out={}
    for i,part in enumerate(("prefix","middle","late")):
        x=path[i+1]-path[i]
        y=instant[i+1]-instant[i]
        out[part]=x.mean(-1)
        out[part+"_immediate"]=y.mean(-1)
        out[part+"_continuation"]=(x-y).mean(-1)
        out[part+"_opposed"]=((x<0)&(y>0)).mean(-1)
    return out


def compare_pairs(s):
    if s=="veto":
        yield from ((p+"_veto",p) for p in PROPOSALS)
        for arm in WITHDRAW:
            yield arm,arm+"_50"
            yield arm,arm+"_250"
            yield arm+"_250",arm+"_50"
        for suffix in ("","_veto"):
            for p in PROPOSALS[1:]:
                yield "contrast"+suffix,p+suffix
    else:
        for p in PROPOSALS[:2]:
            for i,k in enumerate(MARGINS):
                for j in list(MARGINS)[:i]:
                    yield p+"_"+k,p+"_"+j
        for k in MARGINS:
            yield "contrast_"+k,"oracle_"+k


def results(arrays):
    # All quantities computed from fields and charges, with one contribution per independent block.
    require(set(arrays)==dict(schema()).keys(),"Missing or unexpected data")
    for name,shape in schema():
        v=arrays[name]
        require(v.shape==shape and v.dtype.str=="<f8" and not np.isinf(v).any(),"Invalid "+name)
    out={}
    for task in TASKS:
        starts=None
        for s in STUDIES:
            data={k:unpack(arrays,s,task,k) for k in ARMS[s]}
            initial=data["zero"]["time"]["initial"]
            require(np.isfinite(initial).all() and (initial>=0).all(),"Invalid initial energy")
            if starts is not None:
                require(np.allclose(initial,starts[:,:,:N[s]],rtol=5.e-12,atol=5.e-12),
                        "Margin panel starts differ from the parent positions")
            starts=initial
            arms={k:check_paths(s,k,data) for k in data}

            def emit(table,arm,values,other=""):
                for metric,x in values.items():
                    for j,scheme in enumerate(("",) if table in ("agreement","window_joint") else SOLVERS):
                        v=x if scheme=="" else x[:,j]
                        if v.ndim==1:
                            v=v[:,None]
                        hs=HORIZONS[s] if v.shape[1]!=1 else (500,)
                        require(v.shape==(32,len(hs)),"Wrong replication axes")
                        for i,h in enumerate(hs):
                            key=(s,table,task,scheme,str(h),arm,other,metric)
                            require(key not in out,"Repeated statistic")
                            out[key]=v[:,i]

            for k,a in arms.items():
                for table in ("policy","stage","future","windows","window_joint"):
                    if table in a:
                        emit(table,k,a[table])
                if "strict" in a:
                    emit("agreement",k,agreement(s,a))
                if "order" in data[k]:
                    for name,entries in first_loss(a,data[k]["order"]).items():
                        emit(name,k,entries)
                if "work" in data[k]:
                    emit("work",k,work(a,data[k]["work"],data["zero"]["work"],initial))
                if k in WITHDRAW:
                    emit("withdrawal",k,withdrawal(arms,k))
            if s=="margin":
                for proposal in PROPOSALS[:2]:
                    left,right=proposal+"_continuation",proposal+"_full"
                    diffs={k:arms[left]["windows"][k]-arms[right]["windows"][k] for k in
                           ("joint","pointwise","guarded","saving_pp","instant_pp","two_pp","drop_pp","any_two","any_next")}
                    bad=np.logical_or.reduce([through(data[k]["time"]["next_bad"],[h-1 for h in HORIZONS[s]])|
                                             ~arms[k]["valid"] for k in (left,right)])
                    emit("window_pair",left,dict(**diffs,missing=bad.mean(-1)),right)
            for left,right in compare_pairs(s):
                a,b=(arms[k]["gain"] for k in (left,right))
                emit("paired",left,dict(gain_pp=(a-b).mean(-1)),right)
    return out


def estimates(blocks):
    """Resample the same 32 positions in every table, including every matched solver."""
    rng=np.random.Generator(np.random.PCG64(20261217))
    idx=rng.integers(0,32,size=(20000,32))
    weights=np.stack([(idx==i).sum(-1) for i in range(32)],axis=1)/32.
    keys=sorted(blocks)
    m=np.stack([blocks[k] for k in keys]).astype(float)
    require(m.shape==(len(keys),32),"Each row must have one value per block")
    valid=np.all(np.isfinite(m),axis=1)
    means=m.mean(-1)
    ci=np.full((len(keys),2),np.nan)
    # Compute common columns once. Each quantile includes every assigned block.
    unique,inverse=np.unique(m[valid],axis=0,return_inverse=True)
    values=np.empty((len(unique),2))
    for i in range(0,len(unique),48):
        sample=np.einsum("ab,cb->ca",weights,unique[i:i+48],optimize=False)
        values[i:i+48]=np.quantile(sample,[.025,.975],axis=1).T
    ci[valid]=values[inverse.reshape(-1)]
    return {k:(float(means[i]),*map(float,ci[i])) if valid[i] else (None,)*3 for i,k in enumerate(keys)}


def dump(path,table):
    with path.open("x",newline="",encoding="ascii") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(FIELDS)
        for key in sorted(table):
            w.writerow((*key,*table[key]))


def check(expected,table):
    with expected.open(encoding="ascii",newline="") as f:
        rows=csv.reader(f)
        require(tuple(next(rows))==FIELDS,"Unexpected table header")
        used=set()
        for row in rows:
            key=tuple(row[:len(KEY)])
            require(key in table and key not in used and len(row)==len(FIELDS),"Unexpected comparison")
            used.add(key)
            for x,y in zip(table[key],row[len(KEY):]):
                require((x is None and y=="") or (x is not None and y!="" and
                        abs(x-float(y))<=2.e-10+2.e-9*abs(x)),"Check "+" ".join(key))
        require(used==set(table),"Missing comparison")


def main(root,out):
    hashes=json.loads((root/"inventory.json").read_bytes())["sha256"]
    for name in ("starts.npz","estimates.csv"):
        require(hashes[name]==hashlib.sha256((root/name).read_bytes()).hexdigest(),"Changed "+name)
    with np.load(root/"starts.npz",allow_pickle=False) as packed:
        require(len(set(packed.files))==len(packed.files),"Repeated file")
        arrays={k:packed[k] for k in packed.files}
    table=estimates(results(arrays))
    check(root/"estimates.csv",table)
    if out:
        out.mkdir(parents=True,exist_ok=False)
        dump(out/"recomputed.csv",table)
    print("Verified",len(table),"estimates from",len(arrays),"arrays")
    for s,arm in (("veto","contrast_veto"),("veto","oracle_veto"),
                  ("margin","contrast_full"),("margin","contrast_continuation"),
                  ("margin","oracle_full"),("margin","oracle_continuation")):
        for task in TASKS:
            n=table[s,"agreement",task,"","500",arm,"","strict_count"][0]
            b=table[s,"agreement",task,"","500",arm,"","majority"][0]
            print(task,arm,"strict reversals across all solvers",int(n*32),"/",32*N[s],
                  "complete blocks with majorities",int(b*32),"/ 32")
            if s=="margin":
                k=(s,"window_joint",task,"","500",arm,"")
                print("  two-period joint, pointwise and guarded",
                      *(int(table[k+(event+"_count",)][0]*32) for event in ("joint","pointwise","guarded")))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path)
    main(Path(__file__).resolve().parent,ap.parse_args().out)
