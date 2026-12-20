"""Verify the start archive against a released block digest. Safe dry run accepts only four old jobs."""
from pathlib import Path
import argparse
import gzip
import hashlib
import io
import zipfile
import json
import math
import re
import numpy as np

if __package__:
    from . import risk_tables as rt, risk_block_audit as blocks, risk_forecast_review as fr
    from . import risk_scorecheck as sc
else:
    import risk_tables as rt, risk_block_audit as blocks, risk_forecast_review as fr
    import risk_scorecheck as sc

BENCH="7ed0e59335d4f45438229e061c0b477bf5cca2931921b212c1476e4ad0ebf160"
DATES=(20,50,250)
HS=(1,2,4,8)
NA=float("nan")


def match(ref,computed,context):
    rt.require(set(ref)==set(computed),"schema "+str(context)+str(set(ref)^set(computed)))
    names=sorted(ref)
    def numeric(row):
        return [row[k] if row[k] is not None and np.isfinite(row[k]) else NA for k in names]
    np.testing.assert_allclose(numeric(ref),numeric(computed),atol=2.e-9,rtol=3.e-10,equal_nan=True,
                               err_msg=str((context,names)))


def archive(folder,r):
    name=r["job"]
    rt.require(re.fullmatch("[a-z]+_[0-9]{4}_[0-9a-f]{10}",name),"file id")
    if isinstance(folder,zipfile.ZipFile):
        data=folder.read("starts/"+name+".npz")
    else:
        data=(folder/(name+".npz")).read_bytes()
    rt.require(hashlib.sha256(data).hexdigest()==r["sha"],"start payload hash "+name)
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        rt.require(len(z.files)==len(set(z.files)),"duplicate arrays")
        values=dict(z)
    rt.require(all(v.dtype.kind in "biuf" for v in values.values()),"unexpected array type")
    return values


def clocks(x):
    n=x["valid"].shape[1:]
    flags={"latent":"latent_alarm","physical":"physical_alarm","reference":"reference_alarm","alarm":"alarm"}
    for k in (*flags,"invalid","invalid_reference"):
        when=x["first_"+k]
        rt.require(when.shape==n and when.dtype.kind=="i" and np.all((when==-1)|((when>0)&(when<=500))),
                   "invalid clock "+k)
        for j,h in enumerate(rt.ENDS):
            by=(when!=-1)&(when<=h)
            if k in flags:
                rt.require(np.array_equal(by,x[flags[k]][j]),"first event "+k)
            else:
                # Sum overflow and zero denominators may occur without a nonfinite frame.
                label="invalid_numerator" if k=="invalid" else k
                rt.require(not np.any(by&~x[label][j]),"discarded failure "+k)
    for k in ("effort","nonzero"):
        change=np.diff(x[k],axis=0)
        rt.require((x[k][0]>=0).all() and (change>=-1.e-12).all(),"resource clock "+k)
    rt.require(np.all(x["effort"]<=.300001**2*x["nonzero"]+1.e-8),"effort exceeds cap")


def aggregate(x,j,k,start=None):
    def take(key):
        row=x[key][j]
        return (row if k is None else row[k])[:start]
    out=rt.evaluate(take,rt.ENDS[j])
    mapping={"paid":"cost","losses":"finite_losses","loss_rate":"negative","invalid_num":"invalid_numerator",
             "nonzero":"frequency"}
    record={mapping.get(name,name):q for name,q in out.items()}
    for name in ("alarm","latent","physical","reference","adverse"):
        record[name]/=record["n"]
    record["valid"]=record["n"]-record["invalid"]
    if k is not None and j==len(rt.ENDS)-1:
        if "first_field_bad" in x:
            for tag in ("bypass_bad","bypass_latent","field_bad"):
                t=x["first_"+tag][k]
                size=x["steps_"+tag][k]
                rt.require(((t>0)==(size>0)).all() and (size<=500).all() and (size>=0).all(),"bypass clock")
                record[tag]=np.count_nonzero(size)
        if "choose_ms" in x:
            a,b,c=x["choose_ms"][k],x["observe_ms"],x["advance_ms"]
            for times in (a,b,c):
                rt.require(times.shape==(500,) and (times>=0).all() and np.isfinite(times).all(),"timing")
            record.update(batch_choose_ms=a.mean(),batch_sense_ms=b.mean(),batch_advance_ms=c.mean(),
                          cap_fraction=x["cap_steps"][k].mean()/500,residual=x["residual_mean"][k].mean(),
                          gap_bound=x["gap_mean"][k].mean())
    return record


def check_costs(x,r,labels):
    clocks(x)
    stack=x["gain"].ndim==3
    rt.require(set(r["arms"])==set(labels) and x["gain"].shape==(
        (5,len(labels),r["n"]) if stack else (5,r["n"])),"cost layout")
    for k,label in enumerate(labels):
        for j,h in enumerate(rt.ENDS):
            match(r["arms"][label][str(h)],aggregate(x,j,k if stack else None),(r["job"],label,h))
    if not stack:
        match(r["first_four"],aggregate(x,4,None,4),"small paired subset")
        np.testing.assert_allclose(r["accepted"],x["nonzero"][-1].mean()/500,rtol=0,atol=1.e-14)
    else:
        np.testing.assert_allclose(x["fee"],.01*x["effort"][-1],atol=1.e-9,rtol=2.e-10,equal_nan=True)
        rt.require((x["peak_action"]<=.300001).all() and (x["cap_steps"]<=x["nonzero"][-1]).all(),"cap")
        for k in range(1,len(labels)):
            np.testing.assert_array_equal(x["zero"][:,0],x["zero"][:,k])


def pulse(x,r,dates=DATES):
    ok=x["valid_branch"]
    rt.require(ok.shape==(len(dates),5,r["n"]) and np.count_nonzero(~ok)==r["branch_failure"],"branch roster")
    fee=.01*np.mean(x["proposed"]**2,axis=-1)
    scales=np.arange(5.)*.25
    np.testing.assert_allclose(fee[:,None]*scales[None,:,None]**2,x["fee"],rtol=2.e-10,atol=1.e-12)
    net=x["net"]
    np.testing.assert_allclose(net[ok],(x["alignment"]+x["square"]+x["fee"])[ok],rtol=2.e-10,atol=2.e-8)
    rt.require((x["square"][ok]>=0.).all() and (net[:,0][ok[:,0]]==0.).all(),"zero pulse or energy")
    for h in (1,2,4,8,16):
        w=str(h)
        np.testing.assert_allclose((x["T"+w]-x["S"+w])[ok],net[ok],rtol=2.e-10,atol=2.e-8)
    # Compare acceptance only if the paid time and both energy branches exist.
    free=x["local_base"]
    savings=x["S1"][:,-1]
    age=x["first_invalid"][None,:]
    regular=np.isfinite(savings+free)&((age<0)|(age>np.array(dates)[:,None]))
    bound=np.maximum(1.,np.maximum(free,free-savings))*1.e-9
    rt.require(np.array_equal(x["accepted"][regular],(savings>bound)[regular]),"accepted trial")
    return float(np.abs((x["T16"]-x["S16"]-net)[ok]).max(initial=0.))

def refit(root):
    training={}
    for kind,tag,part in (("checked","pre_lofo",""),("raw","senstrain","prefix_")):
        proof,x=fr.release(root,tag)
        for e in rt.ENV:
            ids=[i for i,q in enumerate(proof["jobs"]) if q["config"]["env"]==e]
            rt.require(len(ids)==18 and len({proof["jobs"][i]["config"]["fit"] for i in ids})==3,"training blocks")
            training[kind,e]=sc.refit_projected(sc.columns(x,part),ids)
    return training


def forecasts(x,r,training):
    raw=r["kind"]=="raw"
    y=sc.columns(x,"prefix_")
    fr.check_labels(y,x,raw)
    rt.require(y["fit_size"]==1152 and y["fit_blocks"]==3 and y["fit_starts"]==192,"prefix training size")
    # Do not discard invalid contexts to make a forecast list complete.
    dr=dp=NA
    if np.isfinite(y["features"]).all() and not (y["fit_invalid"].any() or y["fit_failed"].any()):
        dr,dp=sc.check_refit(training[r["kind"],r["env"]],y)
    tasks=fr.RAW if raw else fr.TASKS
    entries=[("prefix",sc.verify(y,tasks,sc.PREFIX))]
    if not raw:
        q=sc.columns(x,"pulse_")
        rt.require(q["fit_size"]==192 and not q["pulse_mismatch"].any() and
                   not q["feedback_mismatch"].any(),"pulse training or bill")
        for key in ("loss","event","subset"):
            sc.agree(q[key][3:7],y[key],"common target labels")
        sc.agree(q["pulse_total"],x["net"][:,-1],"pulse net")
        times=np.array(DATES)[:,None]
        alive=(x["first_invalid"][None,:]<0)|(x["first_invalid"][None,:]>times)
        ok=x["valid_branch"][:,-1]&alive
        total=x["net"][:,-1]
        np.testing.assert_allclose(q["loss"][:3],np.where(ok,total,NA),atol=2.e-8,rtol=2.e-10,equal_nan=True)
        sc.agree(q["event"][:3],np.where(ok,total>0,NA),"pulse events")
        member=q["subset"][:3]
        rt.require(np.array_equal(member[np.isfinite(member)],x["accepted"][np.isfinite(member)]),"selection")
        entries.append(("pulse",sc.verify(q,fr.BRANCH,sc.PULSE)))
    count=0
    for group,values in entries:
        for v in values:
            t=v["task"]
            if v["population"]!="all" or (group=="pulse" and t not in sc.FLASH):
                continue
            count+=1
            summary={key:v[key] for key in (*sc.FIELDS,"mean_probability","bias","centered","variance")}
            if v["invalid_event"]:
                summary["variance"]=None
            match(r[group][t][v["method"]],summary,(r["job"],t,v["method"]))
    rt.require(count==28+27*(not raw),"score count")
    return count,dr,dp


def interval(x):
    """Use complex coordinates for the two phase planes, then trace rectangle extrema via four corners."""
    phi=x["initial"].reshape(-1,2,2)
    c=x["coefficient"].reshape(-1,2,2)
    direction=phi/np.linalg.norm(phi,axis=-1,keepdims=True)
    relative=(c[:,:,0]+1j*c[:,:,1])*(direction[:,:,0]-1j*direction[:,:,1])
    for given,want in ((x["along"],relative.real),(x["normal"],relative.imag)):
        sc.agree(given,want,"channel direction")
    beta=.4*np.pi+2.e-5
    corners=np.stack([a*relative.real+b*relative.imag for a in (-2.,-1.-np.cos(beta))
                      for b in (np.sin(beta),-np.sin(beta))])
    lo=corners.min(0).sum(1)
    hi=corners.max(0).sum(1)
    values=np.stack([x*amp for x in (lo,hi) for amp in (.8-2.e-6,1.3+2.e-6)])
    buffer=1.e-11*(1+np.abs(c).sum((1,2)))
    low,high=values.min(0)-buffer,values.max(0)+buffer
    sc.agree(x["lower"],low,"switch lower")
    sc.agree(x["upper"],high,"switch upper")
    sc.agree(x["mean"],1.05*(-np.sinc(.4)-1)*relative.real.sum(1),"switch mean")
    s=(low>0).astype(int)-(high<0).astype(int)
    rt.require(np.array_equal(s,x["direction"]),"switch sign")
    return s,direction


def jump(x):
    s,direction=interval(x)
    after=x["after"].reshape(-1,2,2)
    norm=np.linalg.norm(after,axis=-1)
    sc.agree(norm[:,0],norm[:,1],"jump amplitude")
    observed=((after-norm[:,:,None]*direction)*x["coefficient"].reshape(-1,2,2)).sum((1,2))
    valid=x["prior_valid"]&np.isfinite(observed)&np.isfinite(x["raw_derivatives"]).all(0)
    rt.require(np.array_equal(valid,x["valid"]),"instant validity")
    sc.agree(x["observed"][valid],observed[valid],"jump force")
    for factor,a,b in ((1,0,1),(.5,2,3)):
        v=x["raw_derivatives"][a]-x["raw_derivatives"][b]
        sc.agree(factor*observed[valid],v[valid],"jump derivative")
    pre=x["prior_valid"]
    certain=(s!=0)&pre
    wrong=certain&valid&(s*x["observed"]<=0)
    unresolved=certain&~valid
    outside=valid&((x["observed"]<x["lower"])|(x["observed"]>x["upper"]))
    for k,v in (("certificate",certain),("wrong",wrong),("unknown",unresolved),("outside",outside)):
        rt.require(np.array_equal(x[k],v),"instant "+k)
    summary=dict(n=len(s),cert_rate=certain.mean(),certified=certain.sum(),positive=(certain&(s>0)).sum(),
                 invalid=(~valid).sum(),pre_invalid=(~pre).sum(),wrong=wrong.sum(),width=(x["upper"]-x["lower"]).mean(),
                 unknown=unresolved.sum(),outside=outside.sum(),failed=(wrong|unresolved|outside).any(),
                 alarm=x["alarm"].sum(),mean_error=np.abs(x["mean"]-x["observed"]).mean(),
                 proxy_error=np.abs(x["proxy"]-x["observed"]).mean())
    for j,h in enumerate(HS):
        for p,tag in enumerate(("","half_")):
            periods=x["delta"][:h,p]
            z=periods.sum(0)
            ok=pre&np.isfinite(periods).all(0)
            rt.require(np.array_equal(ok,x["future_valid"][j,p]),"retention validity")
            sc.agree(z,x["next_excess"][j,p],"retained increment")
            keep=(s*z>0)&certain&ok
            miss=certain&~ok
            reverse=certain&~keep&~miss
            for k,v in (("missing",miss.sum()),("match",keep.sum()),("wrong",reverse.sum()),
                        ("retained",keep.sum()/certain.sum() if certain.any() else NA)):
                summary[tag+k+str(h)]=v
            if p==0:
                summary["unconditional"+str(h)]=(certain&(s*z>0)).mean()
    return summary

def one(folder,r,c,training):
    x=archive(folder,r)
    out=dict(job=r["job"],sha=r["sha"],env=r["env"],fit=r["block"],condition=r["condition"],
             kind=r["kind"],n=r["n"],arms=len(r.get("arms",{})),scores=0,loss_error=NA,
             probability_error=NA,tail_identity=NA,branch_labels=0,invalid_branch=0)
    if r["kind"].startswith("jump"):
        match(r["switch"],jump(x),r["job"])
    else:
        check_costs(x,r,c.get("arms",[r["kind"]]))
        if "net" in x:
            out["tail_identity"]=pulse(x,r,c["periods"])
            out["branch_labels"]=x["net"].size
            out["invalid_branch"]=np.count_nonzero(~x["valid_branch"])
        if "prefix" in r:
            out["scores"],out["loss_error"],out["probability_error"]=forecasts(x,r,training)
    return out


def compare_array(a,b):
    if isinstance(a,dict):
        rt.require(set(a)==set(b),"missing paired estimand")
        for k in a:
            compare_array(a[k],b[k])
    elif isinstance(a,np.ndarray):
        if a.dtype.kind=="b":
            np.testing.assert_array_equal(a,b)
        else:
            z=np.where(np.isfinite(a),a,np.nan)
            np.testing.assert_allclose(z,np.asarray(b,float),rtol=3.e-10,atol=2.e-9,equal_nan=True)
    elif isinstance(a,(int,np.integer)):
        rt.require(a==b,"paired count")
    elif np.isfinite(a):
        np.testing.assert_allclose(a,b,rtol=3.e-10,atol=2.e-9)
    else:
        rt.require(b is None,"nonfinite paired value")


def pair_audit(root,archive_path,rows):
    source=root/"confirmation"/"pairs.json"
    golden=json.loads(source.read_bytes())
    computed={}
    for env in rt.ENV:
        axis="weaker" if env=="turb" else "phase_hold"
        for j in range(blocks.N):
            ids={(r["kind"],r["condition"]):r for r in rows if r["block"]==j and r["env"]==env}
            rt.require(len(ids)==24,"fit composition")
            bucket={}
            key=env+"_"+str(j)
            raw={}
            for (tag,name),r in ids.items():
                x=archive(archive_path,r)
                raw[tag,name]=x
                if tag.startswith("jump"):
                    v={k:x[k][:16] for k in ("certificate","wrong","outside","unknown","direction")}
                    v.update(future_valid=x["future_valid"][...,:16],effect=x["next_excess"][...,:16])
                    bucket[tag]=v
            old=raw["jump_low","base"]
            high=raw["jump_fine","base"]
            for flag in ("switch","initial","after","action"):
                np.testing.assert_allclose(old[flag][:16],high[flag],atol=1.e-6 if flag=="action" else 0.,rtol=0.)
            for name in blocks.KNOWN+blocks.NOVEL:
                checked=raw["checked",name]
                for tag in (["raw","contrast","state","direct","fir"] if name=="base" else ["raw"]):
                    z=raw[tag,name]
                    member=ids[tag,name]
                    size=member["n"]
                    for k,tol in (("first_frame",1.e-6),("initial_energy",1.e-11),("zero_frame",1.e-10)):
                        np.testing.assert_allclose(z[k],checked[k][:size],rtol=1.e-6 if k=="first_frame" else 1.e-7,
                                                   atol=tol,equal_nan=True)
                    if tag=="raw":
                        rt.require(ids["checked",name]["hashes"]==member["hashes"],"shared input")
                    a,b=z["zero"][:,0],checked["zero"][:,:size]
                    computed[member["job"]]=dict(max_zero_diff=np.abs(a-b).max(),
                                  different=np.count_nonzero(~np.isclose(a,b,rtol=2.e-10,atol=1.e-9)))
            for tag in ("checked","wide","fine"):
                z={}
                for condition in ("base",axis):
                    v=raw[tag,condition]
                    small={k:v[k][-1,:4] for k in ("gain","valid","alarm")}
                    small["gap"]=v["cost"][-1,:4]-v["zero"][-1,:4]
                    z[condition]=small
                    if tag!="checked":
                        low=bucket["checked"][condition]
                        small["common_valid"]=low["valid"]&small["valid"]
                        small["loss_flip"]=small["common_valid"]&((small["gain"]<0)!=(low["gain"]<0))
                z["paired"]=z["base"]["valid"]&z[axis]["valid"]
                for outcome in ("gain","gap"):
                    z[outcome+"_change"]=z[axis][outcome]-z["base"][outcome]
                if tag!="checked":
                    low=bucket["checked"]
                    z["contrast_valid"]=z["paired"]&low["paired"]
                    z["contrast_sign_change"]=z["contrast_valid"]&(
                        np.sign(z["gain_change"])!=np.sign(low["gain_change"]))
                bucket[tag]=z
            computed[key]=bucket
    compare_array(computed,golden)


def run(root,source,out,bench=False):
    if bench:
        ledger=source/"blocks.jsonl.gz"
        rt.require(rt.sha(ledger)==BENCH,"only the four earlier development jobs are allowed")
        with gzip.open(ledger) as f:
            rows=[json.loads(s) for s in f]
        plan=[dict(periods=DATES)]*4
        source=source/"starts"
    else:
        rows,_=blocks.load(root)
        plan=json.loads((root/"registration"/"examine.json").read_bytes())["jobs"]
    training=refit(root)
    expected={r["job"]+".npz" for r in rows}
    if source.is_dir():
        rt.require(expected=={p.name for p in source.glob("*.npz")},"missing or unexpected start file")
        folder=source
    else:
        folder=zipfile.ZipFile(source,"r")
        names=folder.namelist()
        rt.require(len(names)==len(expected) and {"starts/"+name for name in expected}==set(names),
                   "review archive roster")
    try:
        report=[]
        for r,c in zip(rows,plan,strict=True):
            report.append(one(folder,r,c,training))
            if len(report)%128==0:
                print("verified",len(report),flush=True)
        if not bench:
            pair_audit(root,folder,rows)
    finally:
        if isinstance(folder,zipfile.ZipFile):
            folder.close()
    count=sum(v["scores"] for v in report)
    rt.require(count==(220 if bench else 37184),"forecast coverage")
    rt.write_table(out/("bench_audit.csv" if bench else "start_audit.csv"),report)
    print(len(report),"jobs",count,"prediction rows",sum(v["branch_labels"] for v in report),"pulse labels")
    for key in ("loss_error","probability_error","tail_identity"):
        print(key,np.nanmax([v[key] for v in report]))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("starts",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--bench",action="store_true")
    args=ap.parse_args()
    run(args.root,args.starts,args.out,args.bench)
