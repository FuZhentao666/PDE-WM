"""Release a closed family. Make start-level NPZ files and a compact independent block ledger."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
import os
from pathlib import Path
import numpy as np
import torch

from pde_wm import wave10_risk_panels as panel, wave10_risk_control as control
from pde_wm import wave10_risk_prefix as prefix, wave10_risk_forecast as forecast
from pde_wm import wave10_risk_sensor as sensor
from pde_wm.wave10_risk_io import ROOT, entries, records, read, digest
from pde_wm.wave10_risk_summary import ENDS, models, outcomes, terms, TRAIN_REVISION, sha
from pde_wm.wave10.common import hashes
from scripts import register_wave10_risk as register
from scripts.reduce_wave10_risk_control import controls
from scripts.reduce_wave10_risk_jump import check as jump_check
from scripts.reduce_wave10_risk_sensor import samples as sensor_samples
from paper.wave10.review import risk_inference as inference

TRAIN="04713542c0eccdc0057c03e743e131ffa18e19f7"
BENCH="401262df08ec43e2a2345536657764ca4305ebf6"


def training_heads():
    old,_=models()
    x=entries(ROOT/"v2b/factors",TRAIN_REVISION)
    q=prefix.fit([(c,records(p)) for c,p,_ in x])
    y=entries(ROOT/"v9/senstrain",TRAIN)
    return old,q,sensor.fit(sensor_samples(y))


def tail(x):
    """Exact empirical lower tenth. Fractional weight on the last order statistic."""
    y=np.asarray(x,dtype=float)
    if not np.isfinite(y).all():
        return np.nan
    k=len(x)//10
    a=np.sort(y)
    return (10*a[:k].sum()+(len(x)%10)*a[k])/len(x)


def summarize(a,j,h,arm=None,subset=None):
    def get(k):
        x=a[k][j]
        if arm is not None:
            x=x[arm]
        if subset is not None:
            x=x[:subset]
        assert x.ndim==1
        return x
    gain=get("gain")
    invalid=~get("valid")
    complete=not invalid.any()
    gap=get("cost")-get("zero")
    assert np.array_equal(~np.isfinite(gain),invalid)
    return dict(n=len(gain),gain=gain.mean(),tail=tail(gain),worst=gain.min(),valid=int((~invalid).sum()),
                cost=None if get("invalid_numerator").any() else get("cost").mean(),
                zero=None if get("invalid_reference").any() else get("zero").mean(),
                gap=gap.mean() if complete else None,adverse=get("adverse").mean(),
                negative=get("negative").mean() if complete else None,finite_losses=int(get("negative").sum()),
                invalid=int(invalid.sum()),invalid_numerator=int(get("invalid_numerator").sum()),
                invalid_zero=int(get("invalid_reference").sum()),alarm=get("alarm").mean(),
                latent=get("latent_alarm").mean(),physical=get("physical_alarm").mean(),
                reference=get("reference_alarm").mean(),frequency=get("nonzero").mean()/h,
                effort=get("effort").mean(),rms=np.sqrt(get("effort").mean()/h))


def predictions(r,which,detail,tag):
    """Recompute exact error decomposition; keep every probability and calibration table off Git."""
    out={}
    for i,name in enumerate(which.TASKS):
        if tag=="pulse" and i>2:
            continue
        study={}
        for j,method in enumerate(which.METHODS):
            q=dict(zip(forecast.METRICS,r["metrics"][i,j],strict=True))
            true=r["event"][i]
            prob=r["prob"][i,j]
            diff=prob-true
            if np.isfinite(diff).all():
                bias=diff.mean()**2
                centered=diff.var()
                np.testing.assert_allclose(bias+centered,q["brier"],atol=1.e-12)
                q.update(variance=true.var(),bias=bias,centered=centered,mean_probability=prob.mean())
            else:
                q.update(variance=None,bias=None,centered=None,mean_probability=None)
            study[method]=q
        out[name]=study
    for k,v in r.items():
        detail[tag+"_"+k]=v
    return out


def put_arms(row,data,labels):
    row["arms"]={}
    for k,name in enumerate(labels):
        arm=None if data["gain"].ndim==2 else k
        row["arms"][name]={str(h):summarize(data,j,h,arm) for j,h in enumerate(ENDS)}
        if "first_field_bad" in data:
            q=row["arms"][name]["500"]
            for flag in ("bypass_bad","bypass_latent","field_bad"):
                q[flag]=int((data["first_"+flag][k]>0).sum())
        if "choose_ms" in data:
            q=row["arms"][name]["500"]
            q.update(batch_choose_ms=data["choose_ms"][k].mean(),batch_sense_ms=data["observe_ms"].mean(),
                     batch_advance_ms=data["advance_ms"].mean(),cap_fraction=data["cap_steps"][k].mean()/500,
                     residual=data["residual_mean"][k].mean(),gap_bound=data["gap_mean"][k].mean())


def labels(c,raw,row,heads):
    panel.audit(raw,c)
    data=dict(**outcomes(raw),**terms(raw))
    kind="checked" if c["scheme"]=="low" else c["scheme"]
    row["kind"]=kind
    put_arms(row,data,[kind])
    row["first_four"]=summarize(data,-1,500,subset=4)
    row["branch_failure"]=int((~data["valid_branch"]).sum())
    row["accepted"]=float(raw["accepted"].double().mean())
    if kind=="checked":
        full=forecast.evaluate(heads[0][c["env"]],c,raw)
        checked=prefix.evaluate(heads[1],c,raw)
        assert not full["pulse_mismatch"].any() and not full["feedback_mismatch"].any()
        assert not checked["feedback_mismatch"].any()
        np.testing.assert_allclose(full["pulse_total"],data["net"][:,-1],atol=2.e-8,rtol=2.e-10,equal_nan=True)
        np.testing.assert_equal(checked["event"][3],full["event"][6])
        row["prefix"]=predictions(checked,prefix,data,"prefix")
        row["pulse"]=predictions(full,forecast,data,"pulse")
    return data


def controllers(c,raw,row,heads):
    control.audit(c,raw)
    data=controls(c,raw)
    if c["arms"]==["raw"] and c["proposal"]=="contrast":
        row["kind"]="raw"
        result=sensor.evaluate(heads[2],c,raw)
        np.testing.assert_equal(result["valid"],data["valid"][-1,0])
        row["prefix"]=predictions(result,sensor,data,"prefix")
    else:
        row["kind"]=c["proposal"]
    put_arms(row,data,c["arms"])
    return data


def switches(c,raw,row,meta):
    assert hashes(raw)==meta["hashes_result"]
    data=jump_check({k:v.numpy() for k,v in raw.items()})
    good=data["valid"]
    certain=data["certificate"]
    s=data["direction"]
    full=data["next_excess"][:,0]
    wrong=data["wrong"]
    row["kind"]="jump_"+c["scheme"]
    row["switch"]=dict(n=len(s),cert_rate=certain.mean(),width=(data["upper"]-data["lower"]).mean(),
            certified=int(certain.sum()),invalid=int((~good).sum()),wrong=int(wrong.sum()),
            unknown=int(data["unknown"].sum()),outside=int(data["outside"].sum()),
            pre_invalid=int((~data["prior_valid"]).sum()),
            failed=bool(wrong.any() or data["outside"].any() or data["unknown"].any()),
            alarm=int(data["alarm"].sum()),positive=int((s[certain]>0).sum()),
            mean_error=np.abs(data["mean"]-data["observed"]).mean(),
            proxy_error=np.abs(data["proxy"]-data["observed"]).mean())
    for j,h in enumerate((1,2,4,8)):
        for i,tag in enumerate(("","half_")):
            z=data["next_excess"][j,i]
            ok=data["future_valid"][j,i]
            q=int((certain&ok&(s*z>0)).sum())
            row["switch"][tag+"missing"+str(h)]=int((certain&~ok).sum())
            row["switch"][tag+"wrong"+str(h)]=int((certain&ok&(s*z<=0)).sum())
            row["switch"][tag+"match"+str(h)]=q
            row["switch"][tag+"retained"+str(h)]=q/certain.sum() if certain.any() else None
        row["switch"]["unconditional"+str(h)]=float((certain&(s*full[j]>0)).mean())
    return data


def make_row(job,heads,confirm=True):
    c,p,chain=job
    meta=read(p/"summary.json")
    if confirm:
        register.job_check(c,meta)
    y=records(p)
    times=chain[-1]
    info=dict(job=p.parent.name,env=c["env"],block=c["fit"],n=c["n"],condition=c["variant"],
          fit_id=digest(meta["weights"]),inputs=meta["source"]["input_id"],refit=meta["fit"],
          initial=c["initial"],noise=c["noise"],solver=meta["solver"],hashes=meta["hashes"],
          periods=meta["period_steps"],attempts=chain,seconds=times["seconds"],peak=times["peak_bytes"])
    if c["stage"]=="labels":
        data=labels(c,y,info,heads)
    elif c["stage"]=="control":
        data=controllers(c,y,info,heads)
    else:
        assert c["stage"]=="jump"
        data=switches(c,y,info,meta)
    if c["stage"]!="jump":
        data.update(initial_energy=y["initial"].numpy(),zero_frame=y["zero"][0].numpy(),
                    first_frame=(y["y"][0] if c["stage"]=="labels" else y["y"][0,0]).numpy())
    assert all(v.dtype.kind in "bfiu" for v in data.values())
    return info,data


def one(job):
    row,data=make_row(job,HEADS,CONFIRM)
    path=OUT/"starts"/(row["job"]+".npz")
    with path.open("xb") as f:
        np.savez_compressed(f,**data)
    row["sha"]=sha(path)
    print(row["job"],flush=True)
    return inference.clean(row)


def matched(a,e,get):
    """Same start signs, keeping decisions, invalids and unknowns separate on every grid."""
    out={}
    for scheme in ("low","fine"):
        x=a["jump_"+scheme,"base"]
        keys=("certificate","wrong","outside","unknown","direction","future_valid","next_excess")
        cert,wrong,outside,unknown,sign,ok,delta=get(x,keys)
        out["jump_"+scheme]=dict(certificate=cert[:16],wrong=wrong[:16],outside=outside[:16],
            unknown=unknown[:16],direction=sign[:16],future_valid=ok[:,:,:16],effect=delta[:,:,:16])
    axis="weaker" if e=="turb" else "phase_hold"
    for scheme in ("checked","wide","fine"):
        q={}
        for v in ("base",axis):
            x=a[scheme,v]
            gain,cost,zero,valid,alarm=get(x,("gain","cost","zero","valid","alarm"))
            q[v]=dict(gain=gain[-1,:4],gap=(cost-zero)[-1,:4],valid=valid[-1,:4],alarm=alarm[-1,:4])
        q["paired"]=q["base"]["valid"]&q[axis]["valid"]
        q["gain_change"]=q[axis]["gain"]-q["base"]["gain"]
        q["gap_change"]=q[axis]["gap"]-q["base"]["gap"]
        out[scheme]=q
    for scheme in ("wide","fine"):
        for v in ("base",axis):
            old=out["checked"][v]
            new=out[scheme][v]
            common=old["valid"]&new["valid"]
            new["common_valid"]=common
            new["loss_flip"]=common&((old["gain"]<0)!=(new["gain"]<0))
        old=out["checked"]
        new=out[scheme]
        new["contrast_valid"]=old["paired"]&new["paired"]
        new["contrast_sign_change"]=new["contrast_valid"]&(
            np.sign(old["gain_change"])!=np.sign(new["gain_change"]))
    return out


def pair_check(rows,out):
    """Double-check realized baseline pairing after grouping, retaining long-horizon drift."""
    checks={}
    verified=set()
    def get(r,keys):
        p=out/"starts"/(r["job"]+".npz")
        if p not in verified:
            assert sha(p)==r["sha"]
            verified.add(p)
        with np.load(p,allow_pickle=False) as z:
            return [z[k] for k in keys]
    for e in inference.TASKS:
        for b in range(inference.N):
            a={(r["kind"],r["condition"]):r for r in rows if (r["env"],r["block"])==(e,b)}
            checks[e+"_"+str(b)]=matched(a,e,get)
            for v in inference.CONDITIONS:
                x=a["checked",v]
                keys=("initial_energy","first_frame","zero_frame","zero")
                initial,y,q,z=get(x,keys)
                for name in (("raw","contrast","state","direct","fir") if v=="base" else ("raw",)):
                    r=a[name,v]
                    n=r["n"]
                    ii,yy,qq,zz=get(r,keys)
                    np.testing.assert_allclose(ii,initial[:n],atol=1.e-11)
                    np.testing.assert_allclose(yy,y[:n],rtol=1.e-6,atol=1.e-6)
                    np.testing.assert_allclose(qq,q[:n],atol=1.e-10)
                    if name=="raw":
                        assert x["hashes"]==r["hashes"]
                    diff=zz[:,0]-z[:,:n]
                    checks[r["job"]]=dict(max_zero_diff=float(np.abs(diff).max()),
                        different=int((~np.isclose(zz[:,0],z[:,:n],rtol=2.e-10,atol=1.e-9)).sum()))
            l,s=(get(a["jump_"+scheme,"base"],("switch","initial","after","action")) for scheme in ("low","fine"))
            for k,(x,y) in enumerate(zip(l,s,strict=True)):
                np.testing.assert_allclose(x[:len(y)],y,atol=1.e-6 if k==3 else 0.,rtol=0.)
    return checks


def execute(out,nproc,bench=False):
    global HEADS,OUT,CONFIRM
    OUT,CONFIRM=out,not bench
    torch.set_num_threads(1)
    jobs=entries(ROOT/"v9/bankload",BENCH) if bench else register.open_family()
    HEADS=training_heads()
    out.mkdir(exist_ok=False,parents=True)
    (out/"starts").mkdir()
    if nproc==1:
        rows=list(map(one,jobs))
    else:
        with ProcessPoolExecutor(nproc,mp_context=multiprocessing.get_context("fork")) as pool:
            rows=list(pool.map(one,jobs))
    inference.write_rows(out/"blocks.jsonl.gz",rows)
    if not bench:
        checks=pair_check(rows,out)
        register.create(out/"pairs.json",inference.clean(checks))
        result=inference.analyze(out/"blocks.jsonl.gz",out/"inference.json")
        for k,v in result["primary"].items():
            print(k,v["wins"],v["adjusted"],flush=True)
    print("Reduced",len(rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=8)
    cli.add_argument("--bench",action="store_true")
    opt=cli.parse_args()
    execute(opt.out,opt.workers,opt.bench)
