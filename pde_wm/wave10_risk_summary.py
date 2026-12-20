"""Start-level, fixed-clock summaries for the released flow risk panels."""
import json
from pathlib import Path
import numpy as np
import torch

from pde_wm import wave10_risk_forecast as forecast, wave10_risk_panels as panel
from pde_wm.wave10_risk_io import ROOT,entries,records,read,digest
from pde_wm.wave10.common import sha

ENDS = (20,50,100,200,500)
WINDOWS = (1,2,4,8,16)
TRAIN_REVISION="2bf8163edc329208bf7db53267ca4672cd24a972"


def fingerprint(job):
    c, path, attempts = job
    m = read(path/"summary.json")
    return dict(job=path.parent.name, config=c, attempts=attempts,
                inputs=m["source"]["input_id"], weights=m["weights"],
                fit=m.get("fit"), solver=m["solver"], hashes=m["hashes"],
                period_steps=m["period_steps"])


def combine(items):
    assert items and all(set(x)==set(items[0]) for x in items)
    return {k:np.stack([x[k] for x in items]) for k in items[0]}


def seal(out, arrays, info):
    out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    dest=out/"starts.npz"
    np.savez_compressed(dest,**arrays)
    info=dict(info, data_sha256=sha(dest), fields={k:dict(dtype=str(v.dtype),shape=list(v.shape))
                                                for k,v in arrays.items()})
    with (out/"manifest.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(info,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


def first(series):
    clock = np.arange(1,len(series)+1).reshape((len(series),)+(1,)*(series.ndim-1))
    return np.where(series.any(axis=0),np.where(series,clock,len(series)+1).min(axis=0),-1)


def endpoints(cost,zero,act,physical,latent,bad,reference,*,native=False):
    """Shape [time, ..., starts]. Zero and reference alarms share all policy axes by broadcasting."""
    h=len(cost)
    assert cost.shape==bad.shape==physical.shape==latent.shape==act.shape[:-1]
    assert reference.shape==zero.shape and zero.shape==(h,cost.shape[-1])
    d = (h,)+(1,)*(cost.ndim-2)+(cost.shape[-1],)
    reference = np.broadcast_to(reference.reshape(d),cost.shape)
    zero = np.broadcast_to(zero.reshape(d),cost.shape)
    physical = physical|~np.isfinite(cost)
    invalid = bad|~np.isfinite(cost)
    nonzero=(act!=0).any(-1)
    unit = (act*act).sum(-1) if native else (act*act).mean(-1)
    at = {}
    for name,mask in (("latent",latent),("physical",physical),("invalid",invalid),("reference",reference),
                      ("invalid_reference",~np.isfinite(zero)),("alarm",physical|latent|reference)):
        at["first_"+name]=first(mask)
    ends=[]
    for k in ENDS:
        if k>h:
            continue
        base=zero[:k].sum(0)
        paid=cost[:k].sum(0)
        num=invalid[:k].any(0)|~np.isfinite(paid)
        den=~np.isfinite(base)|(base<=0)
        ok=~(num|den)
        gain=np.divide(100*(base-paid),base,where=ok,out=np.full(base.shape,np.nan))
        ends.append(dict(cost=paid,zero=base,invalid_numerator=num,invalid_reference=den,
                         valid=ok,adverse=(paid>base)|~ok,negative=(paid>base)&ok,
                         alarm=(physical|latent|reference)[:k].any(0), gain=gain,
                         effort=unit[:k].sum(0),nonzero=nonzero[:k].sum(0),
                         physical_alarm=physical[:k].any(0),latent_alarm=latent[:k].any(0),
                         reference_alarm=reference[:k].any(0)))
    return dict(**at,**combine(ends))


def outcomes(y):
    z = {k:y[k].numpy() for k in ("cost","zero","executed","physical","latent","bad","reference")}
    z["act"]=z.pop("executed")
    return endpoints(**z)


def terms(y):
    """Offline estimates only. Use actual full tail to evaluate, never to select."""
    idx=y["positions"].numpy()
    a,q,e=np.moveaxis(y["branch"].numpy(),-1,0)
    fee=.01*y["action"][idx].square().mean(-1).numpy()[:,None,:]*np.linspace(0,1,5)[None,:,None]**2
    total=(a+q).sum(1)+fee
    valid=np.isfinite(e).all(1)&np.isfinite(total)&np.isfinite(e[:,:,:1]).all(1)
    direct=(e-e[:,:,:1]).sum(1)+fee
    np.testing.assert_allclose(total[valid],direct[valid],atol=2.e-8,rtol=2.e-10)
    assert not total[:,0][valid[:,0]].any()
    local=q[np.arange(len(idx)),idx]
    alpha=np.sqrt(np.divide(q.max(1),local,out=np.full_like(local,np.nan),where=local>0))
    out=dict(net=total,local_square=local,amplification=alpha,fee=fee,valid_branch=valid,
             alignment=a.sum(1),square=q.sum(1),proposed=y["action"][idx].numpy(),
             accepted=y["accepted"][idx].numpy(),direction=y["direction"][idx].numpy(),
             target=y["target"][idx].numpy(),local_base=y["initial_free"][idx].numpy())
    for m in WINDOWS:
        mask=(np.arange(len(e[0]))[None,:]-idx[:,None]>=m)[...,None,None]
        saving=-np.where(mask,0.,a+q).sum(1)-fee
        tail=np.where(mask,a+q,0.).sum(1)
        np.testing.assert_allclose((tail-saving)[valid],total[valid],atol=2.e-8,rtol=2.e-10)
        assert not tail[idx+m>=len(e[0])].any()
        out[f"S{m}"]=saving
        out[f"T{m}"]=tail
    return out


def models():
    jobs=entries(ROOT/"v2b/valuelabels",TRAIN_REVISION)
    trained={}
    roots={}
    for env in ("turb","jets"):
        source=[(c,records(p)) for c,p,_ in jobs if c["env"]==env]
        assert len(source)==3
        for c,y in source:
            panel.audit(y,c)
        model=forecast.fit(source)
        trained[env]=model
        indices=[fingerprint(q) for q in jobs if q[0]["env"]==env]
        roots[env]=dict(training=indices,id=digest(indices))
    return trained,roots


def prediction_schema():
    return dict(tasks=forecast.TASKS,methods=forecast.METHODS,privileged=forecast.PRIVILEGED,
                metrics=forecast.METRICS,calibration=forecast.CALIBRATION)


def reduce_panel(jobs,out,label,predict):
    trained,roots=models() if predict else ({},{})
    bundle=[]
    proof=[]
    banks={}
    for entry in jobs:
        c,path,_=entry
        y=records(path)
        meta=fingerprint(entry)
        meta["metrics"]=panel.audit(y,c)
        check=read(path/"summary.json")
        assert all(check[k]==v for k,v in meta["metrics"].items())
        key=(c["env"],c["fit"],c["initial"],c["noise"])
        token=(meta["inputs"],meta["weights"])
        assert banks.setdefault(key,token)==token
        result=dict(**outcomes(y),**terms(y))
        if predict:
            r=forecast.evaluate(trained[c["env"]],c,y)
            assert not r["pulse_mismatch"].any() and not r["feedback_mismatch"].any()
            np.testing.assert_allclose(r["pulse_total"],result["net"][:,-1],atol=2.e-8,rtol=2.e-10)
            result.update({"forecast_"+k:v for k,v in r.items()})
        bundle.append(result)
        proof.append(meta)
        print(meta["job"],flush=True)
    dates=jobs[0][0]["periods"]
    assert all(c["periods"]==dates for c,_,_ in jobs)
    seal(out,combine(bundle),dict(label=label,training=roots,jobs=proof,dates=dates,
         windows=WINDOWS,ends=ENDS,scales=panel.SCALES,forecast=prediction_schema() if predict else None))
