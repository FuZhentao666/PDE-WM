"""Read only historical factors, their training panels and the closed future14 CPU roster."""
import argparse
import numpy as np
import torch
from pde_wm import wave10_risk_futures as f
from pde_wm import wave10_risk_forecast as forecast, wave10_risk_prefix as prefix
from pde_wm.wave10_risk_io import entries,records,read,ROOT,digest
from pde_wm.wave10_risk_summary import TRAIN_REVISION,seal,combine,models
from pde_wm.wave10 import common

REV="52baac2b65a397ef310c77ba69a878edb237cfcd"
ENDS=(100,200,500)


def labels(a,h):
    """Always use the total gap over [1,h] for the path, and [50,h] for the pulse."""
    i=f.CUT-1
    y={k:x[:h] for k,x in a.items()}
    fee=.01*(a["action"][i]**2).mean(-1)
    gap=y["cost"]-y["zero"]
    delta=a["candidate"][:h-i]-a["baseline"][:h-i]
    align=a["align"][:h-i].sum(0)
    square=a["square"][:h-i].sum(0)
    pulse=delta.sum(0)+fee
    ok=(np.isfinite(pulse)&np.isfinite(align+square+fee)&~a["bad"][:f.CUT].any(0))
    np.testing.assert_allclose(pulse[ok],(align+square+fee)[ok],atol=2.e-8,rtol=2.e-10)
    assert not (square[ok]<0.).any()
    truth=prefix._targets(y)
    path=gap.sum(0)
    np.testing.assert_allclose(path,truth["numerator"])
    take=np.where(y["accepted"],y["proposed"],y["initial_free"])
    local=y["initial_free"]-take
    good=(local>=0.).all(0)&(local.sum(0)>0)
    valid=truth["valid"]
    direct=np.where(valid,(path>0)&good,np.nan)
    np.testing.assert_array_equal(direct,truth["event"][3])
    path_ok=valid&~y["bad"].any(0)
    return dict(fee=fee,alignment=align,square=square,pulse=pulse,pulse_valid=ok,
                pulse_event=np.where(ok,pulse>0,np.nan),path=path,path_valid=path_ok,
                path_event=direct,favorable=good,zero=truth["denominator"],alarm=truth["alarm"],
                local_savings=truth["local_total"],actions=y["accepted"].sum(0))


def features(a):
    # Do not even pass observations or paid periods beyond the cut.
    past={k:x[:f.CUT,:1] for k,x in a.items() if k in (
        "cost","zero","y","energy","initial_free","executed","action","direction","target")}
    pulse=forecast._features(past,f.CUT,True)
    checked=prefix._causal(past["y"],past["executed"])
    gap=(past["cost"]-past["zero"]).sum(0)
    return pulse,(*checked,gap[:,None])


def score(model,design,i,columns):
    prediction=np.full((2,len(columns)),np.nan)
    heads=model.heads
    for j,feature in enumerate(design):
        if (i,j) not in heads or not np.isfinite(feature).all():
            continue
        value,event=heads[i,j].predict(feature)
        if not model.counts.get("fit_invalid_loss",model.counts["fit_invalid"])[i,j]:
            prediction[0,j]=value.item()
        if not model.counts.get("fit_invalid_event",model.counts["fit_invalid"])[i,j]:
            prediction[1,j]=event.item()
    return prediction


def training():
    pulse,training_receipts=models()
    originals=entries(ROOT/"v2b/factors",TRAIN_REVISION)
    assert len(originals)==36
    lofo,initial,proof={},{},[]
    for env in ("turb","jets"):
        train={}
        for c,p,_ in originals:
            if c["env"]!=env:
                continue
            data=records(p)
            f.panel.audit(data,c)
            train[c["fit"],c["variant"]]=(c,data)
            if c["variant"]=="base":
                m=read(p/"summary.json")
                initial[env,c["fit"]]=(c,data,m)
        for i in range(3):
            pairs=[train[q] for q in sorted(train) if q[0]!=i]
            expected=prefix.fit(pairs)[env]
            assert len(expected.observers)==2 and len(expected.seeds)==4
            lofo[env,i]=expected
            proof.append(dict(env=env,fit=i,used=[dict(job=p.parent.name,sha=chain[-1]["records"])
                         for c,p,chain in originals if c["env"]==env and c["fit"]!=i]))
    return initial,pulse,lofo,dict(pulse=training_receipts,path=proof)


def historical(q,record,old):
    c,x,m=old
    j=q["origin"]
    assert all(q[k]==c[k] for k in ("env","fit","initial","noise","variant","policy","proposal","scheme"))
    out={}
    for k in ("cost","accepted","action","y","zero"):
        d=(record[k][:50,0].double()-x[k][:50,j].double()).abs()
        out["maxdiff_"+k]=d.max().numpy()
    out["disagree"]=(record["accepted"][:50,0]!=x["accepted"][:50,j]).sum().numpy()
    # The original GPU continuation can diverge from its CPU counterpart.
    prior=x["branch"][1,49:,[0,4],j,2]
    np.testing.assert_array_equal(x["positions"].numpy(),[19,49,249])
    fee=.01*x["action"][49,j].square().mean()
    out["prior_pulse"]=np.array([(prior[:h-49,1]-prior[:h-49,0]).sum().item()+fee.item() for h in ENDS])
    out["prior_path"]=np.array([(x["cost"][:h,j]-x["zero"][:h,j]).sum().item() for h in ENDS])
    return out


def replay(c,path,receipt,inputs,pulse,lofo):
    assert receipt[-1]["parent_exit"]["code"]==0 and receipt[-1]["pid"]==receipt[-1]["parent_exit"]["pid"]
    m=read(path/"summary.json")
    y=records(path)
    assert m["hashes_out"]==common.hashes(y) and m["period_steps"]==3*f.CUT+5*(c["draws"]+1)*(c["stop"]-f.CUT)
    assert all(m[k]==x for k,x in f.audit(c,y).items())
    env,j=c["env"],c["fit"]
    old=inputs[env,j]
    assert all(m[k]==old[-1][k] for k in ("source","weights","solver","fit","hashes"))
    original=f.raw(c,m["source"])
    assert m["prefix_cuts"]==f.cuts(original[:f.CUT]).tolist()
    fresh=f.renew(original[:f.CUT],c["draws"],c["future_seed"],c["stop"])
    assert torch.equal(fresh,y["continuation"][1:]) and torch.equal(original[f.CUT:c["stop"]],y["continuation"][0])
    schedules=[common.tensor_id(x) for x in y["continuation"]]
    stored=original[f.CUT:c["stop"]]
    assert common.tensor_id(stored[None])==m["entry"]["original"]
    assert common.tensor_id(original[:f.CUT])==m["entry"]["before"]
    assert common.tensor_id(fresh)==m["entry"]["sampled"]
    assert m["schedule_ids"]==schedules and schedules[0]==common.tensor_id(stored)
    assert prefix._observer(c) not in lofo[env,j].observers
    for seen in (lofo[env,j].seeds,pulse[env].seeds):
        assert not seen.intersection({c["initial"],c["noise"]})
    a={k:x.numpy() for k,x in y.items()}
    pred,ref=features(a)
    summary=combine([labels(a,h) for h in ENDS if h<=c["stop"]])
    differences=historical(c,y,old)
    i=f.CUT-1
    common_fields=dict(accepted=a["accepted"][i,0],saving=(a["initial_free"]-a["proposed"])[i,0],
                       gap=(a["cost"][:f.CUT,0]-a["zero"][:f.CUT,0]).sum(),command=a["action"][i,0],
                       pulse_scores=score(pulse[env].groups["veto"],pred,forecast.TASKS.index("d50"),forecast.METHODS),
                       path_scores=score(lofo[env,j],ref,prefix.TASKS.index("reversal50"),prefix.METHODS))
    return dict(**summary,**differences,**common_fields),dict(job=path.parent.name,config=c,
            attempts=receipt,inputs=m["source"]["input_id"],weights=m["weights"],entry=m["entry"],
            fields=m["period_steps"],schedules=schedules,drive=common.tensor_id(stored),cut=m["prefix_cuts"],original=m["source"]["starts"][c["origin"]])


def main(out,pilot=False):
    name="probe" if pilot else "suffix"
    source=entries(ROOT/"future14"/name,REV)
    assert [q[0] for q in source]==f.roster(name)
    base,pulse,path,proof=training()
    array,jobs=[],[]
    for c,p,a in source:
        x,m=replay(c,p,a,base,pulse,path)
        array.append(x)
        jobs.append(m)
        if len(jobs)%8==0:
            print(len(jobs),flush=True)
    ids=[i for m in jobs for i in m["schedules"]]
    starts=[m["original"] for m in jobs]
    proof=dict(label=name,jobs=jobs,training=proof,receipt=digest(jobs),revision=REV,
               pulse=forecast.METHODS,path=prefix.METHODS,branch_h=ENDS[:len(array[0]["pulse"])],
               repeated_starts=len(starts)-len(set(starts)),repeated_schedules=len(ids)-len(set(ids)))
    seal(out,combine(array),proof)
    print(name,len(source),len(ids),proof["repeated_starts"],proof["repeated_schedules"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    assert __debug__
    main(args.out,args.pilot)
