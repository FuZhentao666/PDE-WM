"""Cross-check the signed differences, paired assignments and spatial and temporal refinement."""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib

import numpy as np

if __package__:
    from . import risk_tables as rt, risk_work as work, risk_registration as reg, risk_future_flux as flux
else:
    import risk_tables as rt, risk_work as work, risk_registration as reg, risk_future_flux as flux


REV="7c900ea5d8bd51bdd049f3b1491ab52bb95f84b8"
BASE=("low","time","wide","fine","full")
DEMO=(*BASE,"ultra","ultra_full")


def tensor_id(x):
    x=np.asarray(x)
    h=hashlib.sha256(str((x.dtype,x.shape)).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def verify(root,pilot,repeat=False):
    source="future_probe" if pilot else "futures"
    m,src=rt.panel(root,source,label="probe" if pilot else "suffix")
    name="flux_demo" if pilot else "flux"
    group,x=rt.panel(root,name)
    schemes=DEMO if pilot else BASE
    dates=(50,60,80,100) if pilot else (50,60,80,100,200,500)
    rt.require(tuple(group["dates"])==dates and group["revision"]==REV and
               group["receipt"]==reg.digest(group["jobs"]),"version")
    owned={q["job"]:(i,q) for i,q in enumerate(m["jobs"]) if pilot or q["config"]["origin"]<2}
    rt.require(len(owned)==(2 if pilot else 12),"origin assignment")
    expected={(e,i,j) for e in rt.ENV for i in range(1 if pilot else 3)
              for j in ((63,) if pilot else (0,1))}
    actual=defaultdict(dict)
    inputs,low_exact={},{}
    for k,q in enumerate(group["jobs"]):
        work.check_attempt(q,REV)
        st=q["attempts"][-1]
        rt.require(st["parent_exit"]["code"]==0 and st["pid"]==st["parent_exit"]["pid"],"attempt")
        c=q["config"]
        info=q["info"]
        i,u=owned[c["job"]]
        old=u["attempts"][-1]
        ident=c["env"],c["fit"],c["origin"]
        env,_,_=ident
        scheme=c["scheme"]
        rt.require(ident in expected and scheme not in actual[ident] and c==info["config"],"group or duplicate")
        rt.require(c["original_config"]==reg.digest(u["config"]) and c["records"]==old["records"]
                   and c["summary"]==old["summary"] and c["revision"]==old["git"] and c["attempt"]==old["attempt"]
                   and all(c[key]==u["config"][key] for key in ("fit","env","origin","stop")),"source assignment")
        rt.require(inputs.setdefault(ident,info["input_ids"])==info["input_ids"],"input mismatch")
        t={key:val[k] for key,val in x.items()}
        rt.require(info["output_ids"]=={key:tensor_id(v) for key,v in t.items()},"trace hash")
        if pilot and scheme=="low":
            with np.load(root/name/(env+".npz"),allow_pickle=False) as d:
                case=dict(d)
            flux.input_checks(case)
            rt.require(inputs[ident]=={key:tensor_id(v) for key,v in case.items()},"reference fixture")
            if repeat:
                trial=flux.trial(case,env,"low")
                low_exact[env]=float(np.max(np.abs(trial["trace"]-t["trace"])))
        amount,valid=flux.audit(t)
        np.testing.assert_array_equal(amount,t["delta"])
        np.testing.assert_array_equal(valid,t["valid"])
        for l,h in enumerate(m["branch_h"]):
            np.testing.assert_allclose(t["reference"][h-50],src["pulse"][i,l,:5],
                                       rtol=1.e-10,atol=2.e-8,equal_nan=True)
        np.testing.assert_allclose(t["reference"][0],-src["saving"][i],atol=1.e-9,rtol=1.e-10,equal_nan=True)
        rt.require(int(t["steps"])==info["steps"] and info["invalid"]==int((~valid[-1]).sum()),"interval count")
        actual[ident][scheme]=k
    rt.require(set(actual)==expected and all(set(v)==set(schemes) for v in actual.values()),"missing row")
    return actual,x,dates,low_exact


def summarize(groups,x,dates):
    rows=[]
    for (e,i,o),g in sorted(groups.items()):
        low=g["low"]
        base=x["reference"][low]
        for scheme in sorted(g):
            k=g[scheme]
            z=x["trace"][k]
            np.testing.assert_array_equal(base,x["reference"][k])
            for h in dates:
                j=h-50
                d=x["delta"][k,j]
                ok=x["valid"][k,j]&np.isfinite(d)
                old=base[j]
                orig=np.isfinite(old)
                fine=x["delta"][g["fine"],j]
                good=x["valid"][g["fine"],j]&np.isfinite(fine)
                low_truth=x["delta"][low,j]
                low_ok=x["valid"][low,j]&np.isfinite(low_truth)
                row=dict(env=e,fit=i,origin=o,h=h,scheme=scheme,starts=len(d),
                         unverified=int((~(orig&ok)).sum()),invalid=int((~ok).sum()),
                         fee=x["fee"][k],decision_energy=x["origin_energy"][k,0],saving=-x["delta"][k,0,0],
                         positive=int((ok&(d>0)).sum()),negative=int((ok&(d<0)).sum()),
                         both=bool((ok&(d>0)).any() and (ok&(d<0)).any()),
                         source_flip=int((ok&orig&((d>0)!=(old>0))).sum()),
                         low_flip=int((ok&low_ok&((d>0)!=(low_truth>0))).sum()),
                         fine_flip=int((ok&good&((d>0)!=(fine>0))).sum()),
                         source_difference=np.max(np.abs(d-old)) if (ok&orig).all() else np.nan,
                         fine_difference=np.max(np.abs(d-fine)) if (ok&good).all() else np.nan,
                         identity_gap=np.max(np.abs(d-x["fee"][k]-z[:j+1,:,2:].sum((0,2)))) if ok.all() else np.nan)
                row.update({f"d{q}":v if ok[q] else np.nan for q,v in enumerate(d)})
                rows.append(row)
    return rows


def main(root,out,pilot,repeat=False):
    groups,x,h,errors=verify(root,pilot,repeat)
    rows=summarize(groups,x,h)
    rt.write_table(out/("flux_demo.csv" if pilot else "flux.csv"),rows)
    print(len(rows),"rows",len(groups),"origins",errors)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--repeat",action="store_true")
    args=ap.parse_args()
    main(args.root,args.out,args.pilot,args.repeat)
