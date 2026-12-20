"""Compact causal records, materialized after complete development stages. No new-family access."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import torch
import numpy as np

from pde_wm.wave10_risk_transfer import arms,audit,roster
from pde_wm.wave10_risk_io import ROOT,read,records,entries,digest
from pde_wm.wave10_risk_summary import ENDS,outcomes,combine,seal
from pde_wm.wave10.common import sha
from scripts.audit_wave10_risk_work import export_attempt

SOURCE="6e609cd4cb9809328cabc255006695e36e97c78b"
MODELS="9dab952a5bec0b6243c17d3361ead1fa34369c2a"
FEEDBACK="338d339d569cbe7f95cc035f4e1797de83f81649"
GROUPS=(("signaltrial",SOURCE,None),("signals",SOURCE,None),("modeltrial",MODELS,SOURCE),
        ("models",MODELS,SOURCE),("pairtrial",FEEDBACK,MODELS),("paired",FEEDBACK,MODELS))


def closed(name,pin,parent):
    folder=ROOT/"geo13"/name
    exits={p.name:p.read_text().strip() for p in (ROOT/"logs").glob(f"geo13_{name}*.exit")}
    assert any(v.split()[0]=="0" for v in exits.values())
    rows=entries(folder,pin)
    assert [c for c,_,_ in rows]==roster(name,parent)
    work=[]
    for c,f,attempts in rows:
        last=attempts[-1]
        assert last["parent_exit"]["pid"]==last["pid"] and last["parent_exit"]["code"]==0
        m=read(f/"summary.json")
        assert m["config"]==c
        work.append(dict(job=f.parent.name,info=m,attempts=[export_attempt(a) for a in attempts],
                         size=(f/"records.pt").stat().st_size))
    return dict(exits=exits,plan=sha(folder/"plan.json"),revision=pin,jobs=work),rows


def point(x):
    """Directional errors are offline diagnostics on each controller's own reached field."""
    d=x["direction"].double()
    truth=x["target"].double()
    scale=d.norm(dim=-1)*truth.norm(dim=-1)
    cosine=(d*truth).sum(-1)/scale
    ok=torch.isfinite(cosine)
    angle=torch.where(ok,cosine,0.)
    w=x["executed"]
    out=dict(direction0=d[0].numpy(),truth0=truth[0].numpy(),command0=w[0].numpy(),
             accepted0=x["accepted"][0].numpy())
    def retain(k,z):
        out[k]=z.numpy()
    retain("mse",((d-truth)**2).mean((0,3)))
    retain("proposed_rms",x["action"].square().mean((0,3)).sqrt())
    retain("readout_rms",d.square().mean((0,3)).sqrt())
    retain("truth_rms",truth.square().mean((0,3)).sqrt())
    retain("cosine_total",angle.sum(0))
    retain("opposed",((cosine<0)&ok).sum(0))
    retain("undefined",(~ok).sum(0))
    retain("accepted",x["accepted"].sum(0))
    retain("saturated",(w.abs()>=.3-1.e-7).sum((0,3)))
    retain("motion",(w[1:]-w[:-1]).square().mean((0,3)))
    return out


def compact(c,x):
    q=outcomes(x)
    q.update(point(x))
    r=len(c["arms"])
    for k in range(r):
        for prefix in ("direction0","truth0"):
            np.testing.assert_allclose(q[prefix][k],q[prefix][k+r],rtol=2.e-5,atol=2.e-6,equal_nan=True)
    return q


def pieces(c,x,q):
    k=len(c["arms"])
    for j,arm in enumerate(c["arms"]):
        selector=x["selection_ms"][:,j].numpy()
        assert len(selector)==c["horizon"] and np.isfinite(selector).all()
        for g,policy in enumerate(("raw","checked")):
            by={}
            for key,a in q.items():
                pos=j+g*k
                by[key]=a[pos] if key.startswith("first_") or key in (
                    "direction0","truth0","command0","accepted0","mse","proposed_rms","readout_rms","truth_rms",
                    "cosine_total","opposed","undefined","accepted","saturated","motion") else a[:,pos]
            yield dict(arm=arm,policy=policy),dict(by,selector_ms=selector)


def release(out):
    stages={}
    inputs=None
    for name,pin,parent in GROUPS:
        ledger,pairs=closed(name,pin,parent)
        stages[name]=ledger
        if name=="paired":
            inputs=pairs
        print(name,len(pairs),flush=True)
    steps=0
    compacted=[]
    roster_rows=[]
    jobs=[]
    for i,(c,path,att) in enumerate(inputs):
        x=records(path)
        m=read(path/"summary.json")
        assert audit(c,x)==m["check"]
        q=compact(c,x)
        steps+=m["check"]["periods"]
        receipt={k:m[k] for k in ("check","observed","projected","starts","input_id","solver","training")}
        jobs.append(dict(job=path.parent.name,config=c,records=att[-1]["records"],**receipt))
        for keys,data in pieces(c,x,q):
            roster_rows.append(dict(index=i,**keys))
            compacted.append(data)
    raw=combine(compacted)
    assert len(roster_rows)==672 and steps==8832000
    assert raw["gain"].shape==(672,5,16)
    proof=json.dumps(stages,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    seal(out,raw,dict(label="transfer",ends=list(ENDS),jobs=jobs,roster=roster_rows,periods=steps,
                      ledger_sha=digest(stages),typed_groups=dict(Counter(c["env"] for c,_,_ in inputs))))
    with (out/"ledger.json.gz").open("xb") as f:
        f.write(gzip.compress(proof,mtime=0))
    print("checked",len(roster_rows),"rows of 16, field steps",steps,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    release(args.out)
