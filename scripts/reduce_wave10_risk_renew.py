"""Check all CPU parents, predecessor assignments, receipts and proof inputs before reduction."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scripts.audit_wave10_risk_work import export_attempt
from pde_wm.wave10_risk_io import ROOT,digest,read,entries,records
from pde_wm.wave10.common import hashes,sha
from pde_wm.wave10_risk_summary import seal
from pde_wm import wave10_risk_renew as model

VERSION="93419bd90db68bcb74378221d289367e4074556e"


def assemble(out):
    ledger=[]
    fields=[]
    exits={}
    for group in ("test","main"):
        roster=entries(ROOT/"renew24"/group,VERSION)
        assert [cfg for cfg,_,_ in roster]==model.roster(group,model.BASE)
        ends={f.name:f.read_text().strip() for f in (ROOT/"logs").glob("renew24_"+group+"*.exit")}
        assert any(x.split()[0]=="0" for x in ends.values())
        exits[group]=ends
        for c,path,seq in roster:
            a=seq[-1]
            assert a["pid"]==a["parent_exit"]["pid"] and a["parent_exit"]["code"]==0
            x=records(path)
            info=read(path/"summary.json")
            assert c==info["config"] and hashes(x)==info["results"]
            assert c["periods"]==[p["t"] for p in info["audit"]] and digest(info["audit"])==info["receipt"]
            assert x["arrivals"].shape==(len(c["periods"]),2,43,22)
            for name,value in info["modules"].items():
                src=Path(__file__).resolve().parents[1]/("pde_wm" if name.startswith("wave10_") else "paper/wave10/review")
                assert sha(src/name)==value
            fields.append(x["arrivals"].numpy())
            ledger.append(dict(job=path.parent.name,config=c,info=info,attempts=[export_attempt(y) for y in seq]))
    assert len(ledger)==36 and sum(map(len,fields))==143
    packed=dict(arrivals=np.concatenate(fields,axis=0))
    seal(out,packed,dict(label="renew",revision=VERSION,exits=exits,ledger=digest(ledger)))
    raw=json.dumps(ledger,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    with (out/"receipts.json.gz").open("xb") as f:
        f.write(gzip.compress(raw,mtime=0))
    print("checked",len(ledger),len(packed["arrivals"]),digest(ledger),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    assemble(args.out)
