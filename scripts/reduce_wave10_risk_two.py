"""Reduce the completed two-period population after receipt and source checks."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scripts.audit_wave10_risk_work import export_attempt
from pde_wm.wave10_risk_io import ROOT,digest,read,entries,records
from pde_wm.wave10.common import hashes,sha
from pde_wm.wave10_risk_summary import seal
from pde_wm import wave10_risk_two as model

VERSION="13167c5bbe232b94982b090ff6ee9419f9c40562"


def export(out,study,label,version,group,revision,expected):
    ledger=[]
    data=[]
    roster=entries(ROOT/version/group,revision)
    assert [cfg for cfg,_,_ in roster]==study.roster(group,study.VER) and len(roster)==expected
    ends={f.name:f.read_text().strip() for f in (ROOT/"logs").glob(version+"_"+group+"*.exit")}
    assert any(x.split()[0]=="0" for x in ends.values())
    for c,path,seq in roster:
        a=seq[-1]
        assert a["pid"]==a["parent_exit"]["pid"] and a["parent_exit"]["code"]==0
        x=records(path)
        info=read(path/"summary.json")
        assert c==info["config"] and hashes(x)==info["results"] and digest(info["proof"])==info["receipt"]
        for name,value in info["modules"].items():
            src=Path(__file__).resolve().parents[1]/("pde_wm" if name.startswith("wave10_") else "paper/wave10/review")
            assert sha(src/name)==value
        data.append({k:v.numpy() for k,v in x.items()})
        ledger.append(dict(job=path.parent.name,config=c,info=info,attempts=[export_attempt(y) for y in seq]))
    assert all(set(x)==set(data[0]) for x in data)
    packed={k:np.stack([x[k] for x in data]) for k in data[0]}
    seal(out,packed,dict(label=label,revision=revision,exits=ends,ledger=digest(ledger)))
    raw=json.dumps(ledger,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    with (out/"receipts.json.gz").open("xb") as f:
        f.write(gzip.compress(raw,mtime=0))
    print("checked",len(ledger),list(packed),digest(ledger),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    export(args.out,model,"two","two25","both",VERSION,34)
