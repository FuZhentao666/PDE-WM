"""Read fully completed Turb recomputations and export portable integer records."""
from pathlib import Path
import gzip
import argparse
import json
import numpy as np
from pde_wm import wave10_risk_last as study
from pde_wm.wave10_risk_io import ROOT,entries,read,records,digest
from pde_wm.wave10.common import hashes,sha
from pde_wm.wave10_risk_summary import combine,seal
from scripts.audit_wave10_risk_work import export_attempt

REV=dict(trial="fd0796a515c9aa2f23894af30975cf8341a22860",field="200ca00ca04ed0c2476235d18dfaaebe62c6dce1")
BINARY="9f2c52a9462c5f5453e3c0b6c9bba73eb86c7f4e51a298c18e31f4f26bb51d03"
POLICY=dict(trial="e34ffcc033e11336c76fc9848c58d8d6b48cb9a5c3a1c534bb0f71e0b3112ca0",
            field="d49ac9b7c7499c2eeae7a897291d597568cea6b3dc5af8a73c9324410570443c")


def assemble(out,pilot):
    ledger=[]
    data=[]
    fields=[]
    exits={}
    for group in (("trial",) if pilot else ("trial","field")):
        cases=entries(ROOT/"last23"/group,REV[group])
        assert [c for c,p,seq in cases]==study.roster(group,study.VER)
        ends={f.name:f.read_text().strip() for f in (ROOT/"logs").glob("last23_"+group+"*.exit")}
        assert any(x.split()[0]=="0" for x in ends.values())
        exits[group]=ends
        for c,path,seq in cases:
            a=seq[-1]
            assert a["pid"]==a["parent_exit"]["pid"] and a["parent_exit"]["code"]==0
            x=records(path)
            info=read(path/"summary.json")
            assert c==info["config"] and hashes(x)==info["results"]
            assert digest(info["proofs"])==info["receipt"]
            for name,value in info["modules"].items():
                src=Path(__file__).resolve().parents[1]/("pde_wm" if name.startswith("wave10_") else "paper/wave10/review")
                if name=="wave10_risk_last.py":
                    assert value==POLICY[group]
                else:
                    assert sha(src/name)==value
            q={k:v.numpy() for k,v in x.items()}
            raw=q.pop("field")
            if not info["proofs"]:
                assert raw.shape==(1,2,43,22) and not raw.any()
                raw=raw[:0]
            assert len(raw)==len(info["proofs"]) and study.check(q,info["proofs"])==info["check"]
            fields.append(raw)
            data.append(q)
            ledger.append(dict(job=path.parent.name,config=c,info=info,attempts=[export_attempt(y) for y in seq]))
    assert len(ledger)==(4 if pilot else 48)
    label="last_pilot" if pilot else "last"
    packed=dict(**combine(data),fields=np.concatenate(fields,axis=0))
    seal(out,packed,dict(label=label,arms=study.RULES,revision=REV["trial"] if pilot else REV,
                         exits=exits,ledger=digest(ledger)))
    raw=json.dumps(ledger,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    with (out/"receipts.json.gz").open("xb") as f:
        f.write(gzip.compress(raw,mtime=0))
    print("verified",len(data),len(packed["fields"]),digest(ledger),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    assemble(args.out,args.pilot)
