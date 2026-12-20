"""Aggregate the independent clock and resolution experiment after both stages close."""
import argparse
from pathlib import Path
from paper.wave10.review import risk_reveal_flux as f
from pde_wm.wave10_risk_io import ROOT,entries,read,records,digest
from pde_wm.wave10.common import hashes
from pde_wm.wave10_risk_summary import combine,seal
from scripts.audit_wave10_risk_work import export_attempt

REV="512fcf5454e4bb441da99b60b73dbb0b06cf8806"


def close(out):
    data=[]
    ledger=[]
    markers={}
    for group in ("pilot","resolve"):
        folder=ROOT/"rec22"/group
        cases=entries(folder,REV)
        assert [c for c,p,chain in cases]==f.roster(group)
        done={p.name:p.read_text().strip() for p in (ROOT/"logs").glob("rec22_"+group+"*.exit")}
        assert any(x.split()[0]=="0" for x in done.values())
        markers[group]=done
        for c,path,chain in cases:
            a=chain[-1]
            assert a["parent_exit"]["code"]==0 and a["parent_exit"]["pid"]==a["pid"]
            x=records(path)
            info=read(path/"summary.json")
            assert c==info["config"] and info["results"]==hashes(x)
            q={k:v.numpy() for k,v in x.items()}
            f.audit(q)
            data.append(q)
            ledger.append(dict(job=path.parent.name,config=c,info=info,attempts=[export_attempt(x) for x in chain]))
    assert len(data)==192
    seal(out,combine(data),dict(label="reveal_flux",jobs=ledger,revision=REV,exits=markers,receipt=digest(ledger)))
    print("verified",len(data),digest(ledger),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    if not __debug__:
        raise RuntimeError("Assertions required")
    close(p.parse_args().out)
