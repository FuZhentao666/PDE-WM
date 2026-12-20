"""Check 256-start allocation and first-slice pairing before running any new confirmation data."""
import argparse
import torch
from pde_wm import wave10_risk_assignment as a, wave10_risk_panels as panel
from pde_wm import wave10_risk_control as control
from pde_wm.wave10_risk_io import ROOT,entries,read,records,digest
from scripts.reduce_wave10_risk_jump import check as jump_check


def inspect(revision):
    jobs=entries(ROOT/"v9/banktrial",revision)
    assert digest([c for c,_,_ in jobs])==digest(a.config("banktrial"))
    for env in a.TASKS:
        parents={}
        for c,p,s in jobs:
            if c["env"]!=env:
                continue
            m=read(p/"summary.json")
            _,proof=panel.input_bank(c)
            assert m["source"]==proof
            token=(proof["input_id"],m["weights"])
            assert parents.setdefault("id",token)==token
            r=records(p)
            if c["stage"]=="jump":
                d=jump_check({k:v.numpy() for k,v in r.items()})
                assert not d["alarm"].any() and d["valid"].all()
                if c["scheme"]=="fine":
                    for key in ("after","switch","initial"):
                        assert (d[key]==parents["jump"][key][:len(d["switch"])]).all()
                else:
                    parents["jump"]=d
            else:
                if c["stage"]=="labels":
                    panel.audit(r,c)
                else:
                    control.audit(c,r)
                assert not r["bad"].any() and not r["reference"].any()
                if c["variant"]=="base":
                    x=r["y"][0] if c["stage"]=="labels" else r["y"][0,0]
                    n=len(x)
                    if n==a.N:
                        parents["y"]=x
                        parents["initial"]=r["initial"]
                    torch.testing.assert_close(x,parents["y"][:n],atol=1.e-6,rtol=1.e-6)
                    torch.testing.assert_close(r["initial"],parents["initial"][:n],atol=1.e-10,rtol=1.e-10)
            t=s[-1]
            print(p.parent.name,round(t["seconds"],2),round(t["peak_bytes"]/2**20),m["period_steps"])
        assert len(parents)==4
    print("verified",len(jobs),"matching pilots")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("revision")
    inspect(cli.parse_args().revision)
