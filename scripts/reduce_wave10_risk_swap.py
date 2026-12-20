"""Validate original commands, inputs and full replays before exporting start-level outcomes."""
import argparse
import gzip
import json
from pathlib import Path
import torch
from pde_wm import wave10_risk_swap as sw
from pde_wm.wave10_risk_io import ROOT,read,entries,digest,records
from pde_wm.wave10_risk_summary import endpoints,combine,seal,ENDS
from scripts.audit_wave10_risk_work import export_attempt

REV="dd997fdff11bfd247f7039f388e30cf6e64fa8cc"


def sanitize(c,f,m,x):
    source=c["source"]
    old=ROOT/"geo13"/"paired"/source["job"]/source["attempt"]
    assert sw.tr.common.sha(old/"records.pt")==source["records"]
    y=records(old)
    cfg=read(old.parent/"config.json")
    assert digest(cfg)==source["config"]
    arms=[cfg["arms"].index(k) for k in (("frozen" if c["variant"]=="base" else "trained"),"fir")]
    n,h=c["n"],c["horizon"]
    a=x["executed"]
    assert torch.equal(y["executed"][:h,arms],a)
    assert a.shape==(h,2,16,8) and torch.isfinite(a).all() and float(a.abs().max())<=.3000001
    assert not y["bad"][:h,arms].any()
    assert torch.equal(y["zero"][:h],x["zero"]) and torch.equal(y["cost"][:h,arms],x["observed"])
    fee=.01*a.square().mean(-1)
    assert torch.equal(fee,x["fee"])
    assert x["cost"].shape==(h,len(sw.RECEIVERS),2,n)
    torch.testing.assert_close(x["cost"],x["energy"]+fee[:,None],atol=0.,rtol=0.,equal_nan=True)
    assert torch.equal(x["bad"],~x["cost"].isfinite())
    assert sw.command_error(a,x["gram"])==m["power_error"] and m["gram_error"]<1.e-11
    d=(x["observed"]-x["cost"][:,sw.FULL.index(c["variant"])]).abs()
    finite=d.isfinite()
    assert m["different"]==int((d!=0).sum()) and m["invalid"]==int((~finite).sum())
    assert m["diagonal_max"]==(float(d[finite].max()) if finite.any() else None)
    diag=[float(d[:j].max()) if finite[:j].all() else None for j in ENDS if j<=h]
    stats=endpoints(x["cost"].numpy(),x["zero"].numpy(),a[:,None].expand(-1,5,-1,-1,-1).numpy(),
        x["physical"].numpy(),y["latent"][:h,arms][:,None].expand(-1,5,-1,-1).numpy(),
        x["bad"].numpy(),y["reference"][:h].numpy())
    return {k:v for k,v in stats.items()},diag


def release(out):
    ledger={}
    blocks=[]
    for name in ("probe","exchange"):
        folder=ROOT/"swap29"/name
        exits={p.name:p.read_text().strip() for p in (ROOT/"logs").glob(f"swap29_{name}*.exit")}
        assert any(v.split()[0]=="0" for v in exits.values())
        jobs=entries(folder,REV)
        receipts=[]
        for (c,f,chain),wanted in zip(jobs,sw.roster(name,sw.PIN),strict=True):
            assert wanted==c
            last=chain[-1]
            assert last["parent_exit"]["code"]==0 and last["parent_exit"]["pid"]==last["pid"]
            m=read(f/"summary.json")
            x=records(f)
            assert m["config"]==c and m["results"]==sw.tr.common.hashes(x)
            data,diag=sanitize(c,f,m,x)
            receipts.append(dict(job=f.parent.name,config=c,info=m,attempts=list(map(export_attempt,chain)),
                                 diagonal=diag))
            if name=="exchange":
                blocks.append(data)
        ledger[name]=dict(jobs=receipts,exits=exits,version=REV)
    pack=combine(blocks)
    assert pack["cost"].shape==(72,5,5,2,16)
    seal(out,pack,dict(label="swap",ends=ENDS,revision=REV,ledger=digest(ledger)))
    raw=json.dumps(ledger,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    with (out/"receipts.json.gz").open("xb") as f:
        f.write(gzip.compress(raw,mtime=0))
    print("checked",len(blocks),digest(ledger),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    torch.set_num_threads(1)
    release(p.parse_args().out)
