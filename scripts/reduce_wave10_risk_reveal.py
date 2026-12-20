"""Archive every completed conditional draw and the original range stop."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from pde_wm import wave10_risk_reveal as p
from pde_wm.wave10_risk_io import ROOT,entries,digest,records,read
from pde_wm.wave10.common import hashes,sha
from scripts.audit_wave10_risk_work import export_attempt

SOURCE="47c6ab1957ea9154bcab4a6b4b0cbd109c6fe28e"
PRIMARY="d423d48b1967e96bbfd3e3699e4d7b44660da0d4"


def write(path,rows):
    raw=p.r.encode(rows)
    with path.open("xb") as f:
        f.write(gzip.compress(raw,compresslevel=6,mtime=0))
    return dict(file=path.name,compressed=sha(path),payload=digest(rows),n=len(rows))


def combine(out):
    out.mkdir(exist_ok=False,parents=True)
    parent,w,head=p.transfer(SOURCE)
    np.save(out/"origin.npy",w,allow_pickle=False)
    ledger={}
    data=[]
    panel=[]
    pilot=None
    for version,group,rev in (("reveal20","origin",SOURCE),("reveal20","verify",SOURCE),
                              ("reveal21","verify",PRIMARY),("reveal21","draw",PRIMARY)):
        name=version+"_"+group
        folder=ROOT/version/group
        exitlog={x.name:x.read_text().strip() for x in (ROOT/"logs").glob(name+"*.exit")}
        assert any(x.split()[0]=="0" for x in exitlog.values())
        cases=entries(folder,rev)
        assert [c for c,f,s in cases]==p.roster(group,SOURCE if group!="origin" else None)
        jobs=[]
        for c,f,chain in cases:
            last=chain[-1]
            assert last["parent_exit"]["pid"]==last["pid"] and last["parent_exit"]["code"]==0
            r=read(f/"summary.json")
            x=records(f)
            assert c==r["config"] and r["results"]==hashes(x)
            jobs.append(dict(job=f.parent.name,info=r,attempts=[export_attempt(s) for s in chain]))
            if group=="origin":
                assert c["parent"] is None and r["head"]==head
                continue
            rows=json.loads(x["trace"].numpy().tobytes())
            assert c["parent"]==parent and digest(rows)==r["receipt"] and len(rows)==r["groups"]
            assert [t["group"] for t in rows]==c["indices"]
            for row in rows:
                p.r.check(row,head)
            if rev==SOURCE:
                [pilot]=rows
                continue
            for row in rows:
                assert row["group"]==len(data)+256*len(panel)
                data.append(row)
                if len(data)==256:
                    panel.append(write(out/f"draw_{len(panel):02d}.json.gz",data))
                    data=[]
        ledger[name]=dict(revision=rev,exits=exitlog,plan=sha(folder/"plan.json"),jobs=jobs)
        print("closed",name,len(jobs),flush=True)
    assert pilot and not data and len(panel)==8
    filing=write(out/"jobs.json.gz",dict(ledger=ledger,pilot=pilot))
    manifest=dict(source=SOURCE,primary=PRIMARY,field=sha(out/"origin.npy"),assignments=panel,
                  ledger=filing,kernel=sha(p.LIB),inputs=p.r.a.SOURCE,old=p.ORIGINAL)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n",encoding="utf8")
    print("checked",sum(d["n"] for d in panel),digest(manifest),flush=True)


if __name__=="__main__":
    s=argparse.ArgumentParser(description=__doc__)
    s.add_argument("out",type=Path)
    if not __debug__:
        raise RuntimeError("Assertions required")
    combine(s.parse_args().out)
