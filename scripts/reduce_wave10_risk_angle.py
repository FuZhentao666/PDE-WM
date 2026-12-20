"""Close all 65 jobs before exporting compact integer coefficients and attempt records."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

from pde_wm import wave10_risk_angle as j
from pde_wm.wave10.common import hashes,sha
from pde_wm.wave10_risk_io import read,entries,digest,records,ROOT
from scripts.audit_wave10_risk_work import export_attempt

VERSION="8a0e13a7d1a595969a1e7b209780a742d7fcf8c2"


def combine(out):
    panel={}
    trace={}
    out.mkdir(parents=True,exist_ok=False)
    parent,(prefix,history)=j.parent_data(VERSION)
    np.save(out/"prefix.npy",prefix,allow_pickle=False)
    for group in ("initial","edges","cells"):
        folder=ROOT/"angle19"/group
        exits={f.name:f.read_text().strip() for f in (ROOT/"logs").glob("angle19_"+group+"*.exit")}
        assert any(v.split()[0]=="0" for v in exits.values())
        trials=entries(folder,VERSION)
        assert [c for c,path,ch in trials]==j.roster(group,VERSION if group!="initial" else None)
        jobs=[]
        for c,path,chain in trials:
            meta=read(path/"summary.json")
            x=records(path)
            final=chain[-1]
            assert final["parent_exit"]["code"]==0 and final["parent_exit"]["pid"]==final["pid"]
            assert meta["config"]==c and hashes(x)==meta["output_ids"]
            proof=meta.pop("audit")
            assert json.loads(x["trace"].numpy().tobytes())==proof and digest(proof)==meta["receipt"]
            t=c["cell"]
            j.a.check(proof,t)
            assert t not in trace
            if t<0:
                assert proof==history
            else:
                assert c["parent"]==parent and proof["parent"]==history["trace"][-1]["state"]
            trace[t]=proof
            jobs.append(dict(job=path.parent.name,info=meta,attempts=[export_attempt(r) for r in chain]))
        panel[group]=dict(jobs=jobs,exits=exits,plan=sha(folder/"plan.json"))
    assert sorted(trace)==list(range(-1,64))
    data=[trace[k] for k in sorted(trace)]
    body=json.dumps(dict(panel=panel,traces=data),sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    (out/"audit.json.gz").write_bytes(gzip.compress(body,mtime=0))
    m=dict(source=VERSION,initial=j.a.SOURCE,content=digest(data),panel=digest(panel),n=len(data),
           data=sha(out/"audit.json.gz"),field=sha(out/"prefix.npy"))
    (out/"manifest.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n",encoding="utf8")
    print("checked",len(data),digest(data),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    if not __debug__:
        raise RuntimeError("Assertions required")
    combine(p.parse_args().out)
