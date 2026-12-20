"""Combine the closed phase experiment. Use whole rosters; retain every direction and attempt."""
from pathlib import Path
import argparse

from paper.wave10.review import risk_one_phase as p
from pde_wm.wave10.common import hashes,sha
from pde_wm.wave10_risk_io import ROOT,entries,records,read,digest
from pde_wm.wave10_risk_summary import combine,seal

REV="307dcf4a45a4357a60163cd91ccdd20ca402f3fa"


def main(out):
    steps=[]
    for name in ("sweep","resolve"):
        group=entries(ROOT/"phase16"/name,REV)
        assert [c for c,_,_ in group]==p.roster(name)
        steps.extend(group)
    docs=[]
    rows=[]
    for c,path,attempts in steps:
        last=attempts[-1]
        assert last["parent_exit"]["code"]==0 and last["parent_exit"]["pid"]==last["pid"]
        proof=read(path/"summary.json")
        x=records(path)
        assert proof["config"]==c and proof["output_ids"]==hashes(x)
        assert proof["source"]==sha(Path(p.__file__)) and proof["solver"]==sha(Path(p.fx.flow.__file__))
        docs.append(dict(job=path.parent.name,config=c,info=proof,attempts=attempts))
        rows.append({k:v.numpy() for k,v in x.items()})
    seal(out,combine(rows),dict(label="one_phase",jobs=docs,revision=REV,receipt=digest(docs)))
    print(len(steps),sum(z["seconds"] for _,_,chain in steps for z in chain))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    assert __debug__
    main(args.out)
