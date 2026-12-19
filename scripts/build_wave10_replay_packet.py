"""Attach a matched fixed-command and feedback replay to the primary offline packet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import replay as check
from scripts import summarize_wave10_feedback_pair as pair
from scripts.wave10_review_storage import write_arrays,write_packet

SOURCE=ROOT/"paper/wave10/review"


def arrays(bank):
    check.need(pair.MODES==check.RUNS and pair.TASKS==check.TASKS and pair.POLICIES==check.CONTROLLERS and
               pair.DATASETS==check.DATA and pair.TRAIN==check.TRAIN and pair.HORIZONS==check.PREFIX,
               "Unmatched histories")
    charges={}
    for env in check.TASKS:
        for arm in check.CONTROLLERS:
            series=np.empty((3,5,check.size(arm),256,6),dtype="<f8")
            for i,mode in enumerate(check.RUNS):
                for j,d in enumerate(check.DATA):
                    for t,seed in enumerate(pair.labels(arm)):
                        raw=bank[env,d,seed,arm,mode]
                        series[i,j,t,:,:5]=np.array(raw["cost"],float).T
                        series[i,j,t,:,5]=raw["first_physical"]
            charges[env+"_"+arm]=series
    return charges


def assemble(src,bank,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        folder=Path(temp)/"src"
        folder.mkdir()
        write_arrays(folder/"charges.npz",arrays(bank))
        for name in check.FILES[1:]:
            (folder/name).write_bytes((src/name).read_bytes().replace(b"\r\n",b"\n"))
        for a,b in [("replay.py","replay.py"),("REPLAY.md","README.md")]:
            (folder/b).write_bytes((SOURCE/a).read_bytes().replace(b"\r\n",b"\n"))
        info=dict(version=1,sha256={k:check.sha(folder/k) for k in check.FILES},datasets=check.DATA,
                  labels=check.TRAIN,runs=check.RUNS,horizons=check.PREFIX)
        (folder/"inventory.json").write_bytes((json.dumps(info,sort_keys=True,indent=2)+"\n").encode())
        check.run(folder,path.parent/"primary-audit.zip",Path(temp)/"output")
        tmp=Path(temp)/"replay.zip"
        write_packet(folder,tmp)
        tmp.replace(path)
    print(path.name,path.stat().st_size,check.sha(path))


def build(results,path):
    a=results/"wave10_archive"
    src=a/"feedback_pair"
    jobs=pair.subjects(results)
    receipts=pair.receipt_set(jobs,None,src/"pairs.json.gz",a/"actuation/masks")
    assemble(src,pair.bank(jobs,receipts),path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"output/review/replay-audit.zip")
    args=p.parse_args()
    build(args.results,args.out)
