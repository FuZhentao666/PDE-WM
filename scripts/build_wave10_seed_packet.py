"""Prepare the input and decision arrays for the independent training-stream reader."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import seeds as review
from scripts import summarize_wave10_cg_epochs as cg,summarize_wave10_dev_streams as dev
from scripts.wave10_review_storage import write_packet,write_arrays

README="""# Training generator checks

Extract this folder beside the original ballot inputs. Run the following from inside the folder with NumPy installed.

~~~bash
python -I seeds.py --ballots ../ballot-inputs.npz --out checked
~~~

The schedules compare generator seeds. They do not require the original tensor library or infer statistical independence. These technical comparisons use the same test starts and parent configurations. They contribute no new discoveries.

* epochs reports all 60 seed assignments for each corrected fit, ordered by task, changed label and method (pH, Free, low rank, GRU). inputs gives the 32-byte fingerprints of the initial fields, forcing and noise, ordered by rule and batch. The reader checks the exact changed cells. These receipts verify consistency of the records, without independently generating the training batches.
* external uses task, method, horizon, block, start, field. The order is ENVS, FITS, horizons 20 and 100, the 32 original labels followed by revised runs for the eight labels in CHANGED, and 256 starts. Fields are raw project cost, project zero, native cost, native zero, zero failure, zero truncation, early termination or truncation, first physical, first invalid and first latent indices. The reader combines these rows with unaffected policies from the original ballot inputs. It compares every block margin, validity flag and directional decision. Intervals resample full blocks.
* pilot uses rule, design, scale, start, field. For each of 32 starts the five project costs are followed by first physical, first latent, first nonfinite and module code. An event index of −1 means no event was seen. The same 32 by 5 untreated costs in zero apply throughout. The pilot draws share start indices. The fit and dataset are fixed.
* All arrays are numerical. NaN represents an unavailable observation. The independent reader checks the original point estimates, all paired differences, tail statistics, intervals and both directions of event switches. Changing the samples and changing their dependence are confounded in both experiments.
"""


def external(folder,bank):
    full={}
    for (e,d),table,_ in cg.old.batches(cg.old.records(folder)):
        t=dict(cg.old.ex.BLOCKS)[d]
        for arm in review.FITS:
            original=table[arm]
            pairs=[(t,original)]
            if t in review.CHANGED:
                k=original["task"]["experiment_id"]
                revised=bank[k]["payload"]
                review.need(revised["task"]==original["task"] and
                            all(revised[f]==original[f] for f in ("initial_ids","reset_seeds","pair_id",
                                                                  "evaluation_seed")),"Changed start order")
                pairs.append((-t,revised))
            for label,row in pairs:
                a=[]
                for h in ("20","100"):
                    r=row["by_horizon"][h]
                    a.append(np.column_stack([np.asarray(r[name],float) for name in
                        ("raw_cost","zero_cost","native_cost","zero_native","zero_failure","zero_truncated",
                         "truncated","first_physical","first_invalid","first_latent")]))
                key=e,arm,label
                review.need(key not in full,"Duplicate evaluation")
                full[key]=np.stack(a)
    labels=(*review.BLOCKS,*(-t for t in review.CHANGED))
    result=np.stack([[[full.pop((e,k,t)) for t in labels] for k in review.FITS] for e in review.ENVS])
    review.need(not full,"Extra evaluation")
    return result.transpose(0,1,3,2,4,5).copy()


def pilot(data,tasks):
    rows=[]
    zero=None
    for rule in review.RULES:
        chunk=[]
        for s,design in zip(tasks[:8],review.DESIGNS,strict=True):
            t=s["train"]
            review.need((t["objective"],t["coverage"])==design,"Pilot order changed")
            m=data[t["experiment_id"]][rule]["rows"]
            arms=[]
            for scale in review.SCALES:
                r=m[dev.arm(t,scale)]
                v=r["by_horizon"]
                u=np.column_stack([v[str(h)]["zero_cost"] for h in review.H]).astype(float)
                if zero is None:
                    zero=u
                review.need(np.array_equal(zero,u,equal_nan=True),"Different zero cost")
                arms.append(np.column_stack([*[v[str(h)]["raw_cost"] for h in review.H],
                                       *[r[k] for k in (*dev.driver.EVENTS,"first_module")]]).astype(float))
            chunk.append(arms)
        rows.append(chunk)
    return np.stack(rows),zero


def receipts(bank,registry):
    runs={}
    for x in bank.values():
        c=x["payload"]["task"]
        if c["stage"]=="train":
            key=c["env"],c["seed"],c["method"]
            review.need(key not in runs,"Duplicate epoch schedule")
            runs[key]=x["epochs"]
    epochs=np.asarray([[[runs.pop((e,t,m)) for m in ("ph","free","lowrank","gru")]
                        for t in review.CHANGED] for e in review.ENVS],dtype=np.int64)
    review.need(not runs,"Unexpected training receipts")
    streams=registry["streams"]
    batch=np.array([[[list(bytes.fromhex(v[f])) for f in ("initial","forcing","noise")]
                    for v in streams[name]] for name in review.RULES],dtype=np.uint8)
    review.receipts(epochs,batch)
    return dict(epochs=epochs,inputs=batch)


def build(results,out):
    a=results/"wave10_archive"
    dp,ep=a/"dev_streams",a/"cg_epochs"
    d,tasks=dev.collect(dp)
    sample,z=pilot(dev.checked(results,d,tasks)[0],tasks)
    raw,plan=cg.collect(ep)
    bank=cg.checked(raw,plan)[0]
    blocks=external(a/"cg_blocks",bank)
    schedules=receipts(bank,d["inputs"])
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory() as work:
        folder=Path(work)
        (folder/"seeds.py").write_bytes(Path(review.__file__).read_bytes().replace(b"\r\n",b"\n"))
        (folder/"README.md").write_text(README,encoding="utf8",newline="\n")
        for source,names in ((dp,("changes","endpoints","first_events","discordance")),
                             (ep,("decisions","events","paired"))):
            for k in names:
                name=k+".csv"
                (folder/name).write_bytes((source/name).read_bytes().replace(b"\r\n",b"\n"))
        write_arrays(folder/"trials.npz",dict(external=blocks,pilot=sample,zero=z,**schedules))
        write_packet(folder,out)
    print(out.name,out.stat().st_size)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"output/review/seeds-audit.zip")
    args=p.parse_args()
    build(args.results,args.out)
