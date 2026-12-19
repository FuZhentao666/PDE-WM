"""Audit random seed assignments for held-out studies and the Turb calibration screen.

A seed assignment check cannot establish independence of pseudorandom draws.
We conservatively check all Torch generator numbers in the same namespace.
ControlGym reset seeds are consumed by NumPy and checked separately.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

BASE=100_000_000+42*40_000+101*100
RULES=("original","drive","sample")
PANELS=(("direct","policy1"),("direct","policy8"),("direct","scratch8"),("direct","onpolicy"),
        ("state","policy8"),("state","joint8"),("contrast","policy8"),("contrast","joint8"))
SCALES=(.1,.25,.5,.75)
DEV="536d8e48abdde554018af415c83b9640bf663e45"
SRC="8cbbbdc5e5f99423448892174a7a355e18ee13dac68868c13c7a9b7323413ccb"


def need(test,why):
    if not test:
        raise ValueError(why)


def seeds(rule,k):
    need(rule in RULES and type(k) is int and 0<=k<32,"Unknown development stream")
    sample,drive=BASE+k,BASE+k+17
    if rule=="drive" and k<15:
        drive=BASE+49+k
    if rule=="sample" and k>=17:
        sample=BASE+64+k-17
    return sample,drive


def aliases(rule):
    a,b=zip(*(seeds(rule,k) for k in range(32)))
    common=set(a)&set(b)
    return [dict(seed=k,forcing_batch=b.index(k),sample_batch=a.index(k)) for k in sorted(common)]


def generator_states():
    """Probe actual generator initialization. No production field, fit or panel is needed."""
    import torch
    rows=[]
    for rule in RULES:
        fingerprints={}
        for k in range(32):
            for name,number in zip(("sample","drive"),seeds(rule,k),strict=True):
                a=torch.Generator(device="cpu").manual_seed(number).get_state()
                key=hashlib.sha256(a.numpy().tobytes()).hexdigest()
                need(fingerprints.setdefault(key,number)==number,"Different seeds generated an identical state")
        rows.append(dict(rule=rule,entries=64,distinct_state_count=len(fingerprints),conflicts=aliases(rule)))
        need(len(fingerprints)==64-len(aliases(rule)),"Generator state alias mismatch")
    return rows


LABELS=tuple(1000+t for t in (211,223,227,229,233,239,241,251))
EXTERNAL=LABELS[:5]
MODELS=("ph","free","lowrank","gru")
ENVS=("cg_burgers","cg_ac","cg_ks")


def epoch(t,e,repair=False):
    need(1<=e<=60,"Epoch number outside original training schedule")
    return 200_000_000+t*1000+e if repair and t in LABELS and e<60 else 50_000+t+1000*e


def ranges(repair=False):
    """Group contributions by unique random role, collapsing the specified common random numbers."""
    from scripts.wave10_report_tables import DATASETS,TRAIN
    from pde_wm.wave10 import replication,external as control,external_confirm as cg
    from pde_wm import wave10_phase as p,wave10_return_study as r,wave10_signed_replay as a
    from pde_wm import wave10_cg_blocks as ext,wave10_veto as v,wave10_persistence as h
    from scripts.run_wave10_ks_blocks import BLOCKS as KS
    groups=[]
    def add(family,key,role,first,last=None,step=1,engine="torch"):
        end=first if last is None else last
        need(first>=0 and end<2**32 and end>=first and (end-first)%step==0,"Bad seed range")
        groups.append(dict(engine=engine,study=family,group=str(key),role=role,
                           first=first,last=end,step=step,count=(end-first)//step+1))

    for k in (20301,20302,62019,960010):
        add("fixed",k,"algorithm",k)
    def test(group,d,q,forced):
        add(group,d,"dataset_or_initial",d)
        add(group,d,"sensor_noise",q)
        if forced:
            add(group,d,"forcing",q+17)
    def teacher(family,d,forced):
        s=5_000_000+100*d
        add(family,d,"teacher_sampling",s,s+7)
        if forced:
            add(family,d,"teacher_forcing",s+17,s+24)
    def fit(family,t,regular):
        add(family,t,"initialization",t)
        add(family,t,"observer_updates",8_000_000+10_000*t,8_000_000+10_000*t+799)
        if regular:
            if repair and t in LABELS:
                add(family,t,"new_model_epochs",epoch(t,1,True),epoch(t,59,True))
                add(family,t,"model_epochs",epoch(t,60))
            else:
                add(family,t,"model_epochs",epoch(t,1),epoch(t,60),1000)

    test("dev_screen",42,740042,True)
    teacher("dev_screen",42,True)
    fit("dev_screen",101,False)
    add("dev_screen",101,"screen_pool",BASE,BASE+78)
    for d in DATASETS:
        test("crossed",d,d+740000,True)
        teacher("crossed",d,True)
    for t in TRAIN:
        # ControlGym crossed fits use the first five labels of this set.
        fit("crossed",t,True)
    need(tuple(cg.TRAIN_SEEDS)==tuple(TRAIN[:5]) and tuple(1000+t for t in TRAIN)==LABELS,
         "Changed shared external labels")
    for name,blocks,force in (("replication",replication.BLOCKS,True),("ks_blocks",KS,False)):
        for d,t in blocks:
            test(name,d,d+740000,force)
            teacher(name,d,force)
            fit(name,t,not force)
    for name,trial in (("return",r.BLOCKS),("veto",v.BLOCKS),("persistence",h.BLOCKS)):
        need(tuple(x[:2] for x in trial)==replication.BLOCKS,"Reused source pairing changed")
        for _,_,d,q in trial:
            test(name,d,q,True)
    for name,trial in (("phase",p.EVALUATION),("signed_replay",a.EVALUATION)):
        need(len(trial)==32,"Missing evaluation draws")
        for d,q in trial.items():
            test(name,d,q,True)
    for name,blocks in (("cg_crossed",[(d,None) for d in cg.DATA_SEEDS]),("cg_blocks",ext.BLOCKS)):
        for d,t in blocks:
            if t is not None:
                fit(name,t,True)
            for env in control.ENV_IDS:
                for split,n in (("train",control.TRAIN_SIZE),("val",control.VAL_SIZE),("test",256)):
                    reset,act,noise=control._seeds(env,d,split,n)
                    key=f"{env}_{d}_{split}"
                    need(reset.tolist()==list(range(int(reset[0]),int(reset[0])+n)),"Unordered reset seeds")
                    add(name,key,"reset",int(reset[0]),int(reset[-1]),engine="numpy_reset")
                    add(name,key,"sensor_noise",noise)
                    if split!="test":
                        add(name,key,"action",act)
    return groups


def inventory(groups,known=False):
    seen={}
    hits=[]
    totals={}
    for g in groups:
        stream=seen.setdefault(g["engine"],{})
        nums=range(g["first"],g["last"]+1,g["step"])
        need(g["count"]==len(nums) and 0<=nums[0]<=nums[-1]<2**32,"Unexpected seed range")
        key=(g["study"],g["group"],g["role"])
        for n in nums:
            if n in stream:
                previous=stream[n]
                if (known and previous[0]=="crossed" and key[0]=="cg_blocks" and
                        previous[2]==key[2]=="model_epochs" and int(key[1]) in LABELS and
                        int(key[1])-int(previous[1])==1000):
                    hits.append(n)
                else:
                    raise ValueError(f"Duplicate generator {n} for {previous} and {key}")
            stream[n]=key
        count=totals.setdefault(g["study"],{})
        count[g["engine"]]=count.get(g["engine"],0)+len(nums)
    torch=set(seen.get("torch",{}))
    official=set(seen.get("numpy_reset",{}))
    if known:
        need(sorted(hits)==sorted(epoch(t,j) for t in LABELS for j in range(1,60)),"Missing known overlaps")
    return dict(distinct={k:len(x) for k,x in seen.items()},by_study=totals,prior_overlaps=len(hits),
                common_integers_across_engines=len(torch&official))


def permutations():
    """Recreate epoch index orders. Network operations use a separate downstream state."""
    import torch
    from torch.utils.data import DataLoader
    def order(seed):
        torch.random.default_generator.manual_seed(seed)
        batches=DataLoader(torch.arange(160),batch_size=32,shuffle=True)
        values=[i for group in batches for i in group.tolist()]
        need(sorted(values)==list(range(160)),"Incomplete sampler order")
        return hashlib.sha256(bytes(values)).hexdigest()
    records=[]
    with torch.random.fork_rng(devices=[]):
        for t in LABELS:
            for e in range(1,60):
                early=epoch(t-1000,e+1)
                original=epoch(t,e)
                revised=epoch(t,e,True)
                need(early==original and revised!=early,"Epoch schedule drift")
                observed=order(original)
                fixed=order(revised)
                need(order(early)==observed and fixed!=observed,"Unexpected match in 160-sample order")
                records.append(dict(earlier_label=t-1000,earlier_epoch=e+1,later_label=t,later_epoch=e,
                                    previous_external=int(t in EXTERNAL),original=original,repair=revised,
                                    original_160_order=observed,repair_160_order=fixed))
    need(len({r[k] for r in records for k in ("original_160_order","repair_160_order")})==944,
         "Unexpected duplicate minibatch order")
    return records


def actual(a):
    """Verify training assignments on all the affected source shards, before inspecting votes."""
    from scripts.wave10_report_tables import DATASETS,TRAIN
    from pde_wm.wave10.external_confirm import DATA_SEEDS,TRAIN_SEEDS
    from pde_wm.wave10_cg_blocks import BLOCKS
    def verify(index,key,fit):
        e,d,t,m=key
        need(t==fit["seed"] and fit["dataset_seed"]==d and fit["epochs"]==60 and
             fit["train_stream_seed"]==50000+t and fit["batch_size"]==32 and key not in index,
             "Unrecognized fit or training stream")
        index[key]=fit["state_id"]
    old={}
    for e in ("ks","jets","turb"):
        for d in DATASETS:
            with gzip.open(a/f"records/confirm_{e}_{d}_inputs.jsonl.gz") as f:
                for line in f:
                    if b"train_stream_seed" not in line:
                        continue
                    v=json.loads(line)
                    c=v["configuration"]
                    if c["kind"]=="train" and c["method"] in MODELS:
                        verify(old,(c["env"],c["ds"],c["seed"],c["method"]),v["metrics"])
    need(set(old)=={(e,d,t,m) for d in DATASETS for t in TRAIN for m in MODELS for e in ("ks","jets","turb")},
         "Missing prior internal epoch records")
    cg_old,cg_new={},{}
    for folder,name,group in [("external_confirm","records",cg_old),*(("cg_blocks",e,cg_new) for e in ENVS)]:
        with gzip.open(a/f"{folder}/{name}.jsonl.gz") as f:
            for line in f:
                if b"train_stream_seed" not in line:
                    continue
                v=json.loads(line)["data"]
                c=v["task"]
                if c["stage"]=="train" and c["method"] in MODELS:
                    verify(group,(c["env"],c["ds"],c["seed"],c["method"]),v["training"])
    need(set(cg_old)=={(e,d,t,m) for d in DATA_SEEDS for t in TRAIN_SEEDS for m in MODELS for e in ENVS}
         and set(cg_new)=={(e,d,t,m) for d,t in BLOCKS for m in MODELS for e in ENVS},
         "Missing external epochs")
    return dict(crossed=len(old),cg_crossed=len(cg_old),cg_blocks=len(cg_new),
                later_fits_prior_external=sum(t in EXTERNAL for _,_,t,_ in cg_new),
                later_fits_prior_internal=sum(t in LABELS for _,_,t,_ in cg_new))


def intervals(events,signs):
    """No imputation or exclusion. Bound arbitrary vote changes on exactly the affected labels."""
    src={}
    for r in events:
        i=(r["env"],r["first"],r["second"])
        t=int(r["label"])
        need(t not in src.setdefault(i,{}) and r["win"] in ("0","1"),"Repeated trial")
        src[i][t]=int(r["win"])
    rows=[]
    for r in signs:
        key=(r["env"],r["first"],r["second"])
        counts=src.pop(key)
        hits=sum(counts.values())
        need(hits==int(r["wins"]) and set(counts)==set(range(1201,1264,2)) and
             int(r["passes"])==int(hits>=26),"Original external vote changed")
        affected=not {"ph","ph.fixed","free","gru","lowrank"}.isdisjoint(key[1:])
        for scope,labels in (("external",EXTERNAL),("any",LABELS)):
            exposed=set(labels) if affected else set()
            wins=sum(counts[t] for t in exposed)
            low=hits-wins
            high=low+len(exposed)
            rows.append(dict(env=key[0],first=key[1],second=key[2],scope=scope,original=hits,
                             exposed=len(exposed),exposed_wins=wins,low=low,high=high,
                             possible_change=int(low<26<=high)))
    need(not src and len(rows)==108 and sum(r["exposed"]>0 for r in rows)==36,"Missing direction")
    return rows


def save(results,folder):
    a=results/"wave10_archive"
    def read(name):
        with (a/"cg_blocks"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    groups=ranges()
    info=dict(original=inventory(groups,True),separated=inventory(ranges(True)))
    rows=generator_states()
    need([x["distinct_state_count"] for x in rows]==[49,64,64],"Unrecognized overlap pattern")
    bounds=intervals(read("events"),read("sign_tests"))
    orders=permutations()
    info.update(screen=rows,fits=actual(a),epoch_pairs=len(orders),
                shared_160_orders=sum(r["previous_external"] for r in orders),
                possible_vote_changes={k:sum(x["possible_change"] for x in bounds if x["scope"]==k)
                                       for k in ("external","any")})
    folder.mkdir(parents=True,exist_ok=True)
    for name,records in (("generator_ranges",groups),("generator_repaired",ranges(True)),
                         ("epoch_overlaps",orders),("exposed_votes",bounds)):
        with (folder/(name+".csv")).open("w",encoding="ascii",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    (folder/"streams.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n",encoding="ascii",newline="\n")
    print(info["original"],"screen states",[x["distinct_state_count"] for x in rows])
    print(info["fits"],info["shared_160_orders"],info["possible_vote_changes"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path)
    opts=ap.parse_args()
    save(opts.results,opts.out or opts.results/"wave10_archive/streams")
