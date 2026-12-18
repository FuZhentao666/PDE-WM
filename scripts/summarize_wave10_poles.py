"""Development summaries without treating repeated gains as independent draws."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_wave10_poles import verify,require,read,DEST
from pde_wm.wave10.common import ident
from pde_wm.wave10.records import timed_flag
from pde_wm.wave10.study import write_csv
from pde_wm.wave10_batch_stats import path_metrics,paired_metrics,complete_mean

TIMES = (20,50,100,200,500)
EVENTS = ("first_large","first_clip","first_lock","first_excess","first_physical","first_nonfinite","first_readout")
PAIRS = (("lead","perp"),("lead","g120"),("lead","high_out_low_return"),("lead","g80"),
         ("high_out_low_return","g120"),("g80","low_out_high_return"),("high_out_low_return","g80"),
         ("g120","low_out_high_return"),("high_out_low_return","none"),("double_capped","double"),
         ("double_capped","base"),("g90","base"),("g90","onehalf"),("g90","g99"),("g90","g101"))


def rows_at(row,h,n,extra=None):
    info = row["by_horizon"][str(h)]
    cost,zero,state,effort = (np.array(info[k],float) for k in ("raw_cost","zero_cost","state_cost","action_cost"))
    require(all(x.shape==(n,) for x in (cost,zero,state,effort)),"Unbalanced costs")
    bad = timed_flag(row["first_readout"],h)|~np.isfinite(state)|~np.isfinite(effort)
    if h==500:
        for k in ("norm_by_start","leading_mean","leading_abs","leading_rms"):
            if k in row:
                value = np.array(row[k],float)
                require(value.shape==cost.shape,"Incomplete action diagnostic")
                bad |= ~np.isfinite(value)
    if extra is not None:
        bad |= extra
    return path_metrics(cost,zero,state=state,effort=effort,physical=timed_flag(row["first_physical"],h),
                        numerical=timed_flag(row["first_nonfinite"],h),other=bad)


def timing(row,check,cap):
    cols = {}
    for k in EVENTS:
        cols[k] = np.array(check[k] if k=="first_excess" else row[k],int)
    x,y = (np.array(check[k],float) for k in ("peak_before","peak_after"))
    require(np.array_equal(y-x>cap*1.01,cols["first_excess"]>0),"Incorrect growth certificate")
    require(all(u.shape==x.shape and ((u==-1)|((u>0)&(u<=500))).all() for u in cols.values()),"Bad event time")
    return cols


def timesummary(cols):
    summary = {}
    for k,x in cols.items():
        y = x[x>0]
        summary[k+"_n"] = len(y)
        summary[k+"_p50"] = float(np.median(y)) if len(y) else None
    for earlier,later in (("clip","excess"),("lock","excess"),("large","excess"),("excess","nonfinite"),
                          ("lock","nonfinite"),("physical","nonfinite")):
        x,y = cols["first_"+earlier],cols["first_"+later]
        pre = (y>0)&(x>0)&(x<y)
        summary[earlier+"_before_"+later] = int(pre.sum())
        summary[earlier+"_lead_"+later] = float(np.median(y[pre]-x[pre])) if pre.any() else None
    return summary


def make(root):
    release = read(root/"coefficients.json")
    require(ident(release["records"])==release["sha256"],"Corrupt coefficient receipt")
    geometry = release["records"]
    tables,changes = [],[]
    merged = defaultdict(list)
    checks = dict(jobs=0,observations=0,readouts=0,actions=0,prefixes=0,finite_growth=0,attempts=0)
    residual = {k:0. for k in ("readout_error","action_error","algebra_error","rounded_error")}
    signatures,across,zero = {},{},{}
    matches = {}
    with (root/"poles.csv").open(encoding="utf-8") as f:
        for item in csv.DictReader(f):
            matches[item["environment"],item["method"],item["arm"]] = item
    for r in verify(root):
        c,m,v = r["configuration"],r["metrics"],r["trace_validation"]
        env,ds,method,refine = c["env"],c["ds"],c["method"],c["refine"]
        setup = geometry[env]
        f = setup["filters"][method]
        q = m["design"]
        require(m["source"]["id"]==setup["source_id"] and q["coefficients"]==f["coefficients"] and
                q["response"]==setup["response"] and q["projector"]==setup["projector"] and
                abs(q["threshold"]-f["threshold"])<1.e-10,"Mismatched coefficients")
        require(m["common"]["input_id"]==ident(m["inputs"]) and m["evaluation_seed"]==740000+ds,
                "Unknown inputs")
        sig = ident(dict(raw=m["inputs"],starts=m["starts"]))
        require(signatures.setdefault((env,ds),sig)==sig and len(set(m["starts"]))==64,"Unpaired sweep")
        require(across.setdefault((env,method),ident(q))==ident(q),"Fitted controller changed between runs")
        checks["jobs"]+=1
        checks["observations"]+=v["rows"]*v["horizon"]
        checks["attempts"]+=len(r["earlier_attempts"])
        head = dict(environment=env,method=method,refine=refine,dataset=ds)
        rows = m["rows"]
        require(set(rows)==set(q["cases"])==set(v["arms"]) and len(rows)==22,"Missing policy")
        for h in TIMES:
            outcomes = {}
            for tag,row in rows.items():
                data = rows_at(row,h,64)
                outcomes[tag] = data
                check = v["arms"][tag]
                info = q["cases"][tag]
                params = matches[env,method,tag]
                require(all(abs(info[k]-float(params[k]))<1.e-8 for k in ("determinant","rho","gain","response_change")),
                        "Changed pole diagnostics")
                excess = timed_flag(check["first_excess"],h)
                tables.append(dict(**head,horizon=h,arm=tag,gain_multiplier=info["gain"],eta=info["gain_ratio"],
                                   radius=info["rho"],determinant=info["determinant"],**data["metrics"],
                                   excess=float(excess.mean()),clip=float(timed_flag(row["first_clip"],h).mean()),
                                   held=float(timed_flag(row["first_lock"],h).mean())))
                if h==500:
                    receipt = check["prefix_balance"]
                    for k in ("readouts","actions"):
                        checks[k]+=check[k]
                    checks["prefixes"]+=sum(j>0 for j in receipt["prefix"])
                    checks["finite_growth"]+=sum(check["finite_steps"])
                    for k in residual:
                        value = check[k] if k in check else max(x for x in receipt[k] if x is not None)
                        residual[k] = max(residual[k],value)
                    merged[env,method,refine,tag].append((ds,data,timing(row,check,v["growth_bound"])))
            for x in outcomes.values():
                require(np.array_equal(x["zero"],outcomes["zero"]["cost"],equal_nan=True),"Changed zero")
            z = ident(rows["zero"]["by_horizon"][str(h)]["raw_cost"])
            require(zero.setdefault((env,ds,refine,h),z)==z,"Zero run changed with predictor")
            for a,b in PAIRS:
                changes.append(dict(**head,horizon=h,left=a,right=b,**paired_metrics(outcomes[a],outcomes[b])))
    overall = []
    for (e,k,f,tag),rows in sorted(merged.items()):
        require(sorted(v[0] for v in rows)==[42,202709],"Incomplete development cohort")
        gather = lambda key:np.concatenate([row[key] for _,row,_ in rows])
        info = path_metrics(gather("cost"),gather("zero"),other=gather("failure"))
        flags = {key:np.concatenate([t[key] for _,_,t in rows]) for key in EVENTS}
        stats = info["metrics"]
        overall.append(dict(environment=e,method=k,refine=f,arm=tag,n=128,
                            **{metric:stats[metric] for metric in ("gain","cost","zero","cvar10","worst10","adverse","invalid","failure")},
                            **timesummary(flags)))
    require(len(overall)==176,"Missing aggregate")
    write_csv(root/"development.csv",tables)
    write_csv(root/"contrasts.csv",changes)
    write_csv(root/"timing.csv",overall)
    (root/"validation.json").write_text(json.dumps(dict(coverage=checks,residual=residual),
                                                    indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(checks,residual)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    make(p.parse_args().root)
