#!/usr/bin/env python3
"""Registered, paired summaries for Wave 10 development and intervention panels."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm.wave10.recipes import FIXED, TRAIN, recipe
from pde_wm.wave10.records import rate_ci_power
from pde_wm.wave10.study import Book, write_csv

INTERNAL = ("ks","jets","turb")
DS = (42,202709)
# Every tuple of jobs in a block must be present. No score-dependent censoring.
BLOCKS = ("standard","observer","stress","transfer","physical","action","feedback","withdraw","grid","law","force",
          "projection","loads","harmonic","continuation","harmonicpilot","kfpilot")
PHASES = dict(standard=("development","short"), observer=("panel_dev","panel_short","fir_panel"),
              stress=("stress_base","panel_stress","panel_dev"), transfer=("transfer","panel_transfer","development","panel_dev"),
              physical=("physical",), action=("noact_panel","work_audit"),
              feedback=("feedback_screen",), withdraw=("switch",),
              grid=("grid_baseline","grid_test"),law=("panel_cpu","matched_law","development"),
              force=("force_screen","force_oracle"),projection=("force_cross",),loads=("load_test",),
              harmonic=("harmonic_baseline","harmonic_test"),continuation=("continuation_test","fir_panel","panel_dev"),
              harmonicpilot=("harmonic_pilot",),kfpilot=("continuation_pilot",))
CPU_ZERO = ("zero","linear","zero_res","dmdc")


def tasks(block):
    for phase in PHASES[block]:
        if block=="force":
            yield phase, list(recipe(phase,["turb","jets"],DS,[101,102]))
        elif block in ("projection","loads","harmonic","harmonicpilot"):
            yield phase,list(recipe(phase,["jets","turb"],DS))
        elif block == "feedback":
            yield phase, list(recipe(phase,["turb"],[42]))
        elif block=="transfer":
            yield phase,list(recipe(phase,INTERNAL,[202709]))
        elif block=="grid":
            yield phase,list(recipe(phase,INTERNAL,DS))
        else:
            rows = list(recipe(phase, INTERNAL, DS))
            if block=="continuation" and phase=="fir_panel":
                rows=[c for c in rows if c["horizon"]==500]
            if block=="stress" and phase=="panel_dev":
                rows = [c for c in rows if c["schedule"]=="drift"]
            if block in ("standard","observer"):
                rows += list(recipe(phase, ["legacy"], [42]))
            if block=="law" and phase=="development":
                rows = [c for c in rows if c["schedule"] != "drift"]
            yield phase, rows


def base_label(c):
    opt = c["mode"]
    return c["method"]+("_fixed" if opt=="fixed" else "")


def condition(c):
    if "mask" in c:
        return c["mask"]
    if "noise_std" in c:
        return "noise"+str(c["noise_std"])
    if "intensity" in c:
        return "velocity"+str(c["intensity"])
    if c.get("mode")=="no_history" or (c.get("arms") and c["arms"][0][3]=="reset"):
        return "no_history"
    return c.get("sensors","default")


def describe(block,phase,c):
    typ = c["kind"]
    layout = condition(c)
    if block=="stress" and phase=="panel_dev":
        layout = "velocity1.0"
    if block == "transfer":
        layout = "frozen" if c.get("train_ds")==42 else "refit"
    if block=="force":
        layout = "oracle" if typ=="physical" else "estimated"
    if block=="action":
        layout = "quarter" if phase=="work_audit" else "half"
    if block=="withdraw":
        layout = c["target"]
    if block=="feedback":
        layout = c["arms"][0][1]+"_"+c["arms"][0][0]
    backend = "cpu" if typ=="eval" or c.get("match_cpu") else "bw"
    return "/".join((block,c["env"],c["schedule"],backend,layout))


def arm_label(tag):
    if tag=="zero":
        return tag
    return tag.removesuffix("_history")


def add(book,block,phase,c,panels):
    suite = describe(block,phase,c)
    m = book.raw[c["experiment_id"]]["metrics"]
    if c["kind"]=="eval":
        name = base_label(c)
        if phase=="matched_law":
            name += "_work_"+str(c["scale"])
        # CPU panels and the original zero evaluation share a single untreated arm.
        # Group rejects any difference in scenario IDs or horizon-by-horizon outcomes.
        book.add(suite+"/"+name,c,repeat=block=="law" and name=="zero")
        panels[suite].add(name)
        return
    for tag in m["rows"]:
        name = tag
        if c["kind"]=="panel":
            name = arm_label(tag)
        elif c["kind"]=="switch":
            name = "cut"+tag
        seed = 42 if tag=="zero" or name.startswith("fir_") else c.get("seed",42)
        book.add(suite+"/"+name,c,arm=tag,seed=seed,repeat=name=="zero" or
                 (block=="projection" and name=="contrast_extended_0.25_forcing_span"))
        panels[suite].add(name)


def links(block,names):
    pairs = []
    if block in ("standard","stress","grid","harmonic"):
        pairs += [("ph","linear"),("ph","free"),("ph","gru"),("ph","lowrank"),("ph","zero_res"),
                  ("ph","dmdc"),("free","linear"),("linear","dmdc"),("gru","linear")]
        pairs += [(m+"_fixed",m) for m in ("ph","linear","free","gru")]
        pairs += [("ph_fixed","linear_fixed"),("ph_fixed","free_fixed"),("ph_fixed","gru_fixed")]
    if block in ("observer","grid","stress","action"):
        for cov,s in itertools.product(("offline","extended","noact"),(".25",".5")):
            suffix = "_"+cov+"_0"+s
            tail = "_reset" if any(k.endswith("_reset") for k in names) else ""
            for a,b in [("contrast","state"),("contrast","direct"),("contrast","rank"),
                        ("direct","state"),("rank","state"),("contrast","fir"),("direct","fir"),
                        ("state","fir")]:
                pairs.append((a+suffix+tail,b+suffix+tail))
        for a in ("state","contrast","direct","rank","fir"):
            for cov in ("offline","extended","noact"):
                pairs.append((a+"_"+cov+"_0.5",a+"_"+cov+"_0.25"))
            for s in ("0.25","0.5"):
                p = a+"_extended_"+s
                pairs += [(p,a+"_offline_"+s),(p,a+"_noact_"+s),(p,p+"_noact")]
    if block=="force":
        for name in sorted(names-{"zero","work_025","contrast_extended_0.25"}):
            ref = "work_025" if "work_025" in names else "contrast_extended_0.25"
            pairs.append((name,ref))
        pairs += [("contrast_extended_0.25_forcing_span","contrast_extended_0.25_matched_norm"),
                  ("contrast_extended_0.25_forcing_span","contrast_extended_0.25_random_span")]
    if block=="projection":
        ref = "contrast_extended_0.25_forcing_span"
        pairs += [(ref,n) for n in sorted(names-{ref})]
        for s in ("0.125","0.25","0.5"):
            for obj in ("state","direct","fir"):
                pairs.append((f"contrast_extended_{s}_forcing_span",f"{obj}_extended_{s}_forcing_span"))
            pairs.append((f"direct_forcing_{s}_forcing_span",f"direct_extended_{s}_forcing_span"))
    if block in ("continuation","kfpilot"):
        for cov,s in itertools.product(("extended","offline"),("0.25","0.5")):
            k=f"kf_joint_{cov}_{s}"
            for obj in ("kf_state","direct","fir","state","contrast"):
                pairs.append((k,f"{obj}_{cov}_{s}"))
            pairs.append((k,"zero"))
            if cov=="extended":
                for m in ("kf_state","kf_joint"):
                    pairs.append((f"{m}_extended_{s}",f"{m}_offline_{s}"))
    if block in ("harmonic","harmonicpilot"):
        for m in ("state","contrast","direct","fir"):
            n = m+"_extended_0.25"
            pairs += [(n+"_forcing_span",n),(n,"zero"),(n+"_forcing_span","zero")]
        for x in ("","_forcing_span"):
            for a in ("direct","state","fir"):
                pairs.append(("contrast_extended_0.25"+x,a+"_extended_0.25"+x))
    if block in ("loads","harmonic","harmonicpilot"):
        for s in ("0.25","0.5","1.0"):
            a,b,c = f"load_filter_forcing_{s}_forcing_span",f"direct_forcing_{s}_forcing_span",f"contrast_extended_{s}_forcing_span"
            pairs += [(a,b),(b,c),(a,c),(a,"zero"),(b,"zero")]
    if block=="law":
        for s in ("0.25","0.5"):
            ref = "contrast_extended_"+s
            for obj in ("contrast","state","direct","fir"):
                a = obj+"_extended_"+s
                pairs += [(a,obj+"_offline_"+s),(ref,a)] if a!=ref else [(a,obj+"_offline_"+s)]
                for m in ("linear","free","gru","ph"):
                    pairs += [(a,m+"_work_"+s),(a,m+"_fixed_work_"+s)]
            for m in ("linear","free","gru","ph"):
                pairs += [(ref,m),(ref,m+"_fixed"),(m+"_work_"+s,m),(m+"_fixed_work_"+s,m+"_fixed")]
            pairs += [(ref,"dmdc"),(ref,"lowrank"),(ref,"zero")]
    if block=="withdraw":
        pairs += [("cut"+str(b),"cut"+str(a)) for a,b in zip((0,10,50,100,250),(10,50,100,250,500))]
        pairs += [("cut"+str(i),"cut0") for i in (50,100,250,500)]
    elif block=="physical":
        pairs += [(a,"zero") for a in names if a!="zero"]
        pairs += [("free_05","work_05"),("gradient","work_05"),("work_05","work_025")]
    if block=="observer":
        pairs += [(f"{m}_extended_{s}","zero") for m in ("contrast","direct","state","fir")
                  for s in ("0.25","0.5")]
    return sorted({(a,b) for a,b in pairs if a in names and b in names})


def register(results, blocks=BLOCKS):
    plans = [(b,phase,specs) for b in blocks for phase,specs in tasks(b)]
    all_rows = [c for b,p,specs in plans for c in specs]
    book = Book(results,["dev_"+e for e in (*INTERNAL,"legacy")],all_rows)
    panels = defaultdict(set)
    for block,phase,specs in plans:
        for c in specs:
            add(book,block,phase,c,panels)
    # Register all refitted panels before resolving comparisons to the frozen models.
    for suite, names in sorted(panels.items(), key=lambda x: (x[0].endswith("/frozen"),x[0])):
        block, env, schedule, backend, layout = suite.split("/")
        ds = [202709] if block=="transfer" else [42] if env=="legacy" or block=="feedback" else DS
        horizons = [20 if env=="ks" else 16] if schedule in ("id","ood") else [20,100,500]
        if block in ("physical","action","feedback","grid","transfer","withdraw"):
            horizons = [20,500] if block in ("grid","physical","feedback") else [500]
        for arm in sorted(names):
            key = suite+"/"+arm
            fixed = arm in CPU_ZERO or arm.startswith(("fir_","linear_","load_filter_","kf_")) or block=="physical"
            if block=="force" and layout=="oracle":
                fixed = True
            labels = [42] if fixed else [101] if block in ("feedback","harmonicpilot") else [101,102] if block=="force" else TRAIN
            book.align(key,horizons,ds,labels)
        for h in horizons:
            if block == "transfer" and layout=="frozen":
                ref = suite.removesuffix("frozen")+"refit"
                for name in sorted(names-{"zero"}):
                    book.pair(f"{suite}/{name}/h{h}",f"{ref}/{name}/h{h}")
            elif block!="transfer":
                for a,b in links(block,names):
                    book.pair(f"{suite}/{a}/h{h}",f"{suite}/{b}/h{h}")
    for suite,names in sorted(panels.items()):
        block,env,sch,device,layout=suite.split("/")
        if device!="bw":
            continue
        if block=="grid" and layout=="task_grid":
            alternatives=("state_grid","random_grid")
        elif block in ("harmonic","harmonicpilot") and layout in ("cosine_grid","sufficient_grid"):
            alternatives=("sine_grid",) if layout=="cosine_grid" else ("sine_grid","cosine_grid")
        elif block=="loads" and layout=="task_grid":
            alternatives=("default",)
        else:
            continue
        for other in alternatives:
            ref=suite.rsplit("/",1)[0]+"/"+other
            for name in sorted((names & panels[ref])-{"zero"}):
                book.pair_design(f"{suite}/{name}/h500",f"{ref}/{name}/h500")
    return book


def power(book):
    rows = []
    for name,(a,b,_) in sorted(book.pairs.items()):
        if not (a.startswith("observer/") and a.endswith("/h500")):
            continue
        u, v = book.inputs[a],book.inputs[b]
        with np.errstate(invalid="ignore"):
            proj = rate_ci_power(u.gain-v.gain)
        if proj is not None:
            rates = {f"mde_d{t['datasets']}_s{t['seeds']}_n{t['trajectories']}": t["mde_80_pct"]
                     for t in proj["targets"]}
            rows.append(dict(pair=name,effect=proj["estimate"],se=proj["development_se"],**rates,**proj["variance"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path)
    ap.add_argument("--blocks",nargs="+",choices=BLOCKS,default=list(BLOCKS))
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--smoke",action="store_true")
    args = ap.parse_args()
    if args.smoke and args.out is None:
        raise ValueError("Choose a scratch output for smoke tests")
    out = args.out or args.results/"wave10_archive"/"development"
    book = register(args.results,args.blocks)
    result = book.compute(args.workers, B=16 if args.smoke else 20000)
    result["blocks"] = args.blocks
    book.save(out,result)
    write_csv(out/"power.csv",power(book))
    print(json.dumps({"jobs":result["jobs"], "arms":len(book.groups),
                      "endpoints":len(book.inputs),"contrasts":len(book.pairs)}))


if __name__=="__main__":
    main()
