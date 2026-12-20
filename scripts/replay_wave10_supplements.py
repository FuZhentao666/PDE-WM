#!/usr/bin/env python3
"""Replay the auxiliary experiments in addition to the principal simulation archive.

The planning step imports the pinned source trees only to reconstruct their
assigned configurations. It never reads any test outcomes. A full run requires
the simulator dependencies, assigned accelerators and a full repository clone.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import replay_wave10_simulations as core

VERSIONS={
    "alignment":("8841e4e843ec4126927df8a4bb9ab2971586ddc7","75945dac35e8bca4cd174e6a30bb5d94ba811dc3fde0df5e3c621f92492a77b6"),
    "decoder":("c8ccbe4adec99807a623c84b6441640dd30f523e","0040285c974182e58ea44849e342668ad6df7066bcbf58698482bf989fdc2d83"),
    "parity":("c1e89172c233db91ec9b04a91746d03d25005658","86e911c26685b76b607b93d945f3c585e42de220d73136d05818549a54caf922"),
    "moments":("62933f574549c454add74c528e3819128b4f2ecf","848829a0cbfcfd3031c21bbabbdc0dc60c395b7789c1fa420afca7c051866d55"),
    "phase":("1ed890d59dc8c98c4b16c446d6a4826bce6a84a0","9db1b2c07b09f432a694172812b4d10f3c6edb0991878a8da7460cba429a92a4"),
    "poles":("3993a49498dadb9f57cd15b417179195788c8e55","99dbbc6874152331422245a3417c60a268b99feb02ff3c5698a6b8b98305f47f"),
    "pilot":("e981508fba487cd560b239bbaac5745496b517b5","adeedef06cb87096db01cb7f921d90e7be90776cc49900f75dfa9fb5dc111c48"),
    "return":("9b488ea1d0d63212d2957af8394243f862f8ccf3","0b3d9feb3eeedd2a1d56f0c3620465175b10d0df2e113f9ce7ce3be91f9993bd"),
    "step":("2842d8641ef244e7fa2a84a2ad2155c88e1d16bc","8d2b5efec84a7e0b4351cc0d9a198000229e732ef1894f46ae4f7957c1bfa201"),
    "adaptive":("c35b2e59a4ce2237c8a27bb2f272a851c0db4ddb","dc61c68d0d2f6923f724ae751e880338ca5bcec44053ba907db5391a3d0a047d"),
    "precision":("6fb81adfe267b117ef581fd1eab7a08f97a61072","aaa2e98bc2b43e0c5449506ca480cd0f492d78ce78171d11621e64cb949d03e9"),
    "flux":("440db8a554f988d59e2992c9d061ab1c4cc4ada0","84cabd7577fc3cb1aa196bcd3de69b9926bf0a9a8e69f85aa680294abc180027"),
}
VERSIONS["cg_blocks"]=("38026b554d2a25ddaf2b73759d5a387a5077b7d5","f15aed2bcb6ceebd66a57000950f2a18fd895c14945c217b4cd08c683925d009")
VERSIONS["crossflow"]=("6f71fa0c31818a5c8385e069b25b840a671249c1","5d853701da345bc0234702c690bd4bf0bff825ed8adb6dac4846938b77b8dca3")
VERSIONS["kernel"]=("a7719f85263b0206ab97a09812881391d39228ea","f8f0c8e601d0bc7cbde5564584a5ddfa01af0beda3d6d4effe6372a669ed7f64")
VERSIONS["ridge"]=("42cffed64ee9a60a8f0a040f0e147d139140eeeb","c8ef03ef28fe78272d872bb79c356c93ad140421a08a1509d6d3d92b86c5290b")
VERSIONS["ks_blocks"]=("f5b89644d59c02c0e9dd9a086603e469496ad0d0","50165b280647c0317320d523f70082160f61fbde357f0cdb66d6f501ee729d36")
VERSIONS["ks_analytic"]=("266821b437860b39783685cce9e8ca1136939a90","83c33920643c56bdf54fc405cce8d4f015ecf2cdb5d7f8f526a0bb1a5a96443d")
VERSIONS["signed_replay"]=("239bac68adcbfb5ca7ad10fdb415a57a4416437f","f2b2fec8523a27d1312889f0966be2160d9af1f096aeac4b0e0f4b63f4951d34")
# Each tuple gives the historical CLI parameters, output directory and exact count.
SERIES={
    "alignment":("alignment","phase/jobs",[("--phase pilot",8),("--phase development",16)]),
    "decoder":("decoder","phase/probes",[("--refine 2 4",8)]),
    "parity":("parity","phase/geometry",[("--phase development",8)]),
    "moments":("parity","phase/geometry",[("--phase development --kind moments",4)]),
    "phase":("parity","phase/geometry",[("--phase independent --kind all",192)]),
    "poles":("poles","poles/jobs",[("--refine 2 4",16)]),
    "pilot":("return","return/jobs",[("--split pilot --phase fit",2),
                ("--split pilot --phase stress refine utility",6)]),
    "return":("return","return/jobs",[("--split independent --phase train",128),
                ("--split independent --phase fit",64),("--split independent --phase stress refine utility",192)]),
    "step":("step_audit","step/jobs",[("",152)]),
    "adaptive":("substeps","substeps/jobs",[("--phase zero",8),("--phase control",64)]),
    "precision":("substeps","substeps/jobs",[("--phase zero_precision",12),("--phase control_precision",96)]),
    "flux":("flux","flux/jobs",[("--phase zero",4),("--phase baseline dose gain oracle",168)])
}
SERIES["cg_blocks"]=("cg_blocks","cg_blocks/jobs",[("--phase prepare",96),("--phase train",480),
                         ("--phase fir",96),("--phase observer",288),("--phase eval",1152)])
SERIES["crossflow"]=("crossflow","crossflow/jobs",[("--phase development",8),("--phase independent",128)])
SERIES["kernel"]=("kernel","kernel/jobs",[("--phase sensitivity",2),("--phase zero reflect shadow oracle",192)])
SERIES["ridge"]=("ridge","ridge/jobs",[("--phase calibration",2),("--phase planning joint",196)])
SERIES["ks_blocks"]=("ks_blocks","ks_blocks/jobs",[
    ("--phase draw",32),("--phase prepare",32),("--phase train",288),("--phase teach",256),
    ("--phase observer",96),("--phase fir",32),("--phase derivative",32),
    ("--phase feedback",32),("--phase eval",2496)])
SERIES["ks_analytic"]=("ks_analytic","ks_analytic/jobs",[("--phase development",2),("--phase independent",32)])
SERIES["signed_replay"]=("signed_replay","signed_replay/jobs",[("",64)])
VERSIONS["persistence"]=("de1c1fc6265f784e711ec3a9ae4b6a01d26b98b8","c7eae06830d2fe3cd715f5e7c5cd06f75c9c21ba45d0fce1e9c73e3f5e6be630")
SERIES["persistence"]=("persistence","persistence/jobs",[("",96)])
VERSIONS["resolution"]=("e188561db6545dcb4ca64ef1208ad2ade438fc65","b10edfab97f656c0805dc7db80187030997e46b0f6948d61e7c132d63971f531")
SERIES["resolution"]=("resolution","resolution/jobs",[("",192)])
# Preserve the original ledger and its fingerprint. The later study has a separate receipt.
FOLLOWUP=("59dbe0b00d0edb15bbca687d787563331d2de01f","7b578e967bc0a098fea04cb8bdc10700b99b6b3cd8fe24b22a5e8a4b9e522500")
SHEAR=("b1ea54466e3d0fb0cbd7cdce34669450e4c89cff","3ea8ce13198f6c4e62cafe87109580d8597b739e6a6acf904302b7ebf952d6f5")
MARGIN=("e1375849004c0da2dc41d379942bdef86ee34db1","4cdd259c885ad99cb7989cef9ce5e166bd3232ef64c2355c3f370b73e93bf1c7")
CHARGE_INPUT="f50945c12d97e6974ca2490df273e7a2a6109b9bc5d38a42ab9af0b8af19edfb"
CHARGE=("5a8c42b7be7c08396069a514027314dcfbfdf4f2","098a13de0cb6e66bedfebbfa4f3ced9c90204a132a02504b571c5558abc8c537")
JETS_PRECISION=("23c9c782a27f1851a48bc0fb576a59e3d268b043","9107ff9a6c0d18831f7ad698d68bd68d9b892d163dccb106f3cf65285310e767")
JETS_PLAN="9eb9ddc8be68bff3c32c6dab5e7c02f1c6ecc6e75ed6ae012875d11174cdbaff"
CG_VETO=("2b68b2393e870ee4ba74ea11b99f57a22aef0783","acd56a95c342509b747ac23c5300cb80dab436594a4c821a39cce4355024c3b3")
CG_VETO_PLAN="8a03829746a586aabaa43e40b3068fef507182ec8b1de133d606127a244b1f33"
SOURCES=dict(VERSIONS,cg_veto=CG_VETO,veto=FOLLOWUP,shear=SHEAR,margin=MARGIN,charge=CHARGE,jets_precision=JETS_PRECISION)
BATCHES=dict(SERIES,veto=("veto","veto/jobs",[("",192)]),shear=("shear","shear/jobs",[("",24)]),
             margin=("margin","margin/jobs",[("",192)]),charge=("charge","charge/jobs",[("",192)]))
BATCHES["jets_precision"]=("precision","precision/jobs",[("--stage prepare",320),("--stage evaluate",320)])
BATCHES["cg_veto"]=("cg_overlap","cg_veto/jobs",[("",576)])
COUNT=7470
EXPECTED="60483b0afd1db7b9a706b49e29d766184f26300e67bffec57a48336876d79866"
LOCKS={k:"results/wave10_archive/planning/"+k+"_lock.json" for k in ("phase","return","cg_blocks","ks_blocks","signed_replay","persistence","resolution","veto","shear","margin","charge","jets_precision")}
LOCKS["cg_veto"]="results/wave10_archive/planning/cg_veto_overlap_lock.json"
DOCS={"docs/WAVE10_"+s+"_PREREGISTRATION.md" for s in ("INTERNAL","PHASE","RETURN","CG_BLOCKS","KS_BLOCKS","SIGNED_REPLAY")}
DOCS.update(("docs/WAVE10_PERSISTENCE_PROTOCOL.md","docs/WAVE10_RESOLUTION_PROTOCOL.md","docs/WAVE10_VETO_PROTOCOL.md","docs/WAVE10_SHEAR_PROTOCOL.md",
             "docs/WAVE10_MARGIN_PROTOCOL.md","docs/WAVE10_CHARGE_PROTOCOL.md","docs/WAVE10_JETS_PRECISION.md",
             "docs/WAVE10_CG_VETO_PROTOCOL.md","docs/WAVE10_CG_VETO_INPUT_AUDIT.md"))

PROBE="""
import sys,json,importlib
from pathlib import Path
sys.path.insert(0,sys.argv[1])
k=sys.argv[2]
name=sys.argv[3]
m=importlib.import_module("scripts.run_wave10_"+name)
m.runner.HERE=Path(m.__file__).resolve()
info=m.source()
if k=="jets_precision":
    m.validate()
if k=="phase":
    m.check_pins()
if k in ("return","ks_blocks","signed_replay","persistence","resolution","veto","shear","margin","charge"):
    m.verify_pins()
if k=="cg_blocks":
    m.verify()
def jobs():
    if k=="cg_veto":
        if m.pins()!=m.runner.read(m.PINS):
            raise ValueError("Changed external inputs, source or plan")
        return [list(m.ex.recipes())]
    if k=="jets_precision":
        return [m.roster(stage) for stage in ("prepare","evaluate")]
    if k in ("signed_replay","persistence","resolution","veto","shear","margin","charge"):
        return [list(m.tasks())]
    if k in ("ks_blocks","ks_analytic"):
        return [list(m.tasks(phase)) for phase in m.PHASES]
    if k=="cg_blocks":
        from pde_wm import wave10_cg_blocks as blocks
        return [list(blocks.recipes(stage)) for stage in blocks.STAGES]
    if k=="ridge":
        return [list(m.tasks("calibration")),[r for p in m.PHASES[1:] for r in m.tasks(p)]]
    if k=="kernel":
        return [list(m.tasks("sensitivity")),[r for p in m.PHASES[1:] for r in m.tasks(p)]]
    if k=="crossflow":
        return [list(m.recipe(p)) for p in ("development","independent")]
    if k=="alignment":
        return [list(m.recipe(p)) for p in ("pilot","development")]
    if k=="decoder":
        return [[r for p in (2,4) for r in m.recipe(p)]]
    if k=="parity":
        return [list(m.recipe("development"))]
    if k=="moments":
        return [list(m.recipe("development","moments"))]
    if k=="phase":
        return [[r for p in ("parity","moments") for r in m.recipe("independent",p)]]
    if k=="poles":
        return [list(m.recipe())]
    if k in ("pilot","return"):
        split="pilot" if k=="pilot" else "independent"
        return ([] if k=="pilot" else [list(m.plan(split,"train"))])+[list(m.plan(split,"fit")),
                 [r for p in ("stress","refine","utility") for r in m.plan(split,p)]]
    if k=="step":
        return [list(m.tasks())]
    if k=="flux":
        return [list(m.tasks("zero")),[r for p in ("baseline","dose","gain","oracle") for r in m.tasks(p)]]
    suffix="_precision" if k=="precision" else ""
    return [list(m.tasks(p+suffix)) for p in ("zero","control")]
print(json.dumps([info,jobs()],allow_nan=False,separators=(",",":")))
"""


def require(ok,message):
    if not ok:
        raise ValueError(message)


def pinned_tree(k):
    rev,stamp=SOURCES[k]
    require(re.fullmatch("[0-9a-f]{40}",rev),"Invalid revision")
    core.git("merge-base","--is-ancestor",rev,"HEAD")
    src=core.git("archive","--format=tar",rev,"pde_wm","scripts","docs")
    files={}
    with tarfile.open(fileobj=io.BytesIO(src)) as t:
        for item in t:
            p=item.name
            if item.isdir():
                continue
            require(item.isfile() and re.fullmatch(r"(?:[\w.-]+/)*[\w.-]+",p) and ".." not in p.split("/"),
                    "Unexpected entry in historical source")
            if p in DOCS or p.endswith(".py") and p.startswith(("pde_wm/","scripts/")):
                files[p]=t.extractfile(item).read()
    # The receipt naming a commit was necessarily published after that commit.
    required = {"return":("phase","return"),"crossflow":("phase",),"signed_replay":("return","signed_replay"),
                "resolution":("signed_replay","resolution")}
    for name in required.get(k,(k,) if k in LOCKS else ()):
        loc=LOCKS[name]
        pin=json.loads((ROOT/loc).read_bytes())
        require((pin["git_commit"],pin["source_sha256"])==SOURCES[name],"Invalid source receipt")
        if name==k:
            require(stamp==pin["source_sha256"],"Unexpected study version")
        files[loc]=core.canonical(pin)
    if k=="cg_veto":
        for name,revision in (("cg_blocks",VERSIONS["cg_blocks"][0]),
                              ("cg_veto","b0d0573d826ea6d406985ae844f237ea42364820")):
            loc="results/wave10_archive/planning/"+name+"_lock.json"
            data=core.git("show",rev+":"+loc)
            require(json.loads(data)["git_commit"]==revision,"Unexpected original external source")
            files[loc]=data
    if k in ("persistence","veto","margin","charge"):
        # Preserve the original byte layout of the parent receipts.
        inputs = dict(source="075900e8ea3c4344addde153d12f7dbb782c9d19",
                      signed_replay=VERSIONS["signed_replay"][0])
        if k in ("veto","margin","charge"):
            inputs.update(persistence=VERSIONS["persistence"][0])
        if k in ("margin","charge"):
            inputs.update(veto=FOLLOWUP[0])
        if k=="charge":
            inputs["return"]=VERSIONS["return"][0]
        for name,expected in inputs.items():
            loc="results/wave10_archive/planning/"+name+"_lock.json"
            data=core.git("show",rev+":"+loc)
            require(json.loads(data)["git_commit"]==expected,"Changed parent publication")
            files[loc]=data
    return files


def put(root,rev,files):
    dest=root/"aux_sources"/rev
    require(dest.resolve()==dest,"Source redirection")
    if dest.exists():
        for p in dest.rglob("*"):
            require(not p.is_symlink() and (p.is_dir() or p.relative_to(dest).as_posix() in files),
                    "Unexpected auxiliary source")
    for name,data in files.items():
        path=dest/name
        if path.exists():
            require(path.read_bytes()==data,"Changed replay source")
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
    return dest


def environment(root,rev):
    env=core.environment(root,rev)
    env.pop("ROCR_VISIBLE_DEVICES",None)
    env.pop("CUDA_VISIBLE_DEVICES",None)
    env["HIP_VISIBLE_DEVICES"]="-1"
    return env


def check(k,root,files):
    rev,stamp=SOURCES[k]
    runner,folder,cells=BATCHES[k]
    d=put(root,rev,files)
    result=subprocess.check_output([sys.executable,"-I","-B","-c",PROBE,str(d),k,runner],
                                   cwd=root,env=environment(root,rev))
    source,groups=json.loads(result)
    require(source==dict(git_commit=rev,source_sha256=stamp),f"Source mismatch for {k} {source}")
    for (params,n),jobs in zip(cells,groups,strict=True):
        device={c["device"] for c in jobs}
        require(len(jobs)==n and len(device)==1 and device<={"cpu","cuda"},f"Invalid allocation for {k}")
        yield dict(series=k,source=source,entry=f"scripts/run_wave10_{runner}.py",args=params.split(),
                   folder="outputs/wave10_"+folder,device=device.pop(),jobs=jobs)


def check_assignment(groups):
    seen=set()
    devices=Counter()
    h=hashlib.sha256()
    cells=[(k,runner,folder,params,n) for k,(runner,folder,batch) in SERIES.items() for params,n in batch]
    for group,(k,entry,folder,params,n) in zip(groups,cells,strict=True):
        require(group["series"]==k and group["entry"]==f"scripts/run_wave10_{entry}.py" and
                group["folder"]=="outputs/wave10_"+folder and group["args"]==params.split() and
                len(group["jobs"])==n and {j["device"] for j in group["jobs"]}=={group["device"]},
                "Changed launch group")
        for c in group["jobs"]:
            eid=c["experiment_id"]
            require(eid not in seen and re.fullmatch("[A-Za-z0-9_.-]+",eid) and eid not in (".",".."),
                    f"Repeated or invalid experimental identity {eid}")
            seen.add(eid)
            devices[c["device"]]+=1
            h.update(core.canonical([group["series"],group["source"],c]))
    require(len(seen)==COUNT and devices=={"cpu":5772,"cuda":1698},"Incomplete assignment")
    require(h.hexdigest()==EXPECTED,"Changed assignments")
    return h.hexdigest()


def plan():
    groups=[]
    sources={}
    with tempfile.TemporaryDirectory(prefix="w10_recipes_") as temp:
        for k,(rev,_) in VERSIONS.items():
            files=sources[rev]=pinned_tree(k)
            selected=list(check(k,Path(temp).resolve(),files))
            print(k,rev[:7],sum(len(s["jobs"]) for s in selected),flush=True)
            groups.extend(selected)
    fingerprint=check_assignment(groups)
    print("Assigned",COUNT,fingerprint,flush=True)
    return groups,sources


def veto_plan():
    """Recover the pinned diagnostic in isolation, without reading any outcomes."""
    files = pinned_tree("veto")
    with tempfile.TemporaryDirectory(prefix="w10_veto_") as temp:
        batch, = check("veto",Path(temp).resolve(),files)
    ids = {v["experiment_id"] for v in batch["jobs"]}
    require(len(ids)==192 and batch["device"]=="cuda","Invalid veto schedule")
    print("Additional veto diagnostics",len(ids),FOLLOWUP[0][:7],flush=True)
    return batch,files


def shear_plan():
    files=pinned_tree("shear")
    with tempfile.TemporaryDirectory(prefix="w10_shear_") as temp:
        batch,=check("shear",Path(temp).resolve(),files)
    ids={v["experiment_id"] for v in batch["jobs"]}
    require(len(ids)==24 and batch["device"]=="cuda","Missing shear rotation")
    print("Additional rotation diagnostics",len(ids),SHEAR[0][:7],flush=True)
    return batch,files


def validate_margin(batch,parent):
    old={c["experiment_id"]:c for c in parent["jobs"]}
    jobs=batch["jobs"]
    require(batch["series"]=="margin" and parent["series"]=="veto" and batch["device"]=="cuda"
            and len(jobs)==len({c["experiment_id"] for c in jobs})==len(old)==192 and
            {c["parent"] for c in jobs}==set(old),"Missing one-to-one parent assignment")
    for c in jobs:
        p=old[c["parent"]]
        require(c["n"]==16 and p["n"]==64 and c["subset"]==list(range(16)) and
                all(c[k]==p[k] for k in ("env","ds","seed","train_ds","evaluation","device","horizon",
                                         "scheme","physics","sensors")),"Different parent inputs")


def margin_plan(parent):
    files=pinned_tree("margin")
    with tempfile.TemporaryDirectory(prefix="w10_margin_") as temp:
        batch,=check("margin",Path(temp).resolve(),files)
    validate_margin(batch,parent)
    print("Additional measured margin diagnostics",len(batch["jobs"]),MARGIN[0][:7],flush=True)
    return batch,files


def validate_charge(batch, parent):
    """Match existing fits without duplicating their test panel."""
    jobs = batch["jobs"]
    ref = {(c["env"], c["scheme"], c["ds"]): c for c in parent["jobs"]}
    require(batch["series"] == "charge" and batch["device"] == "cuda" and parent["series"] == "veto"
            and len(jobs) == len({c["experiment_id"] for c in jobs}) == len(ref) == 192,
            "Missing charge assignment")
    keys = set()
    for c in jobs:
        i = c["block"]
        key = c["env"], c["scheme"], i
        base = ref.get((c["env"], c["scheme"], 151081003+487*i))
        require(0 <= i < 32 and key not in keys and base and c["n"] == 16 and
                c["ds"] == 211615303+509*i and c["evaluation"] == 221619811+509*i and
                c["fractions"] == [0., .25, .5, .75, 1.] and c["preview"] == [2, 2, 4, 4]*2 and
                all(c[k] == base[k] for k in ("env", "scheme", "train_ds", "seed", "physics",
                                               "sensors", "horizon", "device")), "Incorrect pulse pairing")
        keys.add(key)
    require({c["block"] for c in jobs[:6]} == {0}, "First block must precede the other assignments")


def charge_plan(parent):
    files = pinned_tree("charge")
    with tempfile.TemporaryDirectory(prefix="w10_charge_") as temp:
        batch, = check("charge", Path(temp).resolve(), files)
    validate_charge(batch, parent)
    print("Additional paired charge diagnostics", len(batch["jobs"]), CHARGE[0][:7], flush=True)
    return batch, files


def validate_precision(groups):
    require(len(groups) == 2, "Incomplete preparation or evaluation")
    flat = []
    for g, stage, device in zip(groups, ("prepare", "evaluate"), ("cpu", "cuda"), strict=True):
        require(g["series"] == "jets_precision" and g["args"] == ["--stage", stage] and
                g["device"] == device and g["folder"] == "outputs/wave10_precision/jobs" and
                g["entry"] == "scripts/run_wave10_precision.py" and
                g["source"] == dict(git_commit=JETS_PRECISION[0], source_sha256=JETS_PRECISION[1])
                and len(g["jobs"]) == 320, "Invalid precision launch")
        for b, c in enumerate(g["jobs"]):
            ds = 17150033+1103*b
            require((c["stage"], c["block"], c["ds"], c["seed"], c["evaluation"], c["device"]) ==
                    (stage, b, ds, 130019+37*b, ds+740000, device), "Changed precision block")
            flat.append(c)
    require(hashlib.sha256(core.canonical(flat)[:-1]).hexdigest() == JETS_PLAN and
            len({c["experiment_id"] for c in flat}) == 640, "Changed Jets protocol")


def precision_plan():
    files = pinned_tree("jets_precision")
    with tempfile.TemporaryDirectory(prefix="w10_refit_") as temp:
        batches = list(check("jets_precision", Path(temp).resolve(), files))
    validate_precision(batches)
    print("Additional matched Jets preparations and evaluations", 640, JETS_PRECISION[0][:7], flush=True)
    return batches, files


def validate_native(batch):
    cfg=batch["jobs"]
    require(batch["series"]=="cg_veto" and batch["args"]==[] and batch["device"]=="cpu"
            and batch["entry"]=="scripts/run_wave10_cg_overlap.py" and batch["folder"]=="outputs/wave10_cg_veto/jobs"
            and batch["source"]==dict(git_commit=CG_VETO[0],source_sha256=CG_VETO[1])
            and len(cfg)==len({c["experiment_id"] for c in cfg})==576
            and hashlib.sha256(core.canonical(cfg)[:-1]).hexdigest()==CG_VETO_PLAN,
            "Changed external veto plan")


def native_plan():
    files=pinned_tree("cg_veto")
    with tempfile.TemporaryDirectory(prefix="w10_native_") as temp:
        batch,=check("cg_veto",Path(temp).resolve(),files)
    validate_native(batch)
    print("Native checks with the original 96 external fit groups",576,CG_VETO[0][:7],flush=True)
    return batch,files


def native_inputs(root,rev,env,slots,lock):
    """Rebuild the parent export from the re-simulation, never from published response data."""
    folder=root/"outputs/wave10_cg_blocks/publicFinal"
    require(folder.resolve()==folder,"Unexpected native parent path")
    script=root/"aux_sources"/rev/"scripts/export_wave10_cg_blocks.py"
    cmd=[sys.executable,"-I","-B","-u",str(script),"--out",str(folder),"--workers",str(slots)]
    if (folder/"manifest.json").exists():
        cmd.append("--verify")
    subprocess.run(cmd,cwd=root,env=env,pass_fds=lock,check=True)


def launch_record(group):
    suffix = "."+group["args"][-1] if group["series"] == "jets_precision" else ""
    return group["series"]+suffix+".jsonl"


def serialize(groups):
    check_assignment(groups)
    return b"".join(core.canonical(group) for group in groups)


def recorded(path):
    with gzip.open(path,"rb") as f:
        groups=[json.loads(v) for v in f]
    check_assignment(groups)
    return groups


def devices(root,cards):
    for k in (-1,*cards):
        env=environment(root,core.BASE)
        env["HIP_VISIBLE_DEVICES"]=str(k)
        command=("import torch; n=torch.cuda.device_count(); "
                 f"expected={int(k>=0)}\n"
                 "if n!=expected: raise ValueError('Check the ROCm allocation')")
        subprocess.run([sys.executable,"-I","-B","-c",command],cwd=root,env=env,check=True)


def verify_jobs(root,group):
    for c in group["jobs"]:
        d=root/group["folder"]/c["experiment_id"]
        require((d/"status.json").is_file() and not (d/"active").exists(),f"Missing job {d.name}")
        v=json.loads((d/"status.json").read_bytes())
        require(v["configuration"]==c and v["status"]=="complete" and not v["failure_reason"]
                and all(v[k]==w for k,w in group["source"].items()),f"Changed or incomplete job {d.name}")


def execute(root,groups,sources,slots,cards,resume,followups=(),history=None):
    require(not root.is_relative_to(ROOT) and (root/"groups.jsonl").is_file(),"Run the main replay first")
    require(slots>=1 and cards and min(cards)>=0 and len(cards)==len(set(cards)),"Allocate distinct cards")
    for p in ("groups.jsonl","aux_sources","auxiliary.jsonl","attempts_auxiliary.jsonl",
              *(group["folder"] for group in groups)):
        name=root/p
        require(name.resolve()==name,"Unexpected redirection")
    extra_precision=[z for z in followups if z["series"]=="jets_precision"]
    if extra_precision:
        validate_precision(extra_precision)
        require(history is not None and history.is_dir(),"Supply the earlier certificates")
    for followup in followups:
        require(followup["series"] in ("veto","shear","margin","charge","jets_precision","cg_veto"),"Unregistered supplement")
        if followup["series"]=="cg_veto":
            validate_native(followup)
        for p in (launch_record(followup),followup["folder"]):
            require((root/p).resolve()==root/p,"Unexpected follow-up redirection")
    cards=cards[:slots]
    devices(root,cards)
    with (root/"groups.jsonl").open("rb") as core_log:
        lock=()
        if os.name=="posix":
            import fcntl
            fcntl.flock(core_log,fcntl.LOCK_EX|fcntl.LOCK_NB)
            lock=(core_log.fileno(),)
        log_rows=[json.loads(x) for x in core_log]
        finished={r["group"]:r for r in log_rows}
        require(all(r["status"]=="complete" for r in finished.values()) and
                sum(r["jobs"] for r in finished.values())==32642,"Incomplete primary simulation")
        payload=serialize(groups)
        proof=root/"auxiliary.jsonl"
        if proof.exists():
            require(resume and proof.read_bytes()==payload,"Use the identical supplementary plan to resume")
        else:
            with proof.open("xb") as f:
                f.write(payload)
        for followup in followups:
            extra=root/launch_record(followup)
            raw=core.canonical(followup)
            if extra.exists():
                require(resume and extra.read_bytes()==raw,"Different diagnostic assignment on resume")
            else:
                with extra.open("xb") as f:
                    f.write(raw)
            groups=[*groups,followup]
        for rev,files in sources.items():
            put(root,rev,files)
        gated=set()
        with (root/"attempts_auxiliary.jsonl").open("ab") as log:
            for i,g in enumerate(groups,1):
                k=g["series"]
                rev=g["source"]["git_commit"]
                env=environment(root,rev)
                cli=[sys.executable,"-I","-B","-u",str(root/"aux_sources"/rev/g["entry"])]
                before_gate = {"cg_blocks":["--phase","prepare"],"ks_blocks":["--phase","draw"]}
                if k=="cg_veto":
                    native_inputs(root,rev,env,slots,lock)
                    subprocess.run([*cli,"--smoke"],cwd=root,env=env,check=True,pass_fds=lock)
                if k=="jets_precision":
                    env["WAVE10_PRECISION"]="outputs/wave10_precision"
                    if g["device"]=="cuda":
                        subprocess.run([*cli,"--clear","--history",str(history)],cwd=root,env=env,check=True,pass_fds=lock)
                elif k in LOCKS and k not in gated and g["args"]!=before_gate.get(k):
                    subprocess.run([*cli,"--preflight"],cwd=root,env=env,check=True,pass_fds=lock)
                    gated.add(k)
                cmd=[*cli,*g["args"],"--stall","21600" if k in ("veto","margin","charge") else "14400"]
                if g["device"]=="cuda":
                    cmd.extend(["--cards",*map(str,cards)])
                    if k=="alignment":
                        cmd.extend(["--slots",str(len(cards))])
                else:
                    cmd.extend(["--slots",str(slots)])
                info=dict(group=i,series=k,jobs=len(g["jobs"]),revision=rev,command=cmd)
                print("Auxiliary",i,k,len(g["jobs"]),g["args"],flush=True)
                log.write(core.canonical(dict(info,status="started",utc=core.now())))
                log.flush()
                if k in ("charge","jets_precision","cg_veto"):
                    subprocess.run([*cmd,"--pilot"],cwd=root,env=env,pass_fds=lock,check=True)
                subprocess.run(cmd,cwd=root,env=env,pass_fds=lock,check=True)
                verify_jobs(root,g)
                log.write(core.canonical(dict(info,status="complete",utc=core.now())))
                log.flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--write-plan",type=Path,help="Store the reviewed configuration ledger in a new gzip file")
    parser.add_argument("--with-native",action="store_true",help="Reconstruct the 576 matched ControlGym comparisons")
    parser.add_argument("--with-precision",action="store_true",help="Recover the 320 paired Jets preparations and evaluations")
    parser.add_argument("--with-charge",action="store_true",help="Recover 192 paired pulse diagnostics and their veto inputs")
    parser.add_argument("--with-margin",action="store_true",help="Recover 192 margin diagnostics and their veto parents")
    parser.add_argument("--with-shear",action="store_true",help="Also recover the 24 forced shear diagnostics")
    parser.add_argument("--with-veto",action="store_true",help="Also recover the 192 subsequent numerical diagnostics")
    parser.add_argument("--with-core",action="store_true",help="Plan or replay all 32,642 primary jobs first")
    parser.add_argument("--run-root",type=Path)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--cards",type=int,nargs="+")
    parser.add_argument("--slots",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.execute and (not args.run_root or not args.cards or len(set(args.cards))!=len(args.cards)
                         or min(args.cards)<0 or args.slots<=0):
        parser.error("Execution requires --run-root, distinct cards and positive slots")
    if not args.execute and args.resume:
        parser.error("Use --execute to resume")
    groups,sources=plan()
    followups=[]
    if args.with_veto or args.with_margin or args.with_charge:
        followup,sources[FOLLOWUP[0]]=veto_plan()
        followups.append(followup)
    if args.with_shear:
        followup,sources[SHEAR[0]]=shear_plan()
        followups.append(followup)
    if args.with_margin:
        followup,sources[MARGIN[0]]=margin_plan(followups[0])
        followups.append(followup)
    if args.with_charge:
        followup,sources[CHARGE[0]]=charge_plan(followups[0])
        followups.append(followup)
    if args.with_precision:
        batches,sources[JETS_PRECISION[0]]=precision_plan()
        followups.extend(batches)
    if args.with_native:
        batch,sources[CG_VETO[0]]=native_plan()
        followups.append(batch)
    if args.write_plan:
        data=serialize(groups)
        with args.write_plan.open("xb") as f, gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0) as dst:
            dst.write(data)
        require(recorded(args.write_plan)==groups,"Plan serialization mismatch")
    if args.with_core:
        cli=["--results",str(args.results)]
        if args.execute:
            cli.extend(["--execute","--run-root",str(args.run_root),"--slots",str(args.slots),
                        "--cards",*map(str,args.cards)])
            if args.resume:
                cli.append("--resume")
        core.main(cli)
    if args.execute:
        execute(args.run_root.resolve(),groups,sources,args.slots,args.cards,args.resume,followups,
                args.results.resolve()/"wave10_archive")


if __name__=="__main__":
    main()
