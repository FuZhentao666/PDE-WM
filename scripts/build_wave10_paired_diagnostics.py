"""Export anonymous paired payments for the descriptive planning and numerical checks."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scripts import build_wave10_decision_packet as safe
from scripts import verify_wave10_confirmation_rk as bridge
from scripts.wave10_review_storage import write_arrays, write_packet
from paper.wave10.review import paired_diagnostics as reader, risk_start_audit as audit
from paper.wave10.review import risk_block_audit as blocks, risk_tables as rt
from paper.wave10.review import risk_confirm_control as ctl, risk_confirm_resolution as grids


ROOT = Path(__file__).resolve().parents[1]
GUIDE = """# Paired diagnostics

Extract this file separately from the eight-test package. With Python 3.11 and
NumPy run `python -B -I read.py --out checked` in this directory. The reader
checks the array inventory, denominators, finite trials, pairing and intervals.
It recomputes the original-condition planning results, paired increments,
matched refinement signs and one-period direction retention. This is a
descriptive audit, with no new hypothesis tests or simulator execution.

## Scope of the arrays

The leading axes index Turb and Jets and 32 new fitted blocks within each.
The planning panel contains the first 64 starts and 15 methods in the order
given by METHODS. Costs are cumulative through decision 500. Each zero uses
the corresponding numerical scheme. Tail means use precisely one tenth of
probability mass within each block. All intervals resample paired blocks.

The grid panel contains four starts per block at 64 squared, 128 squared,
then 128 squared with half time step. The last condition axis is original
and half amplitude for Turb, original and fixed phases for Jets. At decisions
20 and 50 the full proposal incurs one effort fee. Subtract saved, the local
saving, from spent, the cost difference thereafter under inaction. Each
resolution visits its own states. The decision and command comparisons refer
to the acceptance flag and proposal, respectively.

The event panel uses the first 16 starts per block on the original and
space-time refined grids, then full and half amplitude. Bounds are computed
before observing the changed direction. Realized is a separate integration
to the first payment. Later uses paired cumulative cost contrasts through
one, two, four and eight payments. The tables check the supplied bounds
against supplied outcomes. This does not rederive the numerical enclosures,
model weights or simulations from scratch. Choices, grids, periods and
starts in a block are dependent observations.
"""


def extract(root, source):
    rows, _ = blocks.load(root)
    plan = json.loads((root/"registration"/"examine.json").read_bytes())["jobs"]
    specs = {r["job"]:c for r,c in zip(rows,plan,strict=True)}
    mapping = blocks.blocks(rows)
    roster, rk = bridge.read_audit(root)
    indices = {r["job"]:i for i,r in enumerate(roster)}
    flags = {"valid","alarm","grid_valid","usable","accepted","later_ok"}
    x = {k:np.zeros(v, dtype=bool if k in flags else float) for k,v in reader.SHAPES.items()}
    with ZipFile(source) as folder:
        for i,e in enumerate(reader.ENVS):
            for b in range(32):
                cache = {}
                def get(tag, case="base"):
                    r=mapping[e,b,tag,case]
                    k=r["job"]
                    if k not in cache:
                        cache[k]=audit.archive(folder,r)
                    return cache[k],specs[k],k

                for j, name in enumerate(reader.METHODS):
                    _,tag,arm,*_=ctl.RULES[name]
                    z,c,_ = get(tag)
                    data,_=ctl.take(z,c,arm,64)
                    for key in ("cost","zero","effort","nonzero","alarm","valid"):
                        x[key][i,b,j]=data[key][-1]
                for g,label in enumerate(reader.GRIDS):
                    for k,v in enumerate(("base",grids.CHANGES[e])):
                        z,c,_ = get(grids.GRIDS[label],v)
                        rt.require(c["periods"][:2]==[20,50],"pulse dates")
                        data=grids.grid_panel(z)
                        pos=i,b,g,k
                        for key in ("cost","zero","valid"):
                            x["grid_"+key][pos]=data[key][-1]
                        for key in ("usable","accepted"):
                            x[key][pos]=data[key].T
                        x["proposal"][pos]=data["proposed"].transpose(1,0,2)
                        x["spent"][pos]=z["T1"][:2,-1,:4].T
                        x["saved"][pos]=z["S1"][:2,-1,:4].T
                for a,level in enumerate(("low","fine")):
                    z,c,k = get("jump_"+level)
                    j=indices.pop(k)
                    x["bounds"][i,b,a]=rk["multi"][j,:,-1]
                    x["realized"][i,b,a]=rk["observed"][j,:,-1]
                    for key,src in (("later","next_excess"), ("later_ok","future_valid")):
                        x[key][i,b,a]=z[src][:,:,:16].transpose(2,1,0)
    rt.require(not indices,"unmatched audit")
    return x


def compare(folder, outputs):
    def table(path):
        with path.open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    for name,reference in (("plans","methods"),("effects","pairs"),("grids","grid_outcomes"),
                           ("pulses","grid_pulses"),("work","rk/transfer")):
        candidates=table(folder/(reference+".csv"))
        for r in table(outputs/(name+".csv")):
            def eligible(s):
                return (s.get("panel","comparison")=="comparison" and s.get("h","500")=="500"
                        and s.get("rule","period")=="period" and
                        all(s[k]==v for k,v in r.items() if k in ("env","left","right","grid","first","second",
                                                                   "condition","period","method","scale","horizon")))
            options=[s for s in candidates if eligible(s)]
            rt.require(len(options)==1,"reference for "+name+str(r))
            actual=options[0].copy()
            if name=="grids":
                actual["sign_flip"]="0" if r["grid"]=="low" else next(t["sign_flip"]
                    for t in table(folder/"grid_signs.csv") if t["env"]==r["env"] and t["first"]=="low"
                    and t["second"]==r["grid"] and t["outcome"]=="gain_change")
            if name=="work":
                actual["median_width"]=next(t["median_width"] for t in table(folder/"rk/counts.csv")
                       if t["env"]==r["env"] and t["grid"]==("64" if r["grid"]=="low" else "128")
                       and t["method"]=="work" and t["scale"]==r["scale"] and t["endpoint"]=="end")
            for key,val in r.items():
                if actual[key]!=val:
                    np.testing.assert_allclose(float(val),float(actual[key]),rtol=2.e-9,atol=2.e-11,
                                               err_msg=name+" "+key)


def emit(root,source,dest):
    rt.require(not dest.exists() and dest.suffix==".zip","use a new ZIP name")
    x=extract(root,source)
    reader.check(x)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        p=Path(tmp)
        stage=p/"stage"
        stage.mkdir()
        safe.emit(stage,{"read.py":safe.module("paired_diagnostics.py"),"README.md":GUIDE.encode()})
        write_arrays(stage/"values.npz",x)
        safe.emit(stage,{"SHA256SUMS":safe.checksums(stage)})
        packet=p/"audit.zip"
        write_packet(stage,packet)
        test=p/"unpacked"
        with ZipFile(packet) as z:
            rt.require(z.testzip() is None and len(z.namelist())==4 and not z.comment,"broken ZIP")
            z.extractall(test)
        subprocess.run([sys.executable,"-B","-I","read.py","--out","checked"],cwd=test,check=True)
        compare(root/"confirmation",test/"checked")
        with dest.open("xb") as f:
            f.write(packet.read_bytes())
    print(dest.name,dest.stat().st_size,rt.sha(dest))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=ROOT/"results"/"wave10_risk")
    cli.add_argument("--starts",type=Path,default=ROOT/"output"/"review"/"risk-starts.zip")
    cli.add_argument("--out",type=Path,default=ROOT/"output"/"review"/"paired-diagnostics.zip")
    args=cli.parse_args()
    emit(args.root,args.starts,args.out)
