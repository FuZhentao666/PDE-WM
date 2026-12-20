"""Package the decision evidence in a flat, offline archive with a restricted data schema."""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.wave10_review_storage import write_arrays,write_packet
from paper.wave10.review import risk_last_review as last, risk_cube_review as cube
from paper.wave10.review import risk_query as query

REVIEW=ROOT/"paper"/"wave10"/"review"
need=last.need
BANNED=re.compile(rb"(?i)FuZhentao|61632[\\/]|PDE-WM|bw-worker|bw-master|/home/|(?:^|\s)[A-Z]:[\\/]|"
                  rb"github\.com|[\\/]users[\\/]|\b(?!\d{40}\b)[a-f0-9]{40}\b|@(?:gmail|outlook)\.|codex")


def select(name,functions):
    """Lift the named top-level routines with their decorators, never rewrite their bodies."""
    src=(REVIEW/("risk_"+name+".py")).read_text(encoding="utf8")
    lines=src.splitlines()
    defs={fn.name:fn for fn in ast.parse(src).body if isinstance(fn,ast.FunctionDef)}
    parts=[]
    for k in functions.split():
        fn=defs[k]
        start=min([fn.lineno]+[item.lineno for item in fn.decorator_list])
        parts.append("\n".join(lines[start-1:fn.end_lineno]))
    return "\n\n\n".join(parts)+"\n"


def ordinary(text):
    return text.replace("\r\n","\n").encode("utf8")


def module(name):
    return ordinary((REVIEW/name).read_text(encoding="utf8"))


def encoded(obj):
    def exact(x):
        if isinstance(x,(np.bool_,np.integer)):
            return x.item()
        raise TypeError(type(x))
    return (json.dumps(obj,default=exact,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode("ascii")


def code():
    src={name:module(name) for name in ("risk_integer.py","risk_velocity.py","risk_turb_last.py",
         "risk_fixed_fft.py","risk_fixed_fft.c","risk_last_law.py","risk_tables.py","risk_last_plot.py")}
    for name in ("risk_integer.py","risk_velocity.py","risk_turb_last.py"):
        src[name]=re.sub(rb"WAVE10_RISK_[A-Z]+\.md",b"the manuscript appendix on integer arithmetic",src[name])
    src["decisions.py"]=module("decision_audit.py")
    src["README.md"]=module("DECISIONS.md")
    src["risk_rkguard.py"]=ordinary('''from functools import lru_cache
import math
Q=1<<160

'''+select("rkguard","dyadic"))
    src["risk_angle.py"]=ordinary('''from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import risk_integer as m
from risk_velocity import Z

Q,need=m.Q,m.need

'''+select("angle","number near pi circle field command"))
    src["bounds.py"]=ordinary('''import numpy as np
import risk_last_law as law

core=z=law.z
Z,need=core.Z,core.need

'''+select("last_review","trimmed check_model")+"\n"+select("renew_witness","terminal_force certify"))
    src["alert.py"]=ordinary('''from fractions import Fraction as F
import itertools
import bounds as audit

core,need,Z,law=audit.core,audit.need,audit.Z,audit.law

'''+select("last_bit","pair extrema price signed record"))
    src["game.py"]=ordinary('''from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from types import SimpleNamespace
from bounds import need, Z

c=SimpleNamespace(BITS=tuple(product((0,1),repeat=4)))
N=16
ALL=(1<<N)-1
MASS=1<<40

'''+select("query","instance members best realizable rosters static_best static_map table check"))
    return src


def emit(folder,items):
    for name,raw in items.items():
        need(name==Path(name).name and re.fullmatch(r"[A-Za-z0-9][a-zA-Z0-9_.-]*",name) and ".." not in name,
             "packet filename")
        p=folder/name
        need(not p.exists() and not p.is_symlink(),"duplicate entry")
        if name.endswith((".py",".c",".md",".json",".csv",".txt")):
            found=BANNED.search(raw)
            need(not found,"metadata in "+name+" "+str(found))
        if name.endswith(".py"):
            compile(raw,name,"exec")
        p.write_bytes(raw)


def terminal(root,dst):
    d,_=last.inventory(root)
    table=[]
    arrays=dict()
    for (fit,slot),(h,y,fields,proofs) in sorted(d.items()):
        jets=arrays.setdefault("jets",h["jets"])
        np.testing.assert_array_equal(jets,h["jets"])
        for index,a in enumerate(proofs):
            i=a["t"]-493
            j=a["arms"][0]
            record=last.trimmed(a)
            # All timers and process metadata are excluded, the order and bounds are retained.
            table.append(dict(fit=fit,start=slot,index=index,age=int(y["age"][i,0]),proof=record))
            for name,value in (("state",fields[index]),("action",y["action"][i,j]),("current",y["future"][i])):
                arrays.setdefault(name,[]).append(value)
    need(len(table)==59,"terminal inventory")
    write_arrays(dst/"terminal.npz",arrays)
    emit(dst,{"terminal.json":encoded(table)})


def queries(root,dst):
    source=cube.inventory(root)
    logs=[json.loads(gzip.decompress((root/"cube"/(name+".json.gz")).read_bytes())) for name in ("query","static")]
    check=query.audit(source,logs[0])
    need(len(source)==143 and len(check)==715,"menu inventory")
    table=[]
    arrays={}
    for (key,(spec,_,d,intervals,field,jets,u,v,p)),adaptive,prior in zip(sorted(source.items()),*logs,strict=True):
        shared=arrays.setdefault("jets",jets)
        np.testing.assert_array_equal(shared,jets)
        row=dict(key=key,age=p["age"],accepted=spec["accepted"],intervals=intervals,
                 menu=d["menu"],values=d["values"],labels=d["labels"])
        for k,x in (("adaptive",adaptive),("pre",prior)):
            need(x["key"]==list(key),"query input order")
            row[k]=dict(rules=x["rules"],weights=x["weights"])
        for name,value in (("state",field),("action",u),("current",v)):
            arrays.setdefault(name,[]).append(value)
        table.append(row)
    write_arrays(dst/"menus.npz",arrays)
    emit(dst,{"menus.json":encoded(table)})


def checksums(folder):
    return "".join(sha256(x.read_bytes()).hexdigest()+"  "+x.name+"\n" for x in sorted(folder.iterdir())
                   if x.name!="SHA256SUMS").encode("ascii")


def package(root,path):
    need(path.name!="review-materials.zip" and path.suffix==".zip","dedicated package required")
    path.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        tmp=Path(tmp)
        src=tmp/"packet"
        src.mkdir()
        emit(src,code())
        terminal(root,src)
        queries(root,src)
        for f in src.glob("*.npz"):
            with np.load(f,allow_pickle=False) as arrays:
                need(all(arrays[k].dtype.kind in "biufc" for k in arrays),"non-numeric array")
        emit(src,{"SHA256SUMS":checksums(src)})
        candidate=tmp/"decisions.zip"
        write_packet(src,candidate)
        outer=tmp/"unpacked"
        with ZipFile(candidate) as z:
            need(z.testzip() is None and not z.comment and all(not q.extra and not q.comment and
                 q.date_time[:3]==(2000,1,1) for q in z.infolist()),"archive structure")
            z.extractall(outer)
        need((outer/"SHA256SUMS").read_bytes()==checksums(outer)==checksums(src),"archive validation")
        subprocess.run([sys.executable,"-B","-I","decisions.py","--out","../check"],cwd=outer,check=True)
        candidate.replace(path)
    print("packet",path.stat().st_size,sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=ROOT/"results"/"wave10_risk")
    parser.add_argument("--out",type=Path,default=ROOT/"output"/"review"/"decision-evidence.zip")
    args=parser.parse_args()
    package(args.inputs,args.out.resolve())
