"""Make a CPU feedback comparison for offline use with the primary and withdrawal archives."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from paper.wave10.review import devices as reader
from scripts import summarize_wave10_host as data
from scripts.wave10_review_storage import write_arrays,write_packet

SOURCE=ROOT/"paper/wave10/review"


def pack_arrays(blocks,primary):
    """Reuse the accelerator outcomes of the primary packet, after a full positional check."""
    reader.need(tuple(data.BLOCKS)==reader.BLOCKS,"Wrong training block sequence")
    arrays={}
    with reader.read(primary,"outcomes.npz") as parent:
        for env in reader.ENVS:
            x=np.empty((2,32,5,256,4),dtype="<f8")
            saved=np.empty((2,32,256),dtype="<f8")
            actions=np.empty((2,32,5,32),dtype=np.uint8)
            for j,(ds,_) in enumerate(reader.BLOCKS):
                for i,b in enumerate(("gpu","cpu")):
                    group=blocks[env,ds,b]["rows"]
                    reader.need(set(group)==set(reader.ARMS),"Missing controller")
                    saved[i,j]=np.asarray(group["contrast"]["saving"],float)
                    for n,k in enumerate(reader.ARMS):
                        r=group[k]
                        actions[i,j,n]=np.frombuffer(bytes.fromhex(r["action"]),dtype=np.uint8)
                        x[i,j,n,:,0]=np.asarray(r["cost"],float)
                        for t,field in enumerate(reader.TIMES,1):
                            dates=r[field]
                            if dates is None:
                                reader.need(k=="zero" and field=="first_latent","Missing alarm time")
                                dates=[-1]*256
                            x[i,j,n,:,t]=dates
            reader.need(np.array_equal(reader.charges(parent,env),x[0],equal_nan=True),
                        "CPU comparison references a different accelerator panel")
            arrays[env+"_charges"]=x[1]
            arrays[env+"_saving"]=saved
            arrays[env+"_actions"]=actions
    return arrays


def assemble(source,arrays,primary,paths,packet):
    packet.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=packet.parent) as tmp:
        work=Path(tmp)
        dest=work/"inputs"
        dest.mkdir()
        write_arrays(dest/"cpu.npz",arrays)
        for name in (*reader.FILES[1:],"devices.py","README.md"):
            path=SOURCE/"DEVICES.md" if name=="README.md" else (SOURCE if name.endswith(".py") else source)/name
            (dest/name).write_bytes(path.read_bytes().replace(b"\r\n",b"\n"))
        info=dict(version=1,tasks=reader.ENVS,arms=reader.ARMS,blocks=reader.BLOCKS,
                  sha256={f:hashlib.sha256((dest/f).read_bytes()).hexdigest() for f in reader.FILES})
        (dest/"inventory.json").write_bytes((json.dumps(info,sort_keys=True,indent=2)+"\n").encode())
        reader.run(dest,primary,paths,work/"verified")
        tmpfile=work/"devices.zip"
        write_packet(dest,tmpfile)
        with ZipFile(tmpfile) as z:
            reader.need(z.testzip() is None and len(z.namelist())==8,"Device packet incomplete")
        tmpfile.replace(packet)
    print(packet.name,packet.stat().st_size,hashlib.sha256(packet.read_bytes()).hexdigest())


def build(results,packet):
    source=results/"wave10_archive/host_feedback"
    tasks=data.original(results)
    blocks=data.by_block(tasks,data.collect(None,tasks,source))
    primary=packet.parent/"primary-audit.zip"
    arrays=pack_arrays(blocks,primary)
    assemble(source,arrays,primary,packet.parent/"paths-audit.zip",packet)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--out",type=Path,default=ROOT/"output/review/devices-audit.zip")
    args=p.parse_args()
    build(args.results,args.out)
