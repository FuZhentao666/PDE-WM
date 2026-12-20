"""Match every anonymous receipt and ordered refit split, and exercise displacements."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from paper.wave10.review import verify
from scripts.build_wave10_input_packet import digest


@pytest.fixture(scope="module")
def roster():
    initial = np.zeros((320,1056,32), np.uint8)
    initial[:,:, :8] = np.arange(320*1056, dtype="<i8").view("u1").reshape(320,1056,8)
    def make(e,d,pos=None):
        sizes = dict(train_100=256 if e=="jets" else 400, val_id=64 if e=="turb" else 32,
                     test_id=256,test_ood=256)
        if e!="ks":
            sizes["test_drift"]=256
        starts, j = {}, 0
        for k,n in sizes.items():
            ordered = (digest([x.tobytes().hex() for x in initial[pos,j:j+n]]) if pos is not None
                       else digest([e,d,k,"order"]))
            starts[k] = dict(tensor=digest([e,d,k]), ordered=ordered)
            j+=n
        bank = dict(initial=starts["test_id"]["tensor"],forcing="x",mask="y",noise="z")
        return dict(dataset=d,env=e,sizes=sizes,starts=starts,bank=bank,input_id=digest(bank),
                    fields={k:digest([k,e,d]) for k in sizes},teachers=[digest([e,d,l]) for l in range(8)])
    datasets = [310017,310019,310031,310043,310049]
    blocks = [[511013+137*i,601+2*i] for i in range(32)]
    base = [make(e,d) for e in ("ks","jets","turb") for d in datasets + [k for k,_ in blocks]]
    names = [r["env"]+"_"+str(r["dataset"]) for r in base]
    core = dict(datasets=datasets,blocks=blocks,banks=dict(zip(names,[r["input_id"] for r in base])),
                receipts=dict(zip(names,map(digest,base))))
    assignment = [[17150033+1103*i,130019+37*i] for i in range(320)]
    extra = [make("jets",d,i) for i,(d,t) in enumerate(assignment)]
    info = dict(assignment=assignment, sizes=extra[0]["sizes"], splits=list(extra[0]["sizes"]))
    receipts = np.frombuffer(b"".join(bytes.fromhex(digest(r)) for r in extra),dtype="u1").reshape(320,32)
    return base, extra, core, info, initial, receipts


def test_nested_link(roster,tmp_path):
    base,extra,core,info,initial,receipts=roster
    buf=BytesIO()
    np.savez_compressed(buf,initial=initial,receipts=receipts)
    meta=dict(info,sha256={"panels.npz":sha256(buf.getvalue()).hexdigest()})
    with ZipFile(tmp_path/"inputs.zip","w") as z:
        z.writestr("inputs.json",json.dumps(base,sort_keys=True))
        z.writestr("refits.json",json.dumps(extra,sort_keys=True))
    with ZipFile(tmp_path/"primary-audit.zip","w") as z:
        z.writestr("inventory.json",json.dumps(core))
    with ZipFile(tmp_path/"refits-audit.zip","w") as z:
        z.writestr("inventory.json",json.dumps(meta))
        z.writestr("panels.npz",buf.getvalue())
    assert verify.link_inputs(tmp_path,tmp_path/"inputs.zip")==dict(
        evaluation_banks=431,teacher_streams=3448,input_splits=2118,
        start_records=457504,ordered_refit_starts=337920)


@pytest.mark.parametrize("change,reason",[
    ("teachers","receipt"),("primary","bank"),("mask","linked"),("order","order"),
    ("assigned","order"),("split","sizes"),("receipt","receipt"),("repeat","repeated")])
def test_changing_inputs(roster,change,reason):
    base,extra,core,info=deepcopy(roster[:4])
    initial,receipts=roster[4:]
    if change=="teachers":
        base[22]["teachers"].reverse()
    if change=="primary":
        core["banks"]["jets_310017"]=core["banks"]["ks_310017"]
    if change=="mask":
        extra[3]["bank"]["mask"]="different"
    if change=="order":
        extra[1],extra[2]=extra[2],extra[1]
    if change=="assigned":
        info["assignment"][319][1]+=1
    if change=="split":
        extra[2]["sizes"]["val_id"]=31
    if change=="receipt":
        receipts=receipts[::-1]
    if change=="repeat":
        extra[0]["teachers"][2]=base[0]["teachers"][0]
        receipts=receipts.copy()
        receipts[0]=np.frombuffer(bytes.fromhex(digest(extra[0])),dtype="u1")
    with pytest.raises(ValueError,match=reason):
        verify.match_inputs(base,extra,core,info,initial,receipts)


@pytest.mark.parametrize("start",[0,256,288,544,800,1054])
def test_start_order_inside_each_split(roster,start):
    initial=roster[4].copy()
    initial[1,[start,start+1]]=initial[1,[start+1,start]]
    with pytest.raises(ValueError,match="Starting fields changed at block 1"):
        verify.match_inputs(*roster[:4],initial,roster[5])
