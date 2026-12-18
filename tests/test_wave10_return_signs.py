"""Independent test arithmetic on synthetic controls and the released pilot."""
import base64
from dataclasses import replace
from fractions import Fraction
import struct

import pytest

from scripts import check_wave10_return_signs as audit


def fake(n=256):
    clean=audit.Reading((1.,)*n,0,0,0,0)
    bad=audit.Reading((None,)*n,n,n,n,n)
    arms={k:(bad if k.endswith(("_perp","_g120","_low_out_high_return")) else clean)
          for k in audit.STRESS}
    utilities={k:clean for k in audit.UTILITY}
    utilities["W_g90"]=replace(clean,gain=(2.,)*n)
    return {"stress":arms.copy(),"refine":arms.copy(),"utility":utilities}


def test_exact_thresholds():
    assert audit.threshold(0)==(Fraction(1),0,0)
    assert audit.threshold(24)[1:]==(0,0)
    assert audit.threshold(25)[1:]==(1,0)
    assert audit.threshold(26)[1:]==(1,1)
    assert audit.threshold(32)[0]==Fraction(1,2**32)


def test_decisions():
    panels=fake()
    assert audit.decide(panels)==(1,)*8
    a=panels["refine"]
    a["E_g120"]=replace(a["E_g120"],before=128)
    assert audit.decide(panels)==(1,1,0,1,1,1,1,1)
    a["E_perp"]=replace(a["E_perp"],growth=128)
    assert audit.decide(panels)==(1,0,0,1,1,1,1,1)
    a["W_g80"]=replace(a["W_g80"],alerts=1)
    assert audit.decide(panels)==(0,0,0,1,1,1,1,1)
    b=panels["utility"]
    b["F_history_25"]=b["W_g90"]
    b["L_100"]=replace(b["L_100"],alerts=1)
    assert audit.decide(panels)==(0,0,0,1,1,1,0,0)
    b["zero"]=replace(b["zero"],alerts=1)
    assert audit.decide(panels)==(0,)*8


def test_cutoff_is_strict_for_all_cells():
    v=fake(20)
    r=v["stress"]
    r["E_g101"]=replace(r["E_g101"],alerts=1)
    assert audit.decide(v)==(1,1,0,1,1,1,1,1)
    r["zero"]=replace(r["zero"],alerts=1)
    assert audit.decide(v)==(0,0,0,1,1,1,1,1)


def test_payload_and_censor():
    raw=struct.pack("<fff",5.,float("nan"),.125)
    b=b"".join(raw[i::4] for i in range(4))
    x=audit.unpack(dict(format="f32le-shuffle-v1",bytes=base64.b64encode(b),n=3))
    assert audit.vector(x,3,0)==(5.,None,.125)
    with pytest.raises(ValueError):
        audit.vector(x,3,1)
    with pytest.raises(ValueError):
        audit.dates(3,{"lock":[3,-1,502]},"lock",4)


def test_published_pilot():
    if not (audit.ARCHIVE/"pilot.jsonl.gz").is_file():
        pytest.skip("Pilot absent in code-only checkout")
    r=audit.audit(audit.ARCHIVE,pilot=True)
    assert r["path_arms"]==1952 and r["tests"]==0
