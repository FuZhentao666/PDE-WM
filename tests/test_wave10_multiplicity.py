"""Check the reduced directional audit without reading any unclosed feedback panel."""
from itertools import combinations
import subprocess
import sys
from zipfile import ZipFile
import numpy as np
import pytest

from paper.wave10.review import multiplicity as m
from paper.wave10.review import feedback
from scripts import check_wave10_multiplicity as c, check_wave10_families as ref


@pytest.mark.parametrize("size",[4,16,32,53,54,191])
def test_integer_bounds(size):
    for wins in range(33):
        assert m.exact(wins,size)==pytest.approx(ref.exact(wins,size),abs=1.e-13)
        assert (wins>=m.minimum(size))==bool(ref.exact(wins,size)[-1])


def test_family_consistency():
    root=c.ROOT/"results/wave10_archive"
    families=[s for s in m.SIZES if s!="return"]
    data={s:list(c.inputs(root,s)) for s in families}
    v=m.parse(data)
    assert len(v)==175
    for study in families:
        stem="batch_events" if study in ("phase","replication") else "events"
        for r in m.read(root/study/(stem+".csv")):
            k,i,won=m.event(study,r)
            assert v[k][i]==won==int(r["win"])
    rows=[r for r in m.conclusions(v) if r["family"]=="replication" and r["event_or_left"]=="contrast"]
    assert len(rows)==12 and sum(x["passes"] for x in rows)==7
    assert min(x["flips"] for x in rows)==6 and min(x["all_flips"] for x in rows)==5
    for error in ("repeat","truncate","wrong"):
        bad=data["replication"].copy()
        if error=="repeat":
            bad.append(bad[0])
        elif error=="truncate":
            bad.pop()
        else:
            bad[-1]=dict(bad[-1],training_label="601")
        with pytest.raises(ValueError):
            m.parse({"replication":bad})


def test_shared_grid_is_exact():
    rng=np.random.default_rng(20261217)
    groups={}
    for name in ("replication","return","ks_blocks"):
        for i in range(9):
            w=m.minimum(m.SIZES[name])+i%4-1
            groups[name,str(i)]=tuple(map(int,rng.permutation([1]*w+[0]*(32-w))))
    rows=list(m.fragility(groups,kmax=2))
    sets=sorted({base+j*d for base,d in set(m.PANELS[k[0]] for k in groups) for j in range(32)})
    def count(keys):
        return sum(sum(x for j,x in enumerate(obs) if base+j*d not in keys)>=m.minimum(m.SIZES[k[0]])
                   for k,obs in groups.items() for base,d in [m.PANELS[k[0]]])
    for i,row in enumerate(rows):
        chosen=list(map(int,row["affected"].split()))
        assert len(chosen)==i
        assert count(chosen)==row["common_min"]==min(count(S) for S in combinations(sets,i))
        assert row["common_min"]>=row["per_test_min"]


def feedback_records():
    for e in ("jets","turb"):
        for i in range(32):
            for stage in feedback.STAGES:
                def data(k,other=""):
                    a,b=0.,0.
                    if stage!="utility" and k[2:] in ("perp","g120","low_out_high_return"):
                        a=b=.75
                    return dict(env=e,stage=stage,train_ds=str(511013+137*i),training=str(601+2*i),
                        n="256",h="500",ds=str(83102801+211*i),evaluation=str(93112901+211*i),
                        refine=str(4 if stage=="refine" else 2),arm=k,other=other,gain="1.0",
                        any_event=str(a),excess=str(a),held_before_excess=str(b))
                for name in feedback.names(stage):
                    yield data(name)
                    if stage=="utility" and name!="W_g90":
                        yield data("W_g90",name)


def test_feedback_conjunctions():
    d=list(feedback_records())
    def get():
        return {tag[2]:v for tag,i,v in m.feedback(d) if tag[1]=="jets" and i==0}
    assert sum(get().values())==8
    next(r for r in d if r["other"]=="G_50")["gain"]="0.0"
    assert sum(get().values())==7 and get()["beats_learned_load"]==0
    next(r for r in d if r["arm"]=="W_g120")["held_before_excess"]="0.5"
    assert sum(get().values())==6 and get()["boundary_gap"]==0
    with pytest.raises(ValueError):
        list(m.feedback(d[:-1]))


def test_complete_anonymous_packet(tmp_path):
    # All 16 feedback event columns here are synthetic. Only exercise the audit code.
    root=c.ROOT/"results/wave10_archive"
    sub=tmp_path/"scratch"
    sub.mkdir()
    for s in m.SIZES:
        d=sub/s
        d.mkdir()
        if s=="return":
            records=list(feedback_records())
            c.write(d/"by_block.csv",[r for r in records if not r["other"]])
            c.write(d/"paired_by_block.csv",[r for r in records if r["other"]])
            c.write(d/"events.csv",[dict(env=e,train_ds=str(511013+137*i),**dict.fromkeys(m.EVENTS,"1"))
                for i in range(32) for e in m.GRIDS[s]])
        else:
            f="batch_events.csv" if s in ("phase","replication") else "events.csv"
            (d/f).write_bytes((root/s/f).read_bytes())
    a=sub/"all_families"
    a.mkdir()
    data={s:list(c.inputs(sub,s)) for s in m.SIZES}
    v=m.parse(data)
    rows=list(m.conclusions(v))
    c.write(a/"sensitivity.csv",rows)
    packet=tmp_path/"offline.zip"
    c.build(sub,a,packet)
    from scripts.wave10_report_followups import multiplicity
    assert "6,112" in multiplicity(sub)
    dest=tmp_path/"reader"
    with ZipFile(packet) as z:
        z.extractall(dest)
    p=subprocess.run([sys.executable,"-I","-S","multiplicity.py","--out","fresh"],cwd=dest,
                     capture_output=True,check=True,text=True)
    assert "191 tests from 6112 block decisions" in p.stdout
    assert (a/"shared_failures.csv").read_bytes()==(dest/"fresh/sensitivity.csv").read_bytes()
    with pytest.raises(ValueError):
        m.match([dict(rows[0],wins=99)],rows)
