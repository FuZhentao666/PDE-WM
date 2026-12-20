from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest

from paper.wave10.review import risk_tail_review as r, risk_tailbound as b

ROOT = Path("results/wave10_risk")


@pytest.mark.parametrize("pilot", [True,False])
def test_data(pilot):
    if not (ROOT/("tail_pilot" if pilot else "tail")/"manifest.json").exists():
        pytest.skip("optional terminal archive")
    bank,log = r.load(ROOT,pilot)
    assert len(bank)==(2 if pilot else 120)
    assert len(log)==(4 if pilot else 130)
    for key,val in bank.items():
        x,y = r.decisions(key,*val)
        assert len(x)==16 and len(y)==5
        assert not any(v["wrong"] or v["miss"] or v["error_miss"] for v in x)
        assert sum(v["terminal"] for v in x)==2
        assert len(list(r.coverage(x)))==16


def test_mutations():
    if not (ROOT/"tail_pilot"/"manifest.json").exists():
        pytest.skip("optional short panel")
    bank,_ = r.load(ROOT,True)
    key = ("turb","low",0,0)
    h,x,step = bank[key]
    for field in ("cost","actual","limits","age","accepted","part_r","unique","branch","fixed"):
        q = deepcopy(x)
        if field=="accepted":
            q[field][0,0] ^= True
        else:
            place = np.flatnonzero(np.isfinite(q[field]))[0]
            q[field].flat[place] += .25 if q[field].dtype.kind=="f" else 1
        assert not np.array_equal(x[field],q[field],equal_nan=True)
        with pytest.raises((ValueError,AssertionError)):
            r.decisions(key,h,q,step)


def test_support():
    gen = np.random.default_rng(234702)
    for _ in range(200):
        q = gen.standard_normal((5,5))
        a,c = gen.random(2)*np.pi*2
        u = np.array([np.cos(a),np.sin(a),np.cos(c),np.sin(c)])
        ref = b.support(q,u,1.36,.002)
        np.testing.assert_allclose(r.support(q,u,1.36,.002),ref,atol=2.e-13,rtol=1.e-12)


def test_blocked():
    entries=[]
    for e in r.rt.ENV:
        for g in ("low","fine"):
            for k in (*r.RULES,"stop"):
                for j in range(3):
                    for i in range(16 if g=="low" else 4):
                        active = k=="bound"
                        score = 1.*active*(j+1)
                        entries.append(dict(env=e,grid=g,arm=k,fit=j,start=i,excess=score,suffix_gain=score,
                                            gain=score if not (i==1 and active) else np.nan,
                                            commands=int(active),effort=score))
    pair = r.pair_metrics(entries)
    assert len(pair)==140
    for row in pair:
        if row["left"]=="bound":
            if row["measure"]=="gain":
                assert row["effect"] is None and row["invalid"]==3
            elif row["measure"]=="commands":
                assert row["effect"]==1
            else:
                assert row["effect"]==2 and row["lo"]==1. and row["hi"]==3.
