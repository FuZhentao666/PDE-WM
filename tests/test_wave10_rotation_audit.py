"""The orientation contrast is normalized by each phase and pairs full histories."""
from pathlib import Path
import csv
import numpy as np
import pytest
from paper.wave10.review import rotation as audit
from pde_wm.wave10_batch_stats import counts


def test_rotation_draws_repeat_entire_history():
    weights = audit.resamples()
    assert np.array_equal(weights,counts(32)/32)
    x = np.arange(32,dtype=float)
    assert audit.interval(np.stack((x,2*x,-3*x)),weights)==(0.,0.)
    assert audit.interval(x[:3,None],weights)==(None,None)
    with pytest.raises(ValueError):
        audit.interval(x[:3,None].repeat(3,axis=1),weights)


def test_phase_normalization_and_accounting():
    q = np.zeros((3,len(audit.LABELS),len(audit.FIELDS)))
    q[:,0,0]=[1,2,4]
    q[:,audit.INDEX["noisy","plan"],0]=1
    q[:,audit.INDEX["noisy","reset"],6]=1
    gain,saving,terms = audit.gap(q,"noisy","reset")
    assert np.all(gain==np.array([100,50,25])[:,None])
    assert (saving==1).all() and (terms[:,:,3]==gain).all()
    q[0,audit.INDEX["noisy","reset"][0],6]=0
    with pytest.raises(ValueError,match="Normalized gap"):
        audit.gap(q,"noisy","reset")


def test_orientation_signs_and_limits():
    folder = Path(__file__).resolve().parents[1]/"results/wave10_archive/shear"
    with (folder/"orientation.csv").open(encoding="utf8",newline="") as f:
        items=list(csv.DictReader(f))
    assert len(items)==1080 and sum(bool(r["lo"]) for r in items)==270
    pairs=[r for r in items if r["info"]=="noisy" and r["rule"]=="reset"]
    assert len(pairs)==45 and sum(float(r["transverse"])>0 for r in pairs)==38
    for r in pairs:
        assert max(float(r["parallel"]),-float(r["lo"])) < 0
        assert all(float(r["phase"+str(k)])>0 for k in range(3))
        assert sum(float(r[k]) for k in audit.TERMS)==pytest.approx(float(r["change"]))
        if r["horizon"]=="500":
            assert float(r["transverse"])>0
    bad=[r for r in items if r["horizon"]=="500" and r["info"]=="point" and
         r["amplitude"]=="1.0" and r["rule"]=="reset"]
    assert {r["scheme"]:float(r["transverse"])>0 for r in bad}=={"low":True,"wide":False,"fine":False}
