"""Cross-platform review checks for the geometry transfer study."""
from pathlib import Path
import numpy as np
import pytest

from paper.wave10.review import risk_transfer_review as r


def arrays(delta=0.):
    x=np.arange(192,dtype=float).reshape(3,64)
    return {"gain":x+delta,"cost":-x-delta,"error":x*.01-delta*.01}


def test_complete_paired_blocks():
    q=r.contrast(arrays(1),arrays(),r.rt.weights(3,212))
    assert q["gain"]==q["gain_lo"]==q["gain_hi"]==1
    assert q["gain_higher"]==q["paid_lower"]==q["first_mse_lower"]==192


def test_invalid_whole_effect():
    b=arrays()
    b["gain"][1,-1]=np.nan
    q=r.contrast(arrays(-.2),b,r.rt.weights(3,89))
    assert q["gain"] is None and q["gain_lo"] is None and q["gain_invalid"]==1
    assert q["gain_lower"]==191 and q["paid_higher"]==192
    b["gain"]=b["gain"].reshape(-1)
    with pytest.raises(ValueError,match="paired"):
        r.contrast(arrays(),b,r.rt.weights(3,89))


def test_same_mask_and_zero_direction():
    x=dict(direction0=np.zeros((12,16,8)),truth0=np.ones((12,16,8)),selector_ms=np.ones((12,500)))
    for k in ("mse","readout_rms","proposed_rms","accepted","opposed","undefined","saturated"):
        x[k]=np.zeros((12,16))
    d,err,u=r.diagnostics(x,np.arange(12),False)
    assert d["first_undefined"]==192 and d["first_mse"]==1
    assert d["all_mse"] is None and d["selection_median_ms"]==1
    assert u.shape==(192,8) and err.shape==(3,64)


def test_if_materialized(tmp_path):
    root=Path(__file__).resolve().parents[1]/"results"/"wave10_risk"
    if not (root/"transfer"/"manifest.json").exists():
        pytest.skip("Optional transfer archive not present")
    r.run(root,tmp_path)
    assert len(list(tmp_path.glob("transfer_*.csv")))==5
