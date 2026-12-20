"""Check the published denominators, individual results and compact numerical evidence."""
import numpy as np
import pytest

from paper.wave10.review import paired_diagnostics as anonymous, risk_display as display
from scripts import verify_wave10_confirmation_rk as work, verify_wave10_confirmation_training as training


def test_released_work():
    rows, x = work.read_audit(work.ROOT)
    assert len(rows)==128 and x["multi"].shape==(128,16,6,2,2)
    for env,scheme,expected in (("turb","jump_low",141),("turb","jump_fine",77),
                                ("jets","jump_low",325),("jets","jump_fine",325)):
        idx=[i for i,r in enumerate(rows) if r["kind"]==scheme and r["env"]==env]
        assert len(idx)==32
        signs = work.rk.check_interval(x["multi"][idx,:,-1,0],x["observed"][idx,:,-1,0])
        assert signs.size==512 and np.count_nonzero(signs)==expected


def test_held_out_denominators():
    directory = work.ROOT/"confirmation"
    text=display.individual(directory).strip().splitlines()
    assert len(text)==len(display.individual(directory, en=True).strip().splitlines())==35
    assert [int(r.split("|")[3]) for r in text[12:14]]==[0,7]
    assert text[26].count("无定义")==1 and text[27].count("无定义")==0
    assert "8192" in text[26] and "8191" in text[27]
    fitted=training.verify(work.ROOT)
    assert (fitted["turb"]["physical"], fitted["jets"]["physical"])==(98,46)
    assert sum(fitted[k]["masked"] for k in ("turb","jets"))==3443


def test_descriptive_inputs_and_no_deletion():
    x={k:np.zeros(v, dtype=bool if k in ("alarm","valid","grid_valid","later_ok","accepted","usable")
                 else float) for k,v in anonymous.SHAPES.items()}
    for k in ("valid","grid_valid","usable","later_ok","zero","grid_zero","cost","grid_cost"):
        x[k][...] = 1
    anonymous.check(x)
    x["usable"][0,0,0,0,0,0] = False
    with pytest.raises(ValueError,match="missing payment"):
        anonymous.check(x)
    x["usable"][...] = True
    x["bounds"][0,0,0,0,0,0] = .1
    with pytest.raises(ValueError,match="interval"):
        anonymous.check(x)
