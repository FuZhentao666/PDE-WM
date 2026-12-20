from pathlib import Path
from collections import Counter

import pytest
from pde_wm import wave10_exchange_supply as s
from pde_wm.wave10_risk_io import read,digest
from scripts import check_wave10_risk_overlap as index


def test_public_reservation():
    src=Path("results/wave10_risk/exchange_registration/reservation.json")
    if not src.exists():
        pytest.skip("reservation supplied separately")
    assert s.cm.sha(src)==s.LOCK
    q=read(src)
    assert q["rows"]==s.plan.schedule() and not q["links"] and q["v10"]==s.plan.V10
    assert s.cm.sha("docs/WAVE10_RISK_EXCHANGE.md")==q["protocol"]
    assert not index.check_seed_plan(q["rows"]+s.plan.prior.schedule(),dict(rows=[],ranges=[]))
    assert index.check_seed_plan(q["rows"]+[dict(q["rows"][0],id="duplicate")],dict(rows=[],ranges=[]))


def test_fits_by_task():
    jobs=s.deposits()
    assert len({digest(x) for x in jobs})==len({x["ds"] for x in jobs})==64
    assert Counter(x["env"] for x in jobs)=={"jets":32,"turb":32}
    assert all(x["training"]==str(s.plan.HOME) and not ({"noise","initial"}&set(x)) for x in jobs)
