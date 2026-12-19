"""An unknown historical interval must never be manufactured."""
from copy import deepcopy

import pytest

from scripts import build_wave10_evidence as tables


def test_historical_aggregate_only_requires_opt_in():
    data=dict(estimate=0.5,ci95=None)
    with pytest.raises(ValueError,match="interval"):
        tables.interval("alarm",data)
    assert tables.interval("alarm",data,point_only=True)==dict(alarm=.5,alarm_lo=None,alarm_hi=None)
    for bad in (dict(estimate=None,ci95=[-1.,0.]),dict(estimate=.2,ci95=[1.,0.]),
                dict(estimate=float("inf"),ci95=None)):
        with pytest.raises(ValueError):
            tables.interval("alarm",bad,point_only=True)


def test_select_a_unique_setting():
    item=dict(model="ph",horizon="500")
    assert tables.single([item],**item)==item
    for q in ([],[item,deepcopy(item)]):
        with pytest.raises(ValueError,match="Missing or repeated"):
            tables.single(q,**item)


def test_fixed_questions_are_not_data_selected():
    assert len(set(tables.QUERIES))==len(set(tables.EXTERNAL))==3
    assert ("half.contrast","half.state") in tables.QUERIES
    assert {"stationary","multi_jump","drift"}=={x[1] for x in tables.TASKS}
    assert set(tables.HEADS)=={"linear","free","ph","gru"}
