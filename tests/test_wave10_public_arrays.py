"""Public statistics are losslessly decodable without torch or cluster paths."""
import copy
import json

import numpy as np
import pytest

from pde_wm.wave10.public_arrays import pack,unpack,gains


def group():
    a=dict(n=5,raw_cost=[None,1.,0.,2.,.5],zero_cost=[2.,None,0.,3.,1.],
           action_cost=[0.,1.,None,.1,.25],state_cost=[None,0.,None,1.,.25])
    a["gain"]=gains(a)
    return a


@pytest.mark.parametrize("panel",[True,False])
def test_codec(panel):
    a,b=group(),group()
    b["gain"][-1]=1.234567890123
    data=dict(by_horizon={"20":a,"500":b},first_physical=[1,1,-1,-1,-1])
    record=dict(metrics={"rows":{"a":data,"b":copy.deepcopy(data)}} if panel else data)
    before=json.dumps(record,allow_nan=False)
    encoded=pack(record)
    assert "trajectory_storage" in encoded
    assert json.dumps(record,allow_nan=False)==before
    assert json.dumps(unpack(json.loads(json.dumps(encoded))),allow_nan=False)==before
    encoded["trajectory_storage"]["n"]+=1
    with pytest.raises(ValueError):
        unpack(encoded)


def test_consistent_but_nonstandard_input_stays_explicit():
    a=group()
    a["gain"]=[None,None,None,0.,1.]
    record=dict(metrics=dict(by_horizon={"1":a}))
    assert pack(record)["metrics"]["by_horizon"]["1"]["gain"]!="recompute"
    assert unpack(pack(record))==record
    with pytest.raises(ValueError):
        pack(dict(metrics=dict(by_horizon={"1":dict(a,n=4)})))
