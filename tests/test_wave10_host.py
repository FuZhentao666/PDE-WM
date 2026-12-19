"""Guard the original feedback assignment and its paired endpoint export."""
from copy import deepcopy

import pytest

from scripts import replay_wave10_host as host


def sample():
    job = host.schedule()[0]
    spec = dict(coordinates="m", input_id="x", dataset=job["ds"], names=["zero","c"],
                active={"contrast":{"index":1, "state_id":"weights"}}, task=job["experiment_id"])
    zero = [5.]*256
    row = dict(pair_id="p", input_id="x", n=256, offset=0, horizon=500, action_sha256="a",
               first_physical=[-1]*256, first_nonfinite=[-1]*256, first_latent=None,
               by_horizon={"500":dict(raw_cost=zero, zero_cost=zero)})
    c = deepcopy(row)
    c.update(first_latent=[-1]*256, audit=dict(saving=[1.]*256), action_sha256="b")
    c["by_horizon"]["500"]["raw_cost"] = [6.]*256
    c["by_horizon"]["500"]["raw_cost"][0] = None
    c["first_physical"][0] = c["first_nonfinite"][0] = 499
    data = dict(coordinate_id="m", input_id="x", evaluation_seed=740000+job["ds"], zero_id="z",
                rows={"zero":row,"c":c}, observer={"c":{"state_id":"weights"}})
    return job, spec, data


def test_same_arguments():
    jobs = host.schedule()
    assert len(jobs)==192
    assert {r["env"] for r in jobs[:6]} == {"turb","ks","jets"}
    for job in jobs:
        opts=host.arguments(job)
        assert opts.pop("device")=="cpu" and job["device"]=="cuda"
        assert all(v==job[k] for k,v in opts.items())
        assert opts.get("work_audit", False)==(job["seed"]!=42)


def test_preserve_nonfinite():
    job,spec,data = sample()
    s = host.selected(data,spec)
    assert s["rows"]["contrast"]["cost"][0] is None
    assert s["rows"]["contrast"]["first_nonfinite"][0] == 499
    assert s["rows"]["zero"]["first_latent"] is None
    rec = dict(summary=s, receipt=dict(version=host.STUDY, commit="pin", task=spec["task"],
               parameters=host.digest(host.arguments(job)), roster=host.ROSTER_SHA, device="cpu",
               threads=1, seconds=2, result=host.digest(s)))
    host.validate(rec, job, spec, "pin")
    with pytest.raises(ValueError):
        host.validate(rec, job, spec, "other")
    s["rows"]["contrast"]["cost"][0]=2.
    with pytest.raises(ValueError):
        host.validate(rec, job, spec, "pin")


@pytest.mark.parametrize("case",["fit","failure","input","saving","zero","sample","pair","hidden","coordinate"])
def test_refuse_change(case):
    _,spec,data = sample()
    c = data["rows"]["c"]
    if case=="fit": data["observer"]["c"]["state_id"]="new"
    if case=="failure": c["first_physical"][0] = 501
    if case=="input": c["input_id"]="y"
    if case=="saving": c["audit"]["saving"].pop()
    if case=="zero": c["by_horizon"]["500"]["zero_cost"][1] = 1.
    if case=="sample": c["n"]=255
    if case=="pair": c["pair_id"]="q"
    if case=="hidden": c["first_latent"]=None
    if case=="coordinate": data["coordinate_id"]="other"
    with pytest.raises(ValueError):
        host.selected(data,spec)
