"""Guard the historical and corrected inputs before simulating control."""
from copy import deepcopy

import pytest
import torch

from pde_wm.wave10 import feedback,recipes
from scripts import check_wave10_streams as rules,replay_wave10_dev_streams as dev


def test_referenced_development_assignments():
    plan=dev.plan(recipes.recipe)
    assert plan[0]["train"]["experiment_id"]=="feedback_turb_42_101_db70035992be6713"
    assert plan[10]["train"]["coverage"]=="scratch8"
    assert len(plan)==16 and len({s["id"] for s in plan})==16
    for first,second in zip(plan[:8],plan[8:]):
        assert first["panel"]==second["panel"] and first["train"]==second["train"]
        assert (first["rule"],second["rule"])==("drive","sample")


def test_draw_invariance():
    class Fixture:
        @staticmethod
        def sample_forcing_schedule(n,h,device,mode):
            assert str(device)=="cpu" and mode=="multi_jump"
            return torch.rand(n,h),None
    pde=Fixture()
    train={"u":torch.arange(400)[:,None]}
    series={k:[] for k in rules.RULES}
    start=torch.random.get_rng_state()
    for k in range(32):
        old=feedback.example_stream("turb",pde,train,rules.BASE+k,32,64,.03,16)
        for name in series:
            data=dev.inputs(name,k,pde,train,32,64,.03,16)
            if name=="original":
                assert all(torch.equal(a,b) for a,b in zip(old,data))
            series[name].append(dev.fingerprints(data))
    dev.check_batches(series)
    assert torch.equal(start,torch.random.get_rng_state())
    for role,k,field in (("drive",3,"forcing"),("sample",17,"initial"),("sample",21,"noise")):
        broken=deepcopy(series)
        broken[role][k][field]=series["original"][k][field]
        with pytest.raises(ValueError,match="input difference"):
            dev.check_batches(broken)


def fixture():
    ref=[100.]*32
    zero=dict(by_horizon={"20":{"raw_cost":ref}})
    row=dict(by_horizon={"20":{"raw_cost":list(range(84,116)),"zero_cost":ref}},
             first_physical=[20]+[-1]*31,first_nonfinite=[21,19]+[-1]*30,
             first_latent=[18,-1,25,1]+[-1]*28)
    return row,zero


def test_alarm_timing_and_crossed_special_case():
    from pde_wm.wave10.statistics import group_summary
    from scripts import summarize_wave10_dev_streams as stats
    row,z=fixture()
    assert list(stats.alarm_times(row)["first_any"][:5])==[18,19,25,1,-1]
    table,raw=stats.samples(row,z,20,stats.starts(1000))
    assert table["alarm"][0]==table["failure"][0]==3/32
    assert table["nonfinite"][0]==1/32
    assert table["physical"][0]==1/32
    assert table["latent"][0]==2/32
    other=group_summary(raw["cost"],raw["zero_cost"],physical_failure=raw["physical"],
                        latent_failure=raw["latent"],numerical_failure=raw["nonfinite"],B=1000)
    for a,b in (("cost","mean_cost"),("gain","mean_gain_pct"),("failure","observed_failure_rate"),
                ("worst10","worst10_pct"),("cvar10","cvar10_pct"),("adverse","negative_or_nonfinite_rate")):
        x=stats.describe(table[a])
        assert x["estimate"]==pytest.approx(other[b]["estimate"])
        assert [x["low"],x["high"]]==pytest.approx(other[b]["ci95"])
    assert stats.describe(stats.paired(table["gain"],table["gain"]))==dict(estimate=0.,low=0.,high=0.)


def test_missing_cost_and_changed_reference():
    from scripts import summarize_wave10_dev_streams as stats
    row,z=fixture()
    row["by_horizon"]["20"]["raw_cost"][6]=None
    table,raw=stats.samples(row,z,20,stats.starts(100))
    assert table["failure"][0]==4/32
    assert raw["invalid"][6] and raw["adverse"][6]
    for k in ("gain","cost","worst10","cvar10"):
        assert table[k] is None and stats.paired(table[k],table["adverse"]) is None
    row["first_nonfinite"][3]=0
    with pytest.raises(ValueError,match="alarm times"):
        stats.alarm_times(row)
    row["by_horizon"]["20"]["zero_cost"]=[99.]*32
    with pytest.raises(ValueError,match="untreated"):
        stats.samples(row,z,20,stats.starts(100))


def test_no_paired_row_reordering():
    from scripts import summarize_wave10_dev_streams as stats
    tasks,pin=stats.registry()
    assert pin["design"]=="eedc7cf76398ed6cd893db7bc09679e781191cc2b56581b8fa2f543cca58a3fd"
    assert tasks[0]["id"]!=tasks[8]["id"]
    assert {stats.arm(t["train"],g) for t in tasks for g in rules.SCALES}=={
        f"{x}_{y}_{g}_history" for x,y in rules.PANELS for g in rules.SCALES}


def test_visible_streams_are_paired_and_complete():
    from scripts import plot_wave10_dev_streams as plot
    folder=plot.ROOT/"results/wave10_archive/dev_streams"
    rows=plot.rows(folder/"endpoints.csv")
    diffs=plot.rows(folder/"changes.csv")
    g,m=plot.check(rows[::-1],diffs)
    assert g.shape==(3,5,32) and m.shape==(2,2,32)
    assert (g>0).sum(axis=2).tolist()==[[32,31,2,0,0],[32,32,2,0,0],[32,31,2,0,0]]
    assert m[1,1].max()==pytest.approx(20.815,abs=.0005)
    with pytest.raises(ValueError,match="Missing development"):
        plot.check(rows[:-1],diffs)
    next(r for r in diffs if r["horizon"]=="500" and r["metric"]=="gain")["estimate"]="1e6"
    with pytest.raises(ValueError,match="Inconsistent difference"):
        plot.check(rows,diffs)
