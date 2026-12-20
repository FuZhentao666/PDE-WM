"""Synthetic studies with known reversal counts, no new assigned outcomes."""
import numpy as np
import pytest

from paper.wave10.review import native as r
from scripts import summarize_wave10_cg_veto as s


def fields():
    x = np.zeros((3,2,24128,32),np.uint8)
    x[:,:,:,:4] = np.arange(24128,dtype="<u4").view(np.uint8).reshape(-1,4)
    for b,j,old,k in ((5,171,0,22),(15,23,19,192+53)):
        x[2,0,15936+b*256+j] = x[2,0,1600+old*448+k]
    return x


def setup():
    x = s.empty()
    x["fingerprint"] = fields()
    x["initial"][:] = 1.
    x["module"][:] = 0
    for name in r.COMMON:
        x[name][:] = 0
    for k in r.TRIAL:
        x[k][:,:,r.CHECKED] = 0
    for h,n in enumerate(r.ENDS):
        x["steps"][:,:,:,h] = n
        x["project"][:,:,:,h] = n
        x["native"][:,:,:,h] = 256*n
        x["final"][:,:,:,h] = 1.
        for j in r.CHECKED:
            pos = (0,slice(None),j,h,slice(129))
            x["project"][pos] += 1+.01*.25/8
            x["native"][pos] += 256+.25
            x["norm2"][pos] = .25
            x["nonzero"][pos] = 1
            x["sum_field_delta"][pos] = .25
            x["project_local"][pos] = .25-.01*.25/8
            x["native_local"][pos] = 64-.25
    x["latent"][0,:,2,0] = 1
    return x


def test_field_inventory_can_reveal_both_overlaps():
    x=fields()
    rows=r.links(x)
    assert [a["previous_split"] for a in rows]==["train","test"]
    x[1,0,-1] = x[1,0,0]
    with pytest.raises(ValueError,match="historical collisions"):
        r.links(x)


def test_only_part_of_final_order_statistic():
    v=np.tile(np.arange(256,dtype=float),(32,1))
    assert r.tenth(v)[0]==pytest.approx((sum(range(25))+.6*25)/25.6)
    v[0,-1] = np.nan
    assert np.isnan(r.tenth(v)[0])
    a=r.estimates({"v":r.tenth(v)},r.weights())
    assert a==dict(v=None,v_lo=None,v_hi=None)


def test_real_bank_recount():
    if not (s.ledger.DEST/"preflight.json.gz").is_file():
        pytest.skip("Input receipt absent")
    links = r.links(s.fingerprint(s.ledger.DEST))
    for row,expected in zip(links,s.ledger.reg.LINKS,strict=True):
        assert row["digest"]==expected[-1] and row["seed"]==expected[2]


def test_complete_arrays_and_alarms(tmp_path):
    x = setup()
    tables = r.evaluate(x)
    s.recount(x,tables["checks"])
    a = tables["matching"][0]
    assert a["both"]==32*129 and a["neither"]==32*127 and a["native_only"]==a["project_only"]==0
    assert a["separate_majorities"]==a["both_majority"]==32
    assert tables["matching"][-1]["linked"]==2
    r.write(tmp_path,tables)
    r.compare(tmp_path,tmp_path)
    # Exercise the presentation path from the synthetic table, never an in-progress roster.
    import json
    from scripts import plot_wave10_native as plot, wave10_report_followups as text
    d=tmp_path/"cg_veto"
    r.write(d,tables)
    (d/"validation.json").write_text(json.dumps(dict(
        jobs=576,blocks=96,assigned_starts=24576,resamples=20000,seed=20261217,shared_f32=2,
        historically_disjoint=False,native_replays=2304)))
    assert len(plot.matrix(d))==36
    preview=text.native_checks(tmp_path)
    assert "4128 / 4096" in preview and "2,304" in preview
    row = next(d for d in tables["checks"] if d["proposal"]=="contrast" and
               d["task"]=="cg_burgers" and d["rule"]=="project" and d["horizon"]==100)
    assert row["reversals"]==32*129 and row["clean_reversals"]==32*128
    assert row["majority"]==32 and row["clean_majority"]==0
    assert row["local"]>0 and row["history"]<-row["local"]
    x["native"][0,3,2,0,2] += 1.
    with pytest.raises(ValueError,match="terminal"):
        r.check_trace(x,0,2,0,r.ARMS[2])


def test_paired_invalid_and_truncation():
    x = setup()
    x["native"][0,4,0,1,4] = np.nan
    v,d = r.per_block(x,0,3,1,"native")
    assert v["invalid"].sum()==1 and v["failed"].sum()==1
    assert np.isnan(v["gain"][4]) and np.isnan(v["lower_tenth"][4])
    assert d["reversals"].sum()==32*129-1
    assert r.diagnostics(d,r.weights())["local"] is None
    assert r.summarize(v,r.weights())["gain"] is None
    x["last_norm2"][0,0,3,0,0] = .25
    with pytest.raises(ValueError,match="last native"):
        r.check_trace(x,0,3,0,r.ARMS[3])


def test_intersection_is_stricter_than_two_majorities():
    x = setup()
    check = [dict(task="cg_burgers",proposal="contrast",rule=r0,horizon=100,
                  reversals=32*129,majority=32) for r0 in r.CLOCKS]
    j = r.ARMS.index(("contrast","native"))
    for k in ("native","native_local"):
        x[k][0,:,j,1] = np.roll(x[k][0,:,j,1],127,axis=1)
    row = r.matched(x,0,"contrast",check,[],r.weights())
    assert row["both"]==64 and row["neither"]==0
    assert row["project_only"]==row["native_only"]==32*127
    assert row["separate_majorities"]==32 and row["both_majority"]==0
    assert row["both_rate"]==row["both_rate_lo"]==row["both_rate_hi"]==2/256
    x["native"][0,2,j,1,127] = np.nan
    with pytest.raises(ValueError,match="margin"):
        r.matched(x,0,"contrast",check,[],r.weights())


def test_price_clock_and_path_are_distinct():
    # Direct evaluation in field units around known ties. No estimate of a hybrid local check.
    x = setup()
    jp,jn = (r.ARMS.index(("direct",c)) for c in r.CLOCKS)
    for j in (jp,jn):
        for name in ("project","native"):
            x[name][0,:,j,1] = x[name][0,:,0,1]
        x["norm2"][0,:,j,1] = 0
    for j,primary,terminal,effort in (
        (jp,[-.001,1.,-1.,2.,5.,10.,11.],[0.,2.,-2.,0.,0.,0.,0.],[1.,0.,0.,0.,0.,0.,0.]),
        (jn,[1.,0.,2.,2.,5.,10.,11.],[0.,0.,0.,0.,0.,0.,0.],[0.]*7)):
        x["norm2"][0,0,j,1,:7] = effort
        x["project"][0,0,j,1,:7] += primary
        x["native"][0,0,j,1,:7] += 256*(np.array(primary)-terminal+(1/256-.01/8)*np.array(effort))
    p = x["project"][0,:,jp,1]>x["project"][0,:,0,1]
    n = x["native"][0,:,jn,1]>x["native"][0,:,0,1]
    out = r.rescore(x,0,"direct",p,n)
    assert out["p_fee_new"]==1 and out["p_fee_removed"]==0
    assert out["p_clock_new"]==out["p_clock_removed"]==1
    assert out["p_rescore_new"]==2 and out["p_rescore_removed"]==1
    assert out["p_path_new"]==2 and out["p_path_removed"]==1
    assert out["n_path_new"]==out["n_path_removed"]==0
    assert out["both_all_scores"]==4 and out["score_incomplete"]==0
    assert [out[f"both_over_{i}bp"] for i in (10,100,500,1000)]==[4,4,2,1]
    x["project"][0,0,jn,1,6] = np.nan
    out = r.rescore(x,0,"direct",p,n)
    assert out["score_incomplete"]==1 and out["both_all_scores"]==3
    # Only an off-objective record was removed. The primary two-clock margin stays put.
    assert out["both_over_1000bp"]==1
