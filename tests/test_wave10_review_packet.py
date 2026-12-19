"""A second implementation checks both randomization axes and fixed control reuse."""
import numpy as np
import pytest
from paper.wave10.review import recompute as review
from pde_wm.wave10.statistics import _replicates


def test_independent_resampling_matches_archived_method():
    x=np.random.default_rng(27).normal(size=(5,8,256))
    x+=np.arange(8)[None,:,None]*10+np.arange(5)[:,None,None]*5
    values=_replicates(x[...,None],[],513,review.SEED)[:,0]
    assert np.allclose(review.bootstrap(x,513),np.quantile(values,[.025,.975,.025/12,1-.025/12]),
                       atol=1.e-12,rtol=0.)
    x[4,7,255]=np.nan
    assert review.bootstrap(x,513)==(None,)*4


def test_tie_invalid_and_untreated_alarm_are_all_nonwins():
    shape=(32,1,256)
    reference=np.ones(shape)
    bad=np.zeros(shape,bool)
    test=(reference*.5,np.full(shape,50.),bad.copy())
    test[1][8]=0.
    test[1][11,0,17]=np.nan
    test[2][7,0,116]=True
    banks={"contrast":test,"zero":(reference,np.zeros(shape),bad.copy()),
           "fir":(reference,np.zeros(shape),bad.copy())}
    banks["zero"][2][18,0,42]=True
    test[2][11,0,17]=True
    res=review.decisions(banks,"fir")
    assert res["wins"]==28 and res["failed_blocks"]==3 and res["independent_gain_pp"] is None
    with pytest.raises(ValueError):
        review.parse(np.ones((5,8,256,4)),"cross","fir")


def test_matrix_join_preserves_singleton_fits_and_checks_alignment():
    from scripts import build_wave10_review_packet as packet
    def rows():
        field=[-1]*256
        for e in review.ENVS:
            for which in packet.PHASES:
                cross=which=="internal_gpu_main"
                data=packet.book.DATASETS if cross else dict(packet.book.BLOCKS)
                for d in data:
                    fits=packet.book.TRAIN if cross else (dict(packet.book.BLOCKS)[d],)
                    for t in (*fits,42):
                        arms=[[name,"extended",packet.SCALING[e],"history"] for name in
                              (("fir",) if t==42 else packet.VARIABLE)]
                        cfg=dict(env=e,ds=d,seed=t,device="cuda",kind="panel",horizon=500,n=256,refine=1,
                                 schedule="stationary" if e=="ks" else "multi_jump",intensity=1.,
                                 preregistration=dict(phase=which),arms=arms)
                        key=f"{e}_{d}"
                        m=dict(input_id=key,zero_id=key,coordinate_id=e,observer={},rows={})
                        for k in ["zero",*["_".join(map(str,j)) for j in arms]]:
                            m["observer"][k]=dict(seed=t)
                            c=[1. if k=="zero" else .9]*256
                            m["rows"][k]=dict(first_physical=field,first_nonfinite=field,
                                first_latent=None if k=="zero" else field,input_id=key,pair_id=key,evaluation_seed=7,
                                by_horizon={"500":dict(raw_cost=c,zero_cost=[1.]*256)})
                        yield dict(metrics=m,configuration=cfg)
    data=packet.collect(rows())
    assert data["cross_ks_fir"].shape==(5,1,256,4)
    assert data["cross_turb_contrast"].shape==(5,8,256,4)
    assert data["block_jets_state"].shape==(32,1,256,4)
    x,y=next(rows()),next(rows())
    with pytest.raises(ValueError,match="Repeated"):
        packet.collect([x,y])
    x["metrics"]["rows"]["zero"]["by_horizon"]["500"]["zero_cost"][3]=5.
    with pytest.raises(ValueError,match="denominator"):
        packet.collect([x])


def test_undefined_reference_retains_start_and_matches_only_the_same_position():
    from scripts import build_wave10_review_packet as packet
    zero = [1.] * 256
    zero[118] = None
    r = dict(first_latent=None, first_physical=[-1]*256, first_nonfinite=[-1]*256,
             by_horizon={"500": dict(raw_cost=zero[:], zero_cost=zero[:])})
    r["first_nonfinite"][118] = 462
    x = packet.numbers(r, zero, False)
    assert x.shape == (256, 4) and x.dtype == np.float64
    assert np.isnan(x[118, 0]) and x[118, 2] == 462
    with pytest.raises(ValueError, match="denominator"):
        packet.numbers(r, zero[1:] + [1.], False)


def test_failure_limits_respect_clustering_and_invalid_ratios():
    # Perfectly clustered failures can make all 256 starts fail together.
    u=review.block_upper([0]*32,.05)
    assert u==pytest.approx(.0893681989862648)
    assert (1-u)**32==pytest.approx(.05)
    assert review.block_upper([256]+[0]*31,.05)==1
    assert review.block_upper([1]+[0]*31,.05)==pytest.approx(1-(.05*255/256)**(1/32))
    for counts in ([0]*31,[-1]*32,[257]*32,[.5]*32):
        with pytest.raises(ValueError):
            review.block_upper(counts,.05)
    data={}
    for e in review.ENVS:
        for a in ("contrast",*review.REFS):
            series=np.full((32,1,256,4),-1.)
            series[...,0]=1.
            data["block_"+e+"_"+a]=series
    data["block_jets_zero"][10,0,123,0]=np.nan
    data["block_jets_contrast"][10,0,124,1]=34
    data["block_jets_contrast"][10,0,123,3]=8
    data["block_jets_direct"][8,0,47,1]=21
    rows={(r["env"],r["arm"]):r for r in review.block_risk(data)}
    assert len(rows)==15
    c=rows["jets","contrast"]
    assert (c["failed"],c["affected"],c["alarms"],c["invalid"])==(2,1,2,1)
    assert c["upper15"]>c["upper95"]>u
    assert rows["jets","direct"]["affected"]==2
    assert rows["jets","state"]["alarms"]==0 and rows["jets","state"]["failed"]==1
    assert rows["turb","state"]["failed"]==0
