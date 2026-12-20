"""Analytical fixtures for the panel-width diagnostic. No registered outcomes."""
import numpy as np
import pytest

from scripts import summarize_wave10_width as check


def test_secondary_arms_do_not_affect_the_union():
    first=np.full((2,18,256,4),-1,dtype=np.int16)
    first[0,16,0,0]=8
    first[0,17,1,2]=18
    first[0,10,8,0]=35
    first[0,14,7,3]=16
    first[0,11,7,2]=20
    first[0,15,6,1]=500
    first[0,9,6,1]=100
    first[0,1,6,2]=110
    first[1,:,:,3]=1
    blocks,stats=check.risk(first)
    assert len(blocks)==10 and all(x["starts"]==512 for x in stats)
    assert [(x["P"],x["R"],x["NF"])for x in stats]==[
        (256,256,257),(256,256,258),(256,257,258),(257,257,258),(257,257,259)]
    assert [x["zero_disagree"] for x in stats]==[1,2,2,2,2]
    assert stats[2]["added_R_NF"]==2 and stats[2]["lost_R_NF"]==1
    assert stats[-1]["added_P_NF_blocks"]==1 and stats[-1]["lost_P_NF"]==0
    assert [x["order"] for x in blocks[:2]]==["RNF","RFN"]


def test_three_pair_timing_must_be_coherent():
    when=np.full((3,16,256,5),-1,dtype=np.int16)
    when[2]=-2
    hashes=np.zeros((3,18,5,32),np.uint8)
    when[0,5,1,0]=2
    with pytest.raises(ValueError,match="Inconsistent first"):
        check.discrepancies(when,hashes)
    when[0,13,1,0]=2
    with pytest.raises(ValueError,match="equal fingerprint"):
        check.discrepancies(when,hashes)
    hashes[0,10,0,0]=1
    hashes[1,9,3,0]=1   # A byte difference need not be a numerical difference.
    obs,hist=check.discrepancies(when,hashes)
    assert len(obs)==80 and sum(x["starts"]for x in hist)==3*256*80
    assert obs[25]==dict(left="R",right="N",arm="zero",signal="action",starts=768,
                         changed=1,changed_blocks=1,missing=256,same_bytes=1,different_bytes=1,
                         missing_blocks=1,earliest=2)
    assert obs[23]["different_bytes"]==1 and obs[23]["changed"]==0
    assert sum(x["changed"]for x in obs)==2


def test_missing_paired_means_and_signed_difference():
    a=np.zeros((5,3),dtype=np.float32)
    b=np.full_like(a,3.)
    comp=check.comparison(a,b)
    assert comp["difference"]==3. and comp["changed"]==15
    b[3,0]=np.nan
    comp=check.comparison(a,b)
    assert comp["invalid"]==comp["one_invalid"]==1
    assert comp["left_mean"]==0. and comp["right_mean"] is comp["max_abs"] is comp["difference"] is None
    a[3,0]=np.nan
    comp=check.comparison(a,b)
    assert comp["changed"]==14 and comp["one_invalid"]==0 and comp["invalid"]==1


def test_reference_only_change_affects_both_neural_and_fir_pairs():
    costs=np.ones((1,18,5,256,4),np.float32)
    costs[0,14,-1,17,0]=2.
    rows=check.prefixes(costs)
    assert len(rows)==400
    obs=[r for r in rows if r["changed"] and r["metric"]=="reference"]
    assert len(obs)==7 and all(r["horizon"]==500 and r["changed"]==1 and r["right"]=="F" for r in obs)
    assert {r["arm"] for r in obs}=={"zero","contrast","state","fir"}
    assert all(r["difference"]==1/256 for r in obs)
