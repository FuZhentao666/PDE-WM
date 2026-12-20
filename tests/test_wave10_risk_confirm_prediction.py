import numpy as np
import pytest

from paper.wave10.review import risk_confirm_prediction as cp


def toy(y,p):
    d={}
    for j,(a,b) in enumerate(zip(y,p,strict=True)):
        for k,(e,q) in enumerate(zip(a,b,strict=True)):
            col=(e,q,e,q,np.ones_like(q))
            d[j,k]=col,cp.sc.scores(*col)[0]
    return d


def brute(y,p):
    out=np.zeros((4,2),int)
    for b,c,i in zip(*np.where(y==1),strict=True):
        for bb,cc,ii in zip(*np.where(y==0),strict=True):
            index=3 if b!=bb else 0 if c==cc else 1 if i==ii else 2
            out[index]+=1,1+int(np.sign(p[b,c,i]-p[bb,cc,ii]))
    return out


def test_probability_ties_and_exact_pair_partition():
    rng=np.random.default_rng(63)
    y=rng.integers(0,2,(4,3,9))
    p=rng.integers(0,6,y.shape)*.2
    cells=toy(y,p)
    s,_=cp.totals(list(cells.values()))
    q=cp.rank_view(cells,range(3),np.eye(4),s)
    for axis,row in zip(("same_cell","matched_other_condition","unmatched_other_condition","between_fits"),
                        brute(y,p),strict=True):
        np.testing.assert_array_equal([q[axis+"_pairs"],q[axis+"_concordance2"]],row)
    z=brute(y,p).sum(0)
    assert np.isclose(s["auroc"],z[1]/(2*z[0]))
    assert np.isclose(s["conditional_centered"]+s["conditional_bias"],s["brier"])
    assert np.isclose(s["excess_centered"],s["conditional_prediction_var"]-2*s["conditional_cov"])


def test_mixture_without_an_informative_cell():
    y=np.array([[[0]*3,[1]*3],[[0]*3,[1]*3]])
    p=.1+.8*y
    cells=toy(y,p)
    s,bins=cp.totals(list(cells.values()))
    q=cp.rank_view(cells,range(2),np.eye(2),s)
    assert s["auroc"]==q["matched_other_condition_auc"]==q["unmatched_other_condition_auc"]==1
    assert not np.isfinite(s["conditional_auc"]) and np.isnan(q["same_cell_auc"])
    assert q["same_cell_zero_draws"]==2 and q["same_cell_pairs"]==0 and q["matched_other_condition_pairs"]==6
    assert s["constant_positive"]==s["constant_negative"]==2 and s["two_class"]==0
    assert np.isclose(s["conditional_bias"],.01) and np.isclose(s["conditional_centered"],0.)
    assert bins[:,0].sum()==12


def test_absent_class_in_one_resampled_fit_and_invalid_rows():
    y=np.array([[[1,0]],[[0,0]]])
    p=y*.2
    cells=toy(y,p)
    s,_=cp.totals(list(cells.values()))
    q=cp.rank_view(cells,[0],np.eye(2),s)
    assert q["same_cell_auc"]==1 and q["same_cell_zero_draws"]==1 and np.isnan(q["same_cell_lo"])
    p[1,0,0]=np.nan
    cells=toy(y,p)
    s,_=cp.totals(list(cells.values()))
    q=cp.rank_view(cells,[0],np.eye(2),s)
    assert np.isnan(s["auroc"]) and s["incomplete"]==1 and s["n"]==4
    assert np.isnan(s["no_auc"]) and np.isnan(q["same_cell_pairs"])
    with pytest.raises(ValueError):
        cp.partition(y[1],p[1])


def test_best_after_condition_average():
    models=list(cp.blocks.SIMPLE)+["head"]
    data={}
    for j in range(2):
        for c in range(2):
            costs=[.02,.9,.6,.4,.3] if c else [.9,.02,.6,.4,.3]
            data["test",j,"raw",c]={"prefix":{"loss50":{k:dict(mae=z,brier=z) for k,z in zip(models,costs)}}}
    def summary():
        return list(cp.comparison(data,"test","raw","prefix","loss50","head","both",models,range(2),np.eye(2)))[0]
    a=summary()
    assert np.isclose(a["mae_reference"],.4) and np.isclose(a["brier_improvement"],.1)
    assert np.isclose(a["mae_margin"],.092) and np.isclose(a["brier_margin"],.098)
    data["test",0,"raw",0]["prefix"]["loss50"]["sensor_norm"]["mae"]=None
    b=summary()
    assert np.isnan(b["mae_margin"]) and b["mae_invalid"]==1 and b["mae_wins"]==1
    assert b["brier_wins"]==2
