import numpy as np
from scripts.audit_wave10_ks_actions import paired,TIMES,SEGMENTS


def test_alternatives_use_whole_minus_carry():
    a = np.array([3.,1.,.5])
    b = np.array([1.,3.,.5])
    v = dict(true_w=a,true_c=b,first_w=a,first_c=b,projection_w=a,projection_c=b,
             whole_w=b,whole_c=a,carry_w=a,carry_c=b,rmse_c=a,rmse_w=b,
             gradient_c=a,gradient_w=b,diff_action=a)
    z = paired(v)
    np.testing.assert_array_equal(z["worse_better"],[1.,0.,0.])
    np.testing.assert_array_equal(z["save_six"],[2.,-2.,0.])
    np.testing.assert_array_equal(z["disagree"],[1.,0.,0.])
    np.testing.assert_array_equal(z["mean_regret_whole"],[2.,0.,0.])
    np.testing.assert_array_equal(z["mean_regret_carry"],[0.,2.,0.])
    np.testing.assert_array_equal(z["agreement_delta"],[1.,1.,0.])
    np.testing.assert_array_equal(z["delta_error"],z["delta_assimilation"]+z["delta_cross"])


def test_identical_plans_incur_no_choice_loss():
    g = np.random.default_rng(318)
    a,b,c,d = g.normal(size=(4,13,64))
    v = dict(true_w=a,true_c=a,first_w=b,first_c=b,projection_w=c,projection_c=c,
             whole_w=c,whole_c=c,carry_w=d,carry_c=d,rmse_c=b,rmse_w=a,
             gradient_c=b,gradient_w=a,diff_action=a*0)
    x = paired(v)
    assert (x["tied"]==1.).all()
    for key in ("save_six","mean_regret_carry","mean_regret_whole","disagree","delta_error","agreement_delta"):
        assert not x[key].any()
    assert sum((SEGMENTS[k] for k in ("initial","early","middle","late")),()) == TIMES


def test_independent_reduction_keeps_time_and_history_pairing():
    from scripts import audit_wave10_ks_block_branches as audit
    import pytest
    a = np.ones((2,13,16))
    a[1,1:]=3.
    b = np.full_like(a,.25)
    z = paired(dict(true_w=a,true_c=b,first_w=a,first_c=b,projection_w=a,projection_c=b,
                    whole_w=b,whole_c=a,carry_w=a,carry_c=b,rmse_c=a,rmse_w=b,
                    gradient_c=a,gradient_w=b,diff_action=a))
    doc = dict(meta={},identity={},missing_history_values=1,missing_probes=0,errors={},probes=audit.collapse(z))
    history,actions = audit.tables(({}, {}, []), doc)
    assert len(history)==5 and history[-1]["estimator"] is None
    assert len(actions)==15
    means = {(r["history"],r["segment"]):r["save_six"] for r in actions}
    assert means["both","initial"]==.75 and means["whole","late"]==.75
    assert means["carry","after_initial"]==2.75 and means["both","after_initial"]==1.75
    doc["probes"]["carry"][0]["worse_better"]=0.
    with pytest.raises(ValueError,match="Probe identity"):
        audit.tables(({}, {}, []), doc)


def test_large_opposite_signed_terms_rechecked_without_changing_the_direct_error():
    import pytest
    from scripts.audit_wave10_ks_actions import check_expansion
    y,t,b = [np.array([x]) for x in (-2.5412120819091797,-1.5390167236328125,83788.1171875)]
    m,d = b-t,y-b
    e,p,c,s = (y-t)**2,m*m,2*m*d,d*d
    assert not np.allclose(e,p+c+s,rtol=1.e-9,atol=1.e-10)
    original = e.copy()
    report = {}
    check_expansion(y,t,b,e,p,c,s,report)
    assert report["rechecked"]==1 and report["max_scaled"]<1.e-16 and report["max_abs"]>1.e-6
    np.testing.assert_array_equal(e,original)
    for slot in range(4):
        terms = [e,p,c,s]
        terms[slot] = terms[slot]+1.e-4
        with pytest.raises(ValueError,match="Corrupt contrast term"):
            check_expansion(y,t,b,*terms)
