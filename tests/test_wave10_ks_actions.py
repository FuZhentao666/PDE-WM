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
