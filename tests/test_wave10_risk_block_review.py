"""Synthetic paired blocks only. No read path to an active study."""
import copy
import numpy as np
import pytest
from paper.wave10.review import risk_inference as primary
from paper.wave10.review import risk_block_audit as cross


def fixture():
    rng=np.random.default_rng(123)
    rows=[]
    for env in ("jets","turb"):
        for i in range(32):
            def one(kind,cond):
                row=dict(env=env,block=i,kind=kind,condition=cond,arms={})
                rows.append(row)
                return row
            for tag in ("contrast","state"):
                d=one(tag,"base")
                for name in ("joint_zero_4","field_zero_4","fieldjoint_zero_4"):
                    x=11. if name=="fieldjoint_zero_4" and i<24 else 6. if i<25 else 3.
                    d["arms"][name]={"500":{"gain":x if name=="fieldjoint_zero_4" else 1.}}
            for kind in ("checked","raw"):
                for cond in (*cross.KNOWN,*cross.NOVEL):
                    r=one(kind,cond)
                    g=(3. if cond=="weaker" else -3.) if env=="turb" else (9. if cond!="phase_hold" else -9.)
                    if env=="jets" and i>=23 and cond=="phase_hold":
                        g=None
                    r["arms"][kind]={"500":{"gain":g}}
                    q={k:dict(brier=float(rng.uniform(.05,.2)),mae=float(rng.uniform(1.,6.)))
                       for k in (*cross.SIMPLE,"projected","temporal")}
                    r.update(prefix=dict(reversal50=q,loss50=q),pulse=dict(d50=q))
    return rows


def score(rows):
    tests=primary.test_family(cross.blocks(rows))
    w={e:primary.sample_weights(seed=seed) for e,seed in cross.SEEDS.items()}
    main={name:primary.primary(q,w[name.split("_")[0]]) for name,q in tests.items()}
    return dict(threshold=24,draws=20000,family_alpha=.05,primary=main)


def test_binomial_agreement_all_counts():
    for k in range(33):
        assert cross.probability(k)==primary.exact(k)
        for alpha in (.05,.05/8):
            np.testing.assert_allclose(cross.endpoints(k,1-alpha),primary.clopper_pearson(k,alpha=alpha),
                                       rtol=1.e-12,atol=1.e-13)


def test_equivalence_and_mutation():
    rows=fixture()
    ref=score(rows)
    decisions,_=cross.verify(rows,ref)
    assert [q["k"] for q in decisions[:3]]==[32,23,24]
    assert [q["reject"] for q in decisions[:3]]==[True,False,True]
    assert decisions[1]["invalid"]==9
    corrupt=copy.deepcopy(ref)
    corrupt["primary"]["turb_raw_prediction"]["margins"]["unseen_brier_above_002"]["blocks"][12]=None
    with pytest.raises(AssertionError):
        cross.verify(rows,corrupt)
    with pytest.raises(ValueError,match="assignment"):
        cross.blocks(rows+rows[:1])


def test_best_mean_is_not_mean_of_minima():
    z=fixture()
    d=cross.blocks(z)
    for j,cond in enumerate(cross.NOVEL):
        q=d["jets",0,"checked",cond]["prefix"]["reversal50"]
        for m,k in enumerate(cross.SIMPLE):
            q[k]["brier"]=.12 if k=="ridge" else (0. if j==m else .5)
        q["projected"]["brier"]=.117
    v=cross.margins(d,0)
    assert v["jets_checked_prediction"]["unseen_brier_above_002"]==pytest.approx(.001)
    q["ridge"]["brier"]=None
    assert np.isnan(cross.margins(d,0)["jets_checked_prediction"]["unseen_brier_above_002"])
