from pathlib import Path
import numpy as np
import pytest
from paper.wave10.review import risk_one_phase as p


def test_sum_arc():
    d=np.array([[.72,.69],[1.34,.81],[.9,.9]])
    np.testing.assert_allclose(p.interval(d,0,0),[.66,1.4])
    np.testing.assert_allclose(p.interval(d,0,1),[.6,.9])
    np.testing.assert_allclose(p.interval(d,2,1),[.6,1.4])
    with pytest.raises(ValueError):
        p.interval(np.zeros((3,2)),0,0)


def test_assignments_and_admissibility():
    rows=p.roster("sweep")+p.roster("resolve")
    assert len({(c["turn"],c["axis"],c["scheme"],c["env"]) for c in rows})==len(rows)==90
    for env in p.SEGMENTS:
        q=Path("results/wave10_risk/flux_demo")/(env+".npz")
        if not q.exists():
            pytest.skip("optional small fixtures")
        case=p.read(q,env)
        first=case["after"][0].copy()
        for t in p.SEGMENTS[env]:
            for a in (0,1):
                x,m=p.change(case,t,a)
                assert len(set(m["values"]))==5 and all(m["lower"]<v<m["upper"] for v in m["values"])
                mask=np.zeros_like(first,bool)
                mask[t-50:m["end"]-50,a]=True
                assert np.array_equal(x["after"][:,~mask],np.tile(first[~mask],(5,1)))
        np.testing.assert_array_equal(case["after"][0],first)
        with pytest.raises(ValueError):
            p.change(case,49,1)
        with pytest.raises(ValueError):
            p.change(case,56,1)


def test_schedule_error():
    env="jets"
    path=Path("results/wave10_risk/flux_demo/jets.npz")
    if not path.exists():
        pytest.skip("optional fixture")
    u=p.read(path,env)
    fp=np.concatenate((u["before"],u["after"][0]))
    fp[62,2]+=.1
    with pytest.raises(ValueError):
        p.angles(fp)
