from itertools import product

import pytest

from paper.wave10.review import risk_refine_review as r


def test_complete_subdivision_accounts_for_holds_and_forced_early():
    arcs={k:[-4,-2] for k in product(range(r.N),repeat=2)}
    arcs[7,7]=[-5,-1]
    late=[{"eligible":[-8,3]}]
    assert r.recombine(None,[1],[],3,arcs)==[-5,-1]
    assert r.recombine([-4,7],[1],[],3,arcs)==[-4,-1]
    assert r.recombine([-4,7],[1,2],late,3,arcs)==[-8,3]
    assert r.recombine([-4,7],[1,2,3],late,3,arcs)==[-8,3]
    with pytest.raises(ValueError):
        r.recombine([1,7],[1],[],3,arcs)
    with pytest.raises(ValueError):
        r.recombine(None,[1,2],[],3,arcs)
    arcs[0,0]=None
    assert r.recombine([-6,9],[1],[],3,arcs)==[-6,9]
    assert r.recombine(None,[1],[],3,arcs) is None
    del arcs[0,0]
    with pytest.raises(ValueError):
        r.recombine([-4,7],[1],[],3,arcs)


def test_command_line_preserves_the_polynomial_module(monkeypatch,tmp_path):
    observed=[]
    def inspect(root,out):
        assert root==tmp_path and out==tmp_path/"out"
        observed.append(r.p.z.a.near(0,r.Z))
    monkeypatch.setattr(r,"report",inspect)
    r.main([str(tmp_path),str(tmp_path/"out")])
    assert observed==[0]
