"""Independent checks for train-only sensor design."""
import pytest
import torch

from pde_wm.wave10.design import order
from pde_wm.wave10.recipes import recipe


def test_greedy_scores_equal_full_refits():
    gen = torch.Generator().manual_seed(819)
    raw = torch.randn(23, 9, dtype=torch.double, generator=gen)
    cov = raw.T @ raw
    cross = cov @ torch.randn(9, 5, dtype=torch.double, generator=gen)
    idx, drops = order(cov, cross, 7, .36)
    chosen, prior = [], 0.
    for j, expected in zip(idx.tolist(), drops):
        scores = {}
        for site in set(range(9))-set(chosen):
            rows = chosen+[site]
            gram = cov[rows][:, rows]+.36**2*torch.eye(len(rows), dtype=cov.dtype)
            scores[site] = float((cross[rows].T @ torch.linalg.solve(gram, cross[rows])).trace())
        assert max(scores, key=scores.get) == j
        assert scores[j]-prior == pytest.approx(expected, abs=1.e-10)
        prior = scores[j]
        chosen.append(j)


def test_labels_change_first_site():
    cov = torch.eye(4)
    target = torch.ones(4,1)
    target[2] = 3.
    assert order(cov,target,2,.1)[0].tolist()==[2,0]
    with pytest.raises(ValueError):
        order(cov,target,5,.1)


def test_geometry_recipes_have_matched_pairs():
    rows = list(recipe("grid_test", ["turb"]))
    assert len(rows)==3*2*4
    assert all(r["seed"]==42 if r["arms"][0][0]=="fir" else r["seed"] in [101,102,103] for r in rows)
    with pytest.raises(ValueError):
        list(recipe("grid_train", ["turb"], [310017]))
