"""EXP013A synthetic leakage, spectrum, control and decision checks."""
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

E = run_path(str(Path(__file__).resolve().parents[1] / "experiments/013a_collective_alignment.py"))


def fixture():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(50, 7))
    return x, x @ rng.normal(size=(7, 8)), x @ rng.normal(size=(7, 9))


def test_two_views_agree_with_historical_m4():
    x, y, _ = fixture()
    source, _ = E["A"]["fit"]("M4", E["A"]["view"](x[:40]), E["A"]["view"](y[:40]),
                                x[:40], y[:40], 60611, 40, 3, 3, None)
    means, blocks, _ = E["collective_fit"]((x[:40], y[:40]), 3)
    a = E["stable_scores"](*source.project(x[40:], y[40:]))
    b = E["stable_scores"](*E["project"](E["two_view"](means, blocks), x[40:], y[40:]))
    assert E["score_agreement"](a, b)["passed"]


def test_removing_z_preserves_output_and_fitting_uses_prefix_only():
    x, y, z = fixture()
    means, blocks, _ = E["collective_fit"]((x[:35], y[:35], z[:35]), 3)
    model = E["two_view"](means, blocks)
    changed = z.copy()
    changed[35:] += 100
    again = E["two_view"](*E["collective_fit"]((x[:35], y[:35], changed[:35]), 3)[:2])
    reduced = E["drop_auxiliary"](model)
    assert set(reduced) == set(E["KEYS"])
    for key in reduced:
        np.testing.assert_array_equal(model[key], reduced[key])
        np.testing.assert_array_equal(model[key], again[key])
    original = E["stable_scores"](*E["project"](model, x[35:], y[35:]))
    copy = E["stable_scores"](*E["project"](reduced, x[35:], y[35:]))
    np.testing.assert_array_equal(E["H"]["rank_scores"](original), E["H"]["rank_scores"](copy))


def test_zero_block_and_insufficient_rank_stop():
    x = np.arange(12, dtype=float)[:,None]
    with pytest.raises(ValueError, match="Zero"):
        E["collective_fit"]((x, np.ones_like(x)), 1)
    with pytest.raises(ValueError, match="Insufficient positive"):
        E["collective_fit"]((x, x), 2)


def test_tie_tolerance_rejects_material_inversion():
    ref = np.array([[.5, .5, 0]])
    near = np.array([[.5-1e-14, .5, 0]])
    far = np.array([[.5, .5, .7]])
    assert E["score_agreement"](ref, near)["passed"]
    assert E["score_agreement"](ref, near)["queries_with_rank_differences"] == 1
    assert not E["score_agreement"](ref, far)["passed"]
    assert E["score_agreement"](ref, far)["material_inversions"] > 0


def test_shuffle_is_zero_fixed_and_full_set_is_order_invariant():
    subsets = [E["A"]["training_order"](seed,256) for seed in E["SEEDS"]]
    for seed,order in zip(E["SEEDS"],subsets,strict=True):
        shuffle = E["shuffle_order"](order,seed)
        assert len(set(order)) == 256 and np.all(order[shuffle] != order)
        assert np.array_equal(np.sort(shuffle), np.arange(256))
    full = [E["A"]["training_order"](seed,800) for seed in E["SEEDS"]]
    maps = [order[E["shuffle_order"](order, seed)][np.argsort(order)]
            for order,seed in zip(full,E["SEEDS"],strict=True)]
    assert np.array_equal(maps[0],maps[1]) and np.array_equal(maps[1],maps[2])


@pytest.mark.parametrize(("effect","lo","hi","status"), [
    (.02,.001,.03,"PASS"), (.02,0.,.03,"INCONCLUSIVE"), (.01,0.,.019,"FAIL"),
    (.01,0.,.02,"INCONCLUSIVE"), (float("nan"),0.,.1,"INVALID"),
])
def test_decision_boundaries(effect,lo,hi,status):
    assert E["A"]["decision"](effect,lo,hi) == status


def test_grouped_counts_and_attribution():
    groups = {m:{s:np.full(200,n) for s in E["SEEDS"]}
              for m,n in (("collective",2),("M4",1),("shuffled_Z",2))}
    result = E["inference"](groups)
    assert result["primary"]["ci95"] == pytest.approx([.2,.2])
    assert result["status"] == "PASS" and not result["attribution_supported"]
    groups["shuffled_Z"] = {s:np.full(200,1) for s in E["SEEDS"]}
    assert E["inference"](groups)["attribution_supported"]
