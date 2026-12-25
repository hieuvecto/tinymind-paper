"""Synthetic checks for EXP015A fitting, controls, retrieval and inference."""
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = run_path(str(ROOT / "experiments/015a_shared_latent_subspace.py"))
HIST = run_path(str(ROOT / "experiments/006a_flickr8k_alignment.py"))


def paired():
    rng = np.random.default_rng(187)
    shared = rng.normal(size=(128, 4))
    x = shared @ rng.normal(size=(4, 12)) + .03 * rng.normal(size=(128, 12))
    y = shared @ rng.normal(size=(4, 16)) + .03 * rng.normal(size=(128, 16))
    return x, y


def fit(method, x, y, d=4, lam=.01):
    return EXP["fit"](method, EXP["view"](x), EXP["view"](y), x, y, 60611, len(x), d, 3, lam)


def test_cca_recovers_shared_space_and_shuffle_is_weaker():
    x, y = paired()
    paired_fit, _ = fit("M3", x[:96], y[:96])
    shuffled, diag = fit("M6", x[:96], y[:96])
    positives = np.eye(32, dtype=bool)
    paired_score, _ = EXP["retrieval"](HIST, *paired_fit.project(x[96:], y[96:]), positives)
    shuffle_score, _ = EXP["retrieval"](HIST, *shuffled.project(x[96:], y[96:]), positives)
    assert paired_score["recall_at_1"] >= .95
    assert shuffle_score["recall_at_1"] <= .25
    assert diag["shuffle_fixed_points"] == 0


def test_rank_deficiency_is_skipped():
    n = np.arange(20, dtype=float)
    x = np.column_stack((n, n, n ** 2))
    assert EXP["view"](x).rank == 2
    with pytest.raises(EXP["RankSkip"]) as caught:
        fit("M3", x, x, d=3)
    assert caught.value.rank == 2


def test_training_only_preprocessing_and_grouped_split():
    rng = np.random.default_rng(4)
    text, images = rng.normal(size=(4000, 8)), rng.normal(size=(800, 8))
    classes = np.arange(4000).reshape(-1, 5)
    order = EXP["training_order"](60611, 64)
    folds = EXP["folds"](order)
    assert np.array_equal(np.sort(np.concatenate([valid for _, valid in folds])), np.sort(order))
    for train, valid in folds:
        assert not set(train) & set(valid)
        assert not set(classes[train].ravel()) & set(classes[valid].ravel())
    _, val = folds[0]
    xmut, ymut = text.copy(), images.copy()
    xmut[(val[:, None] * 5 + np.arange(5)).ravel()] += 500
    ymut[val] -= 200
    a = EXP["prepare_validation"](HIST, (text, images, classes), 60611, 64)[0]
    b = EXP["prepare_validation"](HIST, (xmut, ymut, classes), 60611, 64)[0]
    for i in (0, 1):
        np.testing.assert_array_equal(a[i].mean, b[i].mean)
        np.testing.assert_array_equal(a[i].basis, b[i].basis)
    assert not np.array_equal(a[4], b[4])
    assert not np.array_equal(a[5], b[5])


def test_multi_positive_retrieval_and_tie_order():
    q = np.array([[1., 0.], [-1., 0.]])
    g = np.array([[1., 0.], [1., 0.], [-1., 0.]])
    relevant = np.array([[False, True, True], [False, False, True]])
    summary, score = EXP["retrieval"](HIST, q, g, relevant)
    assert summary["recall_at_1"] == .5
    assert summary["recall_at_5"] == 1.
    assert summary["mrr"] == .75
    np.testing.assert_allclose(score[:, 4], [(1 / 2 + 2 / 3) / 2, 1.])


def test_deterministic_projection_storage_and_derangement():
    x, y = paired()
    for method in EXP["METHODS"]:
        lam = None if method in ("M1", "M4") else .1
        a, diag_a = fit(method, x, y, lam=lam)
        b, diag_b = fit(method, x, y, lam=lam)
        for left, right in zip(a.project(x[:7], y[:7]), b.project(x[:7], y[:7]), strict=True):
            np.testing.assert_array_equal(left, right)
        assert diag_a == diag_b
        assert a.storage()["fitted_bytes"] == 8 * a.storage()["parameters"]
    permutation = EXP["shuffled_indices"](np.random.default_rng(7), 12)
    assert np.array_equal(np.sort(permutation), np.arange(12))
    assert np.all(permutation != np.arange(12))


@pytest.mark.parametrize(("delta", "low", "high", "expected"), [
    (.02, .001, .03, "PASS"), (.02, 0., .03, "INCONCLUSIVE"),
    (.015, .003, .02, "INCONCLUSIVE"), (.015, -.01, .01999, "FAIL"),
    (.01, .03, .02, "INVALID"), (float("nan"), -.1, .2, "INVALID"),
])
def test_prespecified_decisions(delta, low, high, expected):
    assert EXP["decision"](delta, low, high) == expected


def test_bootstrap_clusters_and_fixed_seeds():
    pred = {m: {s: np.full(4, r) for s in EXP["SEEDS"]}
            for m, r in (("M1", .2), ("M3", .4), ("M6", 0.))}
    result = EXP["bootstrap"](pred, "M1", 1 / 200)
    assert result["clusters"] == 4 and result["bootstrap_draws"] == 5000
    assert result["status"] == "PASS" and not result["control"]["flagged"]
    assert result["primary"]["ci95"] == pytest.approx([.2, .2])
    assert set(result["primary"]["by_seed"].values()) == {.2}


def test_validation_tie_breaking():
    rows = [{"method": "M1", "recall_at_1": .2, "mrr": .4},
            {"method": "M2", "recall_at_1": .2, "mrr": .4}]
    assert EXP["optimal"](rows)["method"] == "M1"
    rows[1]["mrr"] = .401
    assert EXP["optimal"](rows)["method"] == "M2"
