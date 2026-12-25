"""Targeted unit tests for the EXP015B exclusions, controls and paired inference."""
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN = run_path(str(ROOT / "experiments/015b_independent_shared_subspace.py"))
SELECT = run_path(str(ROOT / "scripts/015b_select.py"))


def test_overlap_rejects_historical_photo_caption_id_and_text():
    old = dict(images={1}, photos={2}, captions={3}, keys={"same"})
    new = dict(images=set(), photos={4}, keys={"accepted"})
    overlap = SELECT["overlap"]
    assert overlap(10, 2, [(5, "fresh")], {"fresh"}, old, new) == "historical_image_or_photo_id"
    assert overlap(10, 8, [(3, "fresh")], {"fresh"}, old, new) == "historical_caption_id_or_normalized_key"
    assert overlap(10, 8, [(5, "same")], {"same"}, old, new) == "historical_caption_id_or_normalized_key"
    assert overlap(10, 8, [(5, "new")], {"accepted"}, old, new) == "duplicate_accepted_normalized_caption"
    assert overlap(10, 8, [(5, "fresh")], {"fresh"}, old, new) is None


def test_shuffle_is_deterministic_and_no_fixed_points():
    rng = RUN["A"]["rng_for"]
    shuffle = RUN["A"]["shuffled_indices"]
    a = shuffle(rng(60611, 800, 32, 3, 2), 800)
    assert np.array_equal(a, shuffle(rng(60611, 800, 32, 3, 2), 800))
    assert np.array_equal(np.sort(a), np.arange(800)) and np.all(a != np.arange(800))


def test_cluster_bootstrap_decision_and_diagnostic():
    g = {m: {seed: np.full(5, rate) for seed in RUN["SEEDS"]}
         for m, rate in zip(RUN["METHODS"], [.1, .3, 0., .2, .12], strict=True)}
    result = RUN["inference"](g, .005)
    assert result["status"] == "PASS"
    assert result["bootstrap_resamples"] == 10000 and result["held_out_images"] == 5
    assert result["primary"]["ci95"] == pytest.approx([.2, .2])
    g["shuffled_pls"] = {seed: np.full(5, .1) for seed in RUN["SEEDS"]}
    assert RUN["inference"](g, .005)["negative_control"]["flagged"]


def test_stable_ties_and_multiple_positives():
    old = run_path(str(ROOT / "experiments/006a_flickr8k_alignment.py"))
    query, gallery = np.array([[1., 0.]]), np.array([[1., 0.], [1., 0.], [-1., 0.]])
    result, _ = RUN["A"]["retrieval"](old, query, gallery, np.array([[False, True, True]]))
    assert result["recall_at_1"] == 0 and result["mrr"] == .5
    assert result["map"] == pytest.approx((.5 + 2/3)/2)
