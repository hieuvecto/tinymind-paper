"""Tests of EXP016C exclusion, pairing, parity and locked decisions."""
from collections import defaultdict
from pathlib import Path
from runpy import run_path
import subprocess
import sys

import numpy as np

EXP = run_path(str(Path(__file__).resolve().parents[1] / "experiments/016c_ridge_scaling.py"))
P = EXP["P"]


def test_eligibility_filters_pinned_identity_and_caption_overlap():
    row = {"file_name": "123_example.jpg", **{f"caption_{i}": f"Text {i}" for i in range(5)}}
    blocked = defaultdict(set, {"caption": {"text 0"}, "photo": {700}})
    assert P["filter_metadata"](row, "digest", blocked) == "duplicate_caption"
    blocked["caption"].clear()
    assert P["filter_metadata"](row, "digest", blocked) is None
    blocked["photo"].add(123)
    assert P["filter_metadata"](row, "digest", blocked) == "duplicate_photo"
    assert P["caption"]("Ｔext    0") == "text 0"


def test_sorted_permutations_and_nested_samples():
    ids = [f"photo_{i:04d}" for i in reversed(range(4200))]
    for seed in EXP["SEEDS"]:
        full = P["choose"](ids, 4000, seed)
        assert len(set(full)) == 4000
        assert set(full) <= set(ids)
        assert full == P["choose"](sorted(ids), 4000, seed)
        assert full[:800] == P["choose"](ids, 800, seed)
        assert full[:2400] == P["choose"](ids, 2400, seed)
    assert P["choose"](ids, 2400, 61601) != P["choose"](ids, 2400, 61602)


def test_shuffle_only_changes_the_added_targets():
    targets = np.arange(3200*2).reshape(-1, 2)
    result, order = EXP["shuffle_added"](targets, 61601, 3200)
    np.testing.assert_array_equal(result[:800], targets[:800])
    np.testing.assert_array_equal(np.sort(order), np.arange(2400))
    np.testing.assert_array_equal(result[800:], targets[800:][order])
    assert np.all(order != np.arange(2400))


def test_strict_parity_covers_metrics_groups_and_ranking():
    row = {"absolute_error": 1e-12, "groups_match": True, "ranking_sha256_match": True}
    assert EXP["parity_passes"]([row]*18)
    assert not EXP["parity_passes"]([row]*17)
    for name, bad in (("absolute_error", float("nan")), ("absolute_error", 1e-11),
                      ("groups_match", False), ("ranking_sha256_match", False)):
        assert not EXP["parity_passes"]([row]*17 + [{**row, name: bad}])


def test_cluster_bootstrap_pairs_original_images_over_three_draws():
    groups = {(800, 60611, "S"): np.full(200, 2), (800, 60611, "T"): np.full(200, 4)}
    for seed in EXP["SEEDS"]:
        for arm in ("S", "S_FIXED", "S_SHUFFLED", "D"):
            groups[3200, seed, arm] = np.full(200, 3 if arm == "S" else 2)
    result = EXP["decisions"](groups, [800, 3200])
    assert result["primary"] == "PASS" and result["quality_vs_T"] == "FAIL"
    recovered = result["contrasts"]["3200"]["S_minus_S800"]
    np.testing.assert_allclose(recovered["ci95"], [.2, .2], rtol=0, atol=1e-15)
    assert EXP["decisions"](groups, [800])["primary"] == "BLOCKED"


def test_teacher_assets_hidden_from_student_namespace(tmp_path):
    head, teacher = tmp_path / "head", tmp_path / "teacher"
    head.write_bytes(b"student")
    teacher.write_bytes(b"hidden")
    code = "import pathlib,sys; assert pathlib.Path(sys.argv[1]).read_bytes()==b'student'; assert not pathlib.Path(sys.argv[2]).exists()"
    args = EXP["A"]["isolated_command"]([sys.executable, "-c", code, str(head), str(teacher)], [sys.prefix], [head])
    complete = subprocess.run(args, capture_output=True, text=True)
    assert complete.returncode == 0, complete.stderr
