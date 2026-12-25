"""Small CPU checks for the registered EXP016A controls."""
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/016a_compact_encoder_distillation.py"
EXP = run_path(str(SCRIPT))


def test_ridge_with_intercept_and_unit_source_features():
    rng = np.random.default_rng(51)
    x = rng.normal(size=(100, 8))
    targets = EXP["unit"](x) @ rng.normal(size=(8, 3)) + [1.5, -2, 3]
    head = EXP["ridge"](x, targets, 1e-8)
    np.testing.assert_allclose(EXP["apply_head"](3*x, head), targets, atol=1e-8, rtol=0)


def test_image_groups_never_cross_folds():
    grouping = np.repeat(np.arange(14), 3)
    folds = list(EXP["folds"](grouping))
    np.testing.assert_array_equal(np.sort(np.concatenate([val for _, val in folds])), np.arange(42))
    for train, val in folds:
        assert not set(grouping[train]) & set(grouping[val])
    repeats = list(EXP["folds"](grouping))
    for actual, repeat in zip(folds, repeats, strict=True):
        for a, b in zip(actual, repeat, strict=True):
            np.testing.assert_array_equal(a, b)


def test_bootstrap_and_negative_control():
    groups = {"S": np.array([4, 4, 4]), "T": np.array([3, 3, 3]),
              "D": np.array([4, 4, 4]), "C": np.array([5, 5, 5]), "SHUFFLED": np.array([2, 2, 2])}
    a = EXP["bootstrap"](groups)
    np.testing.assert_allclose(a["S-T"]["ci95"], [0.2, 0.2], atol=1e-15, rtol=0)
    assert a["S-D"]["ci95"] == [0.0, 0.0]
    assert a == EXP["bootstrap"](groups)
    shuffled = EXP["A"]["shuffled_indices"](np.random.default_rng(161021), 800)
    np.testing.assert_array_equal(np.sort(shuffled), np.arange(800))
    assert np.all(shuffled != np.arange(800))


def test_decision_boundaries():
    assert EXP["quality"](-.02, .1) == "PASS"
    assert EXP["quality"](-.05, -.020001) == "FAIL"
    assert EXP["quality"](-.05, -.02) == "INCONCLUSIVE"
    assert EXP["efficiency"](2, True) == "PASS"
    assert EXP["efficiency"](2, False) == "FAIL"
    assert EXP["efficiency"](1.9, True) == "FAIL"
    assert EXP["efficiency"](None, True) == "UNEVALUATED"


def test_stable_cosine_retrieval():
    order = EXP["rank"](np.array([[1., 0.], [0., 1.]]), np.array([[1., 0.], [1., 0.], [0., 1.]]))
    np.testing.assert_array_equal(order, [[0, 1, 2], [2, 0, 1]])


def test_read_allowlist_in_fresh_process(tmp_path):
    good = tmp_path / "allowed"
    bad = tmp_path / "blocked"
    good.write_text("student")
    bad.write_text("teacher")
    code = """
from pathlib import Path
from runpy import run_path
import sys
w = run_path(sys.argv[1])
assert Path(sys.argv[2]).read_text() == "student"
assert w["deny_probes"]({"teacher": sys.argv[3]}) == {"teacher": 2}
"""
    worker = SCRIPT.with_name("016a_image_worker.py")
    command = EXP["isolated_command"](
        [sys.executable, "-c", code, str(worker), str(good), str(bad)],
        [sys.prefix], [worker, good])
    result = subprocess.run(command, capture_output=True, text=True,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert result.returncode == 0, result.stderr
