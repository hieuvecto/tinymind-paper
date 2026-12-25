"""Regression checks for matched EXP016D data, parity and isolation."""
from pathlib import Path
from runpy import run_path
import subprocess
import sys

import numpy as np
import pytest

E = run_path(str(Path(__file__).resolve().parents[1] / "experiments/016d_backbone_swap.py"))


def test_cohort_projects_preserved_exp016c_order():
    names = [f"id{i:04d}" for i in range(2500)]
    ledger = {"orders": {"61601": list(reversed(names))}}
    order = E["cohort"](ledger, names, 61601)
    assert order == list(range(2499, 99, -1))
    ledger["orders"]["61601"][1] = ledger["orders"]["61601"][0]
    with pytest.raises(ValueError, match="repeated"):
        E["cohort"](ledger, names, 61601)


def test_exact_ranking_hash_and_group_parity_gate():
    row = {"absolute_error": 0., "groups_match": True, "ranking_sha256_match": True}
    assert E["passed_parity"]([row] * 42)
    assert not E["passed_parity"]([row] * 41)
    for field, bad in (("absolute_error", 1e-10), ("groups_match", False), ("ranking_sha256_match", False)):
        assert not E["passed_parity"]([row] * 41 + [{**row, field: bad}])


def test_paired_bootstrap_and_decision_edges():
    groups = {("T", 60611): np.full(200, 3)}
    for seed in E["DRAWS"]:
        for arm, hits in (("Large", 2), ("Small", 1), ("Large_D", 2), ("Large_SHUFFLED", 0)):
            groups[arm, seed] = np.full(200, hits)
    values = E["boot"](groups)
    np.testing.assert_allclose(values["Large_minus_Small"]["ci95"], [.2, .2], atol=1e-15, rtol=0)
    assert E["primary_decision"](.02, .0001, .05) == "PASS"
    assert E["primary_decision"](.019, 0, .02) == "INCONCLUSIVE"
    assert E["primary_decision"](.01, -.01, .019) == "FAIL"
    assert E["quality_decision"](-.02, -.01) == "INCONCLUSIVE"
    assert E["quality_decision"](-.019, .01) == "PASS"
    assert E["quality_decision"](-.1, -.02001) == "FAIL"


def test_balanced_order_and_cost_thresholds():
    for slot in range(3):
        assert {row[slot] for row in E["ORDER"]} == {"T", "Small", "Large"}
    assert E["cost_decision"](5, .25) == "PASS"
    assert E["cost_decision"](4.99, .2) == "FAIL"
    assert E["cost_decision"](5.1, .25001) == "FAIL"


def test_isolated_worker_cannot_read_teacher(tmp_path):
    head, teacher = tmp_path / "head", tmp_path / "teacher"
    head.write_bytes(b"student")
    teacher.write_bytes(b"teacher")
    code = "import pathlib,sys; assert pathlib.Path(sys.argv[1]).read_bytes()==b'student'; assert not pathlib.Path(sys.argv[2]).exists()"
    command = E["A"]["isolated_command"]([sys.executable, "-c", code, str(head), str(teacher)], [sys.prefix], [head])
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
