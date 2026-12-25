"""EXP018E invariants, without private assets."""
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

E = run_path(str(Path(__file__).resolve().parents[1]/"experiments/018e_holdout_replication.py"))
S = E["S"]
B = E["OLD"]


def test_schedule():
    plan = S["timing_plan"]()
    assert plan == S["timing_plan"]()
    assert len(set(plan["images"])) == 60 and len(plan["rounds"]) == 5
    for pairs in plan["rounds"]:
        assert len(pairs) == 180
        for d in E["DRAWS"]:
            assert sorted(i for i, j, _ in pairs if j == d) == sorted(plan["images"])
            assert sum(r == 100 for _, j, r in pairs if j == d) == 30


def test_exclusions():
    task = None, dict(id=5), None, "a", [(7, "Test")], {S["key"]("Test")}
    for k, v in dict(images=5, photos="a", captions=7, keys=S["key"](" TEST ")).items():
        seen = dict(images=set(), photos=set(), captions=set(), keys=set())
        assert not S["overlap"](task, seen)
        seen[k].add(v)
        assert S["overlap"](task, seen)


def test_fixed_merge():
    import torch
    assert E["RATES"] == (100, 75)
    h = torch.arange(257, dtype=torch.float32).reshape(1, 257, 1)
    out = B["merge"](h, B["plan"](torch, 75)).flatten()
    assert len(out) == 193 and out[:4].tolist() == [0, 1.5, 3, 4]
    assert len(B["groups"](16, 16, 75)) == 192


def test_decisions():
    decide = B["decisions"]
    assert decide(-1, 0, 1.2)["overall"] == "INCONCLUSIVE"
    assert decide(-2, -1, 1.2)["overall"] == "INCONCLUSIVE"
    assert decide(-2, -1.01, 1.2)["overall"] == "FAIL"
    assert decide(-.99, 0, 1.2)["overall"] == "PASS"
    assert decide(-.99, 0, 1.199)["overall"] == "FAIL"


def test_clusters_and_missing_call():
    plan = S["timing_plan"]()
    rows = [dict(round=r, image=i, draw=d, rate=a, seconds=a/100)
            for r, pairs in enumerate(plan["rounds"], 1) for i, d, first in pairs for a in (first, 175-first)]
    groups = {(a, d): np.full(1000, int(a == 100), dtype=np.uint8) for a in E["RATES"] for d in E["DRAWS"]}
    result = E["inference"](groups, rows, plan["images"])
    assert result["ci95_pp"] == [-20, -20] and result["cleared"] == 5
    assert result["ci95_ratio"] == [4/3, 4/3]
    with pytest.raises(ValueError, match="incomplete timing"):
        E["inference"](groups, rows[1:], plan["images"])
