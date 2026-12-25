from collections import Counter
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

M = run_path(str(Path(__file__).resolve().parents[1]/"experiments/017a_independent_direct.py"))


def test_exclusions():
    s = M["S"]
    task = (0, {"id": 1}, "", 2, [(3, "A")], {s["key"](" A ")})
    for field, item in zip(("images", "photos", "captions", "keys"), (1, 2, 3, "a")):
        seen = {k: set() for k in ("images", "photos", "captions", "keys")}
        assert not s["overlap"](task, seen)
        seen[field].add(item)
        assert s["overlap"](task, seen)


def test_balanced():
    rows = list(M["schedule"]())
    assert len(set(i for i, *_ in rows)) == 60
    assert set(Counter((i, arm) for i, _, _, arm in rows).values()) == {3}
    assert Counter((d, p, a) for _, d, p, a in rows) == {
        (d, p, a): 20 for d in M["DRAWS"] for p in range(3) for a in M["ARMS"]}


def test_thresholds():
    decide = M["decision"]
    assert decide(2, .01, 3) == "PASS"
    assert decide(2, 0, 4) == decide(1, -1, 2) == "INCONCLUSIVE"
    assert decide(1, 0, 1.99) == "FAIL"
    with pytest.raises(ValueError):
        decide(np.nan, 0, 1)


def test_cluster_inference():
    data = {(a, d): np.full(1000, int(a == "Large")) for a in M["ARMS"] for d in M["DRAWS"]}
    assert M["inference"](data)["Large-Small"]["ci95_pp"] == [20, 20]


def test_parity_rejects_rank_change():
    key = "Small_D", 61601
    rank = np.tile([0, 1], (5, 1))
    rel = rank == 0
    stats, groups = M["L"]["summarize"](rank, rel)
    rows = M["D"]["parity"](key, rank, rel, {key: dict(stats, ranking_sha256="wrong")}, {key: groups})
    assert all(r["groups_match"] and not r["ranking_sha256_match"] for r in rows)
