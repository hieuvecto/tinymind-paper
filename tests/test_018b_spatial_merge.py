from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch

M = run_path(str(Path(__file__).resolve().parents[1]/"experiments/018b_spatial_merge.py"))


@pytest.mark.parametrize("rate,expected", [
    (100, list(range(16))),
    (75, [.5, 2, 3, 4, 5, 6.5, 8, 9, 10.5, 12.5, 14, 15]),
    (50, [.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5]),
])
def test_labeled_grid(rate, expected):
    values = torch.arange(-1, 16, dtype=torch.float32).view(1, 17, 1)
    out = M["merge"](values, M["plan"](torch, rate, 4, 4))
    assert out.flatten().tolist() == [-1, *expected]


@pytest.mark.parametrize("rate,n", [(100, 257), (75, 193), (50, 129)])
def test_contribution_matrix(rate, n):
    inputs = torch.eye(257).unsqueeze(0)
    out = M["merge"](inputs, M["plan"](torch, rate))
    assert out.shape == (1, n, 257)
    assert torch.equal(inputs[:, 0], out[:, 0])
    assert ((out > 0).sum(1) == 1).all() and (out.sum(2) == 1).all()
    assert torch.equal(inputs[0], torch.eye(257))


def test_bad_shape():
    with pytest.raises(ValueError):
        M["groups"](3, 4, 75)


def test_decisions():
    decide = M["decisions"]
    assert decide(-1, 0, 1.2)["overall"] == decide(-2, -1, 1.3)["overall"] == "INCONCLUSIVE"
    assert decide(-.99, 0, 1.20)["overall"] == "PASS"
    assert decide(-2, -1.01, 2)["overall"] == decide(0, 1, 1.19)["overall"] == "FAIL"


def test_diagnostic_cannot_rescue():
    hits = {(r, d): np.full(1000, {50: 5, 75: 0, 100: 1}[r]) for r in M["RATES"] for d in M["DRAWS"]}
    result = M["inference"](hits, [dict(rate=r, seconds=r/100) for r in M["RATES"]]*180)
    assert result["versus_100"][75]["ci95_pp"] == [-20, -20]
    assert result["overall"] == "FAIL" and result["cost"] == "PASS"


def test_shard_write_and_reassembly(tmp_path, monkeypatch):
    # Exercise both output rates and a partial batch without model assets.
    extract = M["extract"]
    scope = extract.__globals__
    monkeypatch.setitem(scope, "pixels", lambda proc, paths: torch.tensor(paths).view(-1, 1))
    monkeypatch.setitem(scope, "prefix", lambda model, x: x)
    monkeypatch.setitem(scope, "suffix", lambda model, x, rate: x+rate)
    for split, size in (("train", 2539), ("gallery", 501)):
        M["write"](tmp_path/f"{split}.json", list(range(size)))
    for core in (0, 1):
        extract(torch, None, None, {r: r for r in M["RATES"]}, tmp_path, core)
    for split, size, rates in (("train", 2539, (75, 50)), ("gallery", 501, M["RATES"])):
        for rate in rates:
            np.testing.assert_array_equal(M["load"](tmp_path, split, rate)[:, 0], np.arange(size)+rate)
