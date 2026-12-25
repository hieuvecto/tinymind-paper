from collections import Counter
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch

M = run_path(str(Path(__file__).resolve().parents[1]/"experiments/018c_adaptive_pairing.py"))
plans = M["plans_for"](torch)


@pytest.mark.parametrize("pattern,vertical", [("horizontal", False), ("vertical", True),
                                              ("tie", False), ("zero", False)])
def test_orientation_and_original_scale(pattern, vertical):
    inputs = torch.zeros(1, 257, 2)
    inputs[:, 0] = -5
    for p in range(256):
        channel = {"vertical": p % 2, "horizontal": p//16 % 2, "tie": 0, "zero": 0}[pattern]
        if pattern != "zero":
            inputs[0, p+1, channel] = p+1
    merged, (mask, gap, norms) = M["pool"](inputs, "adaptive", plans)
    assert mask.shape == (1, 64) and (mask == vertical).all()
    assert torch.equal(inputs[:, 0], merged[:, 0])
    assert torch.equal(merged, M["direct"](torch, inputs, "adaptive")[0])
    if pattern in ("zero", "tie"):
        assert (gap == 0).all()
    assert (norms == 0).all().item() == (pattern == "zero")


@pytest.mark.parametrize("arm", M["ARMS"])
def test_shapes_batch_and_raster(arm):
    x = torch.randn(3, 257, 16, generator=torch.Generator().manual_seed(61803))
    pooled, stats = M["pool"](x, arm, plans)
    assert pooled.shape == (3, 257 if arm == "full" else 129, 16)
    for i in range(3):
        expected, choices = M["direct"](torch, x[i:i+1], arm)
        assert torch.equal(pooled[i:i+1], expected)
        if stats is not None:
            assert stats[0][i].tolist() == choices
            assert torch.equal(stats[0][i:i+1], M["pool"](x[i:i+1], arm, plans)[1][0])


def test_every_patch_once():
    mask = (torch.arange(64)[None, :] % 3 == 0)
    pairs = M["pairs_for"](mask, plans["tiles"])[0]
    for indices in (pairs, plans["horizontal"], plans["vertical"]):
        assert sorted(indices.flatten().tolist()) == list(range(256))
        assert (indices[:, 0].diff() > 0).all()
        assert ((indices[:, 1]-indices[:, 0] == 1) | (indices[:, 1]-indices[:, 0] == 16)).all()


def test_schedule():
    rows = list(M["schedule"]())
    assert len(rows) == len(set(rows)) == 720
    assert set(Counter((arm, draw, pos) for _, draw, pos, arm in rows).values()) == {15}
    assert set(Counter((image, draw, arm) for image, draw, _, arm in rows).values()) == {1}


def test_decisions():
    judge = M["decisions"]
    assert judge([.01, 1], [-.99, 0], 1.4)["overall"] == "PASS"
    assert judge([0, 1], [-1, 0], 2)["overall"] == "INCONCLUSIVE"
    assert judge([-1, 0], [0, 1], 2)["benefit"] == "FAIL"
    assert judge([1, 2], [-2, -1], 2)["quality"] == "INCONCLUSIVE"
    assert judge([1, 2], [-2, -1.01], 2)["overall"] == "FAIL"
    assert judge([1, 2], [0, 1], 1.399)["overall"] == "FAIL"


def test_inference():
    counts = {(a, d): np.full(1000, int(a != "horizontal")) for a in M["ARMS"] for d in M["DRAWS"]}
    timings = [dict(arm=a, seconds=2 if a == "full" else 1, pooling_seconds=0)
               for _, _, _, a in M["schedule"]()]
    result = M["inference"](counts, timings)
    assert result["adaptive_minus"]["horizontal"]["ci95_pp"] == [20, 20]
    assert result["full_over"]["adaptive"]["ci95"] == [2, 2]
    assert result["overall"] == "PASS"
