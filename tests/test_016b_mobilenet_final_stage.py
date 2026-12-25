"""Protocol checks for matched final-block tuning."""
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch
from torch import nn

E = run_path(str(Path(__file__).resolve().parents[1] / "experiments/016b_mobilenet_final_stage.py"))
M = E["M"]


def test_draws_respect_nested_budget_and_pairing():
    for n in (200, 400, 800):
        batch = M["schedule"](162011, n)
        assert batch.shape == (320, 32)
        np.testing.assert_array_equal(batch, M["schedule"](162011, n))
        np.testing.assert_array_equal(np.sort(batch.ravel()[:n]), np.arange(n))
        assert batch.max() == n - 1
        assert not np.array_equal(batch, M["schedule"](162012, n))


def test_initial_weights_paired_and_parameter_counts_match():
    last = nn.Sequential(nn.Conv2d(96, 576, 1), nn.BatchNorm2d(576), nn.Hardswish())
    linear = M["Student"](last, 162011, False, False)
    gelu = M["Student"](last, 162011, True, True)
    assert M["state_hashes"](linear) == M["state_hashes"](gelu)
    assert sum(x.numel() for x in linear.head.parameters()) == 77_984
    assert not any(p.requires_grad for p in linear.block.parameters())
    assert all(p.requires_grad for p in gelu.block.parameters())
    assert all(not part.training for part in gelu.modules())


def test_tuning_changes_only_allowed_state():
    torch.set_num_threads(1)
    torch.manual_seed(99)
    base = nn.Module()
    base.features = nn.Sequential(*[nn.Identity() for _ in range(12)],
                                  nn.Sequential(nn.Conv2d(96, 576, 1), nn.BatchNorm2d(576), nn.Hardswish()))
    before = M["state_hashes"](base)
    x = torch.randn(16, 96, 2, 2)
    y = M["normal"](torch.randn(16, 32))
    batch = M["schedule"](162011, len(x), updates=2, batch_size=4)
    tuned, trace, _, changes, _ = M["train"](base, "T_GELU", 162011, batch, x, y)
    assert len(trace) == 2 and np.isfinite(trace).all()
    assert any(k.startswith("block.") for k in changes)
    assert all("running" not in k and "tracked" not in k for k in changes)
    assert before == M["state_hashes"](base)
    with pytest.raises(ValueError):
        M["changes"]({"buffer": "a"}, {"buffer": "b"}, set())
    torch.testing.assert_close(torch.linalg.vector_norm(tuned(x), dim=-1), torch.ones(len(x)))


def test_nonfinite_and_zero_feature_rejected():
    for tensor in (torch.zeros(2, 32), torch.full((2, 32), float("nan"))):
        with pytest.raises(ValueError):
            M["normal"](tensor)


def test_cluster_bootstrap_and_registered_gate():
    counts = {"F_LINEAR": 1, "F_GELU": 1, "T_LINEAR": 2, "T_GELU": 3, "T_TEXT": 2, "T_SHUFFLED": 0}
    groups = {(budget, seed, arm): np.full(200, value) for budget in M["BUDGETS"] for seed in M["SEEDS"]
              for arm, value in counts.items()}
    groups.update({(800, 60611, arm): np.full(200, 1) for arm in ("T", "S", "D")})
    summary, comparisons = E["bootstrap"](groups)
    np.testing.assert_allclose(summary["800"]["tuning_gelu"]["ci95"], [.4, .4], atol=1e-15, rtol=0)
    np.testing.assert_allclose(summary["800"]["interaction"]["ci95"], [.2, .2], atol=1e-15, rtol=0)
    np.testing.assert_allclose(comparisons["T_GELU_minus_T"]["ci95"], [.4, .4], atol=1e-15, rtol=0)
    assert E["decision"](.02, 0.001, .04) == "PASS"
    assert E["decision"](.02, 0, .04) == "INCONCLUSIVE"
    assert E["decision"](.01, -.001, .0199) == "FAIL"
    assert E["decision"](.01, -.001, .02) == "INCONCLUSIVE"

def test_student_transport_preserves_float32_scoring():
    gallery = np.random.default_rng(43).normal(size=(20, 32)).astype(np.float32)
    query = np.random.default_rng(77).normal(size=(16, 32))
    framed = json.loads(json.dumps({"vectors": gallery.tolist()}))
    reconstructed = E["unpack_student_gallery"](framed)
    assert reconstructed.dtype == gallery.dtype
    np.testing.assert_array_equal(reconstructed, gallery)
    np.testing.assert_array_equal(E["A"]["rank"](query, reconstructed), E["A"]["rank"](query, gallery))
