from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

M = run_path(str(Path(__file__).resolve().parents[1]/"experiments/018a_fixed_depth.py"))


def test_strict_bounds():
    decide = M["decisions"]
    assert decide(-.99, 0, 1.2)["overall"] == "PASS"
    assert decide(-1, 0, 1.2)["overall"] == "INCONCLUSIVE"
    assert decide(-2, -1, 1.2)["overall"] == "INCONCLUSIVE"
    assert decide(-2, -1.01, 2)["overall"] == "FAIL"
    assert decide(0, 1, 1.199)["overall"] == "FAIL"
    with pytest.raises(ValueError):
        decide(0, np.nan, 2)


def test_diagnostic_cannot_rescue_cost():
    groups = {(d, s): np.full(1000, int(d == 6)) for d in M["DEPTHS"] for s in M["DRAWS"]}
    out = M["inference"](groups, [dict(depth=d, seconds=1.) for d in M["DEPTHS"]]*180)
    assert out["versus_12"][6]["ci95_pp"] == [20., 20.]
    assert out["quality"] == "PASS" and out["overall"] == "FAIL"


@pytest.mark.parametrize("depth", [6, 9, 12])
def test_isolation_and_taps(depth):
    import torch
    from types import SimpleNamespace

    class Block(torch.nn.Module):
        def forward(self, h):
            return (h+1,)

    model = SimpleNamespace(embeddings=torch.nn.Identity(), encoder=SimpleNamespace(layer=[Block() for _ in range(12)]),
                            layernorm=torch.nn.Linear(2, 2))
    x = torch.zeros(1, 2)
    ref = SimpleNamespace(hidden_states=[x+i for i in range(13)], last_hidden_state=model.layernorm(x+12))
    result = M["verify_exit"](model, x, depth, ref)
    assert result["executed"] == list(range(1, depth+1))
    assert all(not b._forward_pre_hooks for b in model.encoder.layer)
    ref.hidden_states[depth] += 1
    with pytest.raises(ValueError):
        M["verify_exit"](model, x, depth, ref)
    assert not model.layernorm._forward_pre_hooks
