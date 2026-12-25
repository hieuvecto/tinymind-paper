from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

M = run_path(str(Path(__file__).resolve().parents[1]/"experiments/018d_orientation_gap.py"))
plans = M["PREV"]["plans_for"](torch)


def test_pixel_and_grid_coordinates():
    image = torch.arange(224*224).reshape(1, 1, 224, 224)
    patches = lambda x: x.unfold(2, 14, 14).unfold(3, 14, 14).reshape(1, 256, 196)
    original = patches(image)
    grid = M["swap_grid"](original)
    pixel = patches(M["input_pixels"](image, "pixel"))
    for i in range(256):
        r, c = divmod(i, 16)
        source = image[0, 0, 14*c:14*c+14, 14*r:14*r+14]
        assert torch.equal(grid[0, i].view(14, 14), source)
        assert torch.equal(pixel[0, i].view(14, 14), source.T)
    assert torch.equal(M["swap_grid"](grid), original)


def test_position_added_after_content_swap():
    pos = torch.arange(257).reshape(1, 257, 1)*1000
    emb = SimpleNamespace(patch_embeddings=lambda x: torch.arange(256).reshape(1, 256, 1),
                          cls_token=torch.tensor([[[-5]]]), dropout=lambda t: t,
                          interpolate_pos_encoding=lambda *args: pos)
    z = M["embed"](torch, SimpleNamespace(embeddings=emb), torch.zeros(1, 3, 224, 224), "grid")
    assert z[0, 0, 0] == -5
    assert torch.equal((z-pos)[0, 1:, 0], torch.arange(256).view(16, 16).T.flatten())


@pytest.mark.parametrize("arm", M["ARMS"])
def test_slice_coverage_and_exchange(arm):
    h = torch.eye(257)[None]
    z = M["pooled"](h, arm, plans)
    assert torch.equal(M["slicing"](torch, h, arm), z)
    assert torch.equal(z[:, 0], h[:, 0])
    assert ((z > 0).sum(1) == 1).all()
    if arm != "full":
        assert z.shape[1] == 129
        M["axis_control"](torch, h, arm, plans)


def test_interval_endpoints_and_nonfinite():
    assert M["decision"](-1, 0) == M["decision"](0, 1) == "INCONCLUSIVE"
    assert M["decision"](-2, -1) == "PASS"
    assert M["decision"](1, 2) == "FAIL"
    with pytest.raises(ValueError):
        M["decision"](np.nan, 1)
    with pytest.raises(ValueError):
        M["compare"](torch, torch.ones(1, 2), torch.zeros(1, 2))


def test_paired_effect_signs():
    values = {"original": (4, 3, 1), "grid": (3, 2, 2), "pixel": (2, 1, 2)}
    hits = {(m, a, d): np.full(1000, v) for m, levels in values.items()
            for a, v in zip(M["ARMS"], levels) for d in M["DRAWS"]}
    result = M["inference"](hits)
    assert result["primary"] == "PASS" and result["reversal"]
    assert result["contrasts"]["G_pixel_minus_original"]["ci95_pp"] == [-60., -60.]
    assert result["contrasts"]["G_pixel_minus_grid"]["pp"] == -20.
    assert len(result["contrasts"]) == 12
