"""Trainable MobileNet stage and head shared by EXP016B execution and deployment."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from runpy import run_path

import numpy as np
import torch
from torch import nn

W = run_path(str(Path(__file__).with_name("016a_image_worker.py")))
SEEDS = (162011, 162012, 162013)
BUDGETS = (200, 400, 800)
UPDATES, BATCH = 320, 32
ARMS = {
    "F_LINEAR": (False, False), "F_GELU": (False, True),
    "T_LINEAR": (True, False), "T_GELU": (True, True),
    "T_TEXT": (True, True), "T_SHUFFLED": (True, True),
}


def normal(values):
    norms = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("Invalid projection norm")
    return values / norms


def pool(block, prefix):
    return block(prefix).mean(dim=(-2, -1))


class Student(nn.Module):
    def __init__(self, last_block, seed, nonlinear, tuned):
        super().__init__()
        self.tuned = tuned
        self.block = deepcopy(last_block).eval().requires_grad_(tuned)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = nn.Sequential(
                nn.Linear(576, 128), nn.GELU() if nonlinear else nn.Identity(), nn.Linear(128, 32)
            )
        self.eval()

    def project(self, features):
        return normal(self.head(normal(features)))

    def forward(self, inputs):
        return self.project(pool(self.block, inputs) if self.tuned else inputs)


def schedule(seed, budget, updates=UPDATES, batch_size=BATCH):
    rng = np.random.Generator(np.random.PCG64(seed))
    total = updates * batch_size
    draws = np.concatenate([rng.permutation(budget) for _ in range((total + budget - 1) // budget)])
    return draws[:total].reshape(updates, batch_size)


def state_hashes(obj):
    return {name: sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name, value in obj.state_dict().items()}


def changes(before, after, allowed):
    if before.keys() != after.keys():
        raise ValueError("Unexpected state structure change")
    changed = sorted(k for k in before if before[k] != after[k])
    if set(changed) - allowed:
        raise ValueError(f"Frozen state changed: {set(changed) - allowed}")
    return changed


def load_base(checkpoint):
    from torchvision.models import MobileNet_V3_Small_Weights

    model, embed, preprocessing = W["mobile"](checkpoint)
    if len(model.features) != 13:
        raise ValueError("Unexpected MobileNet feature layout")
    return model, embed, MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms(), preprocessing


def train(base, arm, seed, schedule_rows, inputs, targets):
    tuned, nonlinear = ARMS[arm]
    student = Student(base.features[12], seed, nonlinear, tuned)
    initial = state_hashes(student)
    counted = sum(p.numel() for p in student.head.parameters())
    params = [{"params": student.head.parameters(), "lr": 0.001}]
    if tuned:
        params.append({"params": student.block.parameters(), "lr": 0.0001})
    optimizer = torch.optim.AdamW(params, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    losses = []
    for positions in schedule_rows:
        predicted = student(inputs[positions])
        loss = torch.square(predicted - targets[positions]).sum(-1).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    allowed = {name for name, p in student.named_parameters() if p.requires_grad}
    updated = changes(initial, state_hashes(student), allowed)
    if not any(name.startswith("head.") for name in updated):
        raise ValueError("Training did not change the head")
    if tuned and not any(name.startswith("block.") for name in updated):
        raise ValueError("Tuning did not change the final block")
    return student, losses, initial, updated, counted
