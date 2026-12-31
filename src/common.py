"""Shared training helpers: EMA, learning-rate schedule, resumable checkpoints, colour noise."""
import copy
import json
import math
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA, RUNS, MODELS = ROOT / "data", ROOT / "runs", ROOT / "models"


def normalize(x_u8):
    """uint8 NCHW -> float, same scaling for training, testing and the web app."""
    return (x_u8.float() / 255 - 0.5) / 0.25


class EMA:
    """Moving average of the weights; smoother and usually better than the last step."""

    def __init__(self, model, decay=0.998):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for a, b in zip(self.model.state_dict().values(), model.state_dict().values()):
            if a.dtype.is_floating_point:
                a.lerp_(b, 1 - d)
            else:
                a.copy_(b)


def make_optimizer(model, lr, wd):
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": plain, "weight_decay": 0.0}], lr=lr)


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t)))


def colour_noise(x):
    """Random lighting: brightness, contrast, gamma, colour cast, greyscale, sensor noise."""
    n = x.shape[0]
    r = lambda lo, hi, c=1: torch.empty(n, c, 1, 1).uniform_(lo, hi)
    x = x.float() / 255
    x = x.clamp(1e-3, 1) ** torch.exp(r(-0.5, 0.5))
    x = x * r(0.6, 1.4) * r(0.85, 1.15, 3)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * r(0.6, 1.4) + m
    g = x.mean(1, keepdim=True)
    x = torch.where(torch.rand(n, 1, 1, 1) < 0.08, g.expand_as(x), g + (x - g) * r(0.5, 1.5))
    x = x + torch.randn_like(x) * r(0, 0.04)
    return (x.clamp(0, 1) - 0.5) / 0.25


def save_atomic(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def log_line(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
