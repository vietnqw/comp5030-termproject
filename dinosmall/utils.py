"""Small helpers shared by the training and evaluation scripts."""
import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cosine_schedule(base, final, epochs, iters_per_epoch, warmup_epochs=0, warmup_start=0.0):
    """One value per training iteration: linear warm-up to `base`, then cosine decay to `final`.

    Same as `cosine_scheduler` in the official DINO utils.py.
    """
    warmup_iters = warmup_epochs * iters_per_epoch
    warmup = np.linspace(warmup_start, base, warmup_iters)
    steps = np.arange(max(0, epochs * iters_per_epoch - warmup_iters))
    cosine = final + 0.5 * (base - final) * (1 + np.cos(np.pi * steps / max(1, len(steps))))
    return np.concatenate([warmup, cosine])


def param_groups(model):
    """AdamW groups: no weight decay on biases and norm layers (1-D parameters), as in DINO."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
    return [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]


def clip_gradients(model, max_norm):
    """Clip the gradient norm of each parameter separately (DINO's clip_gradients)."""
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_((max_norm / (p.grad.norm(2) + 1e-6)).clamp(max=1.0))


def cancel_last_layer_grads(model, epoch, freeze_epochs):
    """Keep the head's last layer fixed during the first epochs; DINO says this stabilises training."""
    if epoch < freeze_epochs:
        for name, p in model.named_parameters():
            if "last_layer" in name:
                p.grad = None


@torch.no_grad()
def ema_update(student, teacher, momentum):
    """teacher = momentum * teacher + (1 - momentum) * student. momentum=0 copies the student."""
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.mul_(momentum).add_(ps.detach(), alpha=1 - momentum)


def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save_checkpoint(state, path):
    """Write to a temp file first, so a session killed mid-save keeps the previous checkpoint."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def save_results(name, values, out_dir):
    """Merge `values` into <out_dir>/<name>.json (each eval script adds its own keys)."""
    path = Path(out_dir) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged.update(values)
    path.write_text(json.dumps(merged, indent=2))
    return merged
