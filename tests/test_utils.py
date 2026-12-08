import numpy as np
import pytest
import torch
import torch.nn as nn

from dinosmall.utils import (cancel_last_layer_grads, clip_gradients, cosine_schedule, ema_update,
                             param_groups, read_jsonl, append_jsonl, save_results)


def test_cosine_schedule_warmup_then_decay():
    s = cosine_schedule(1.0, 0.0, epochs=10, iters_per_epoch=5, warmup_epochs=2)
    assert len(s) == 50
    assert s[0] == 0.0 and s[9] == pytest.approx(1.0)       # linear warm-up reaches base
    assert s[10] == pytest.approx(1.0)                      # cosine starts at base
    assert np.all(np.diff(s[10:]) <= 1e-12) and s[-1] < 0.01  # then decreases towards final


def test_cosine_schedule_constant_when_base_equals_final():
    assert np.allclose(cosine_schedule(0.5, 0.5, 3, 4), 0.5)


def test_param_groups_skip_decay_on_bias_and_norm():
    model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    decay, no_decay = param_groups(model)
    assert len(decay["params"]) == 1  # only the Linear weight
    assert len(no_decay["params"]) == 3 and no_decay["weight_decay"] == 0.0


def test_clip_gradients_per_parameter():
    a, b = nn.Parameter(torch.zeros(3)), nn.Parameter(torch.zeros(3))
    a.grad, b.grad = torch.tensor([30.0, 40.0, 0.0]), torch.tensor([0.3, 0.4, 0.0])
    model = nn.Module()
    model.a, model.b = a, b
    clip_gradients(model, 3.0)
    assert a.grad.norm().item() == pytest.approx(3.0, rel=1e-4)  # clipped
    assert torch.allclose(b.grad, torch.tensor([0.3, 0.4, 0.0]))  # small one untouched


def test_cancel_last_layer_grads_only_in_first_epochs():
    model = nn.Module()
    model.last_layer = nn.Linear(2, 2)
    model.other = nn.Linear(2, 2)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    cancel_last_layer_grads(model, epoch=1, freeze_epochs=1)
    assert model.last_layer.weight.grad is not None
    cancel_last_layer_grads(model, epoch=0, freeze_epochs=1)
    assert model.last_layer.weight.grad is None and model.other.weight.grad is not None


def test_ema_update():
    student, teacher = nn.Linear(2, 2), nn.Linear(2, 2)
    s0, t0 = student.weight.detach().clone(), teacher.weight.detach().clone()
    ema_update(student, teacher, 0.9)
    assert torch.allclose(teacher.weight, 0.9 * t0 + 0.1 * s0)
    ema_update(student, teacher, 0.0)  # momentum 0 = copy (the "no momentum" ablation)
    assert torch.allclose(teacher.weight, s0)


def test_jsonl_and_results_roundtrip(tmp_path):
    append_jsonl(tmp_path / "log.jsonl", {"epoch": 0})
    append_jsonl(tmp_path / "log.jsonl", {"epoch": 1})
    assert [r["epoch"] for r in read_jsonl(tmp_path / "log.jsonl")] == [0, 1]
    save_results("E1", {"knn": 0.5}, tmp_path)
    merged = save_results("E1", {"pet_corloc": 40.0}, tmp_path)
    assert merged == {"knn": 0.5, "pet_corloc": 40.0}
