import torch
from PIL import Image

from src.dino import Crops, Head, Loss, cosine, update_teacher


def test_crops():
    crops = Crops(6)(Image.new("RGB", (400, 320)))
    assert [c.shape[-1] for c in crops] == [224] * 2 + [96] * 6


def test_head_outputs_are_cosines():
    assert Head(16, 100)(100 * torch.randn(50, 16)).abs().max() <= 1 + 1e-5


def test_loss_skips_the_same_crop_and_updates_the_center():
    torch.manual_seed(0)
    student, teacher = torch.randn(3, 2, 5), torch.randn(2, 2, 5)  # 3 crops, 2 photos, 5 outputs
    loss_fn = Loss(5)
    loss, _ = loss_fn(student.flatten(0, 1), teacher.flatten(0, 1), 0.04)
    q, log_p = (teacher / 0.04).softmax(-1), (student / 0.1).log_softmax(-1)
    pairs = [(0, 1), (0, 2), (1, 0), (1, 2)]
    expected = sum(-(q[t] * log_p[s]).sum(-1).mean() for t, s in pairs) / 4
    assert torch.allclose(loss, expected)
    assert torch.allclose(loss_fn.center, 0.1 * teacher.mean((0, 1)))


def test_update_teacher_and_cosine():
    student, teacher = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    expected = 0.9 * teacher.weight + 0.1 * student.weight
    update_teacher(student, teacher, 0.9)
    assert torch.allclose(teacher.weight, expected)
    assert cosine(1, 3, 0) == 1 and cosine(1, 3, 1) == 3
