import torch
from PIL import Image

from src.dino import Crops, Head, Loss, PatchLoss, cosine, masked_tokens, random_masks, update_teacher
from src.models import build_vit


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


def test_random_masks_hide_none_or_10_to_50_percent():
    torch.manual_seed(0)
    hidden = random_masks(1000, 14, 14).float().mean((1, 2))
    assert 0.4 < (hidden == 0).float().mean() < 0.6
    assert hidden.max() <= 0.5 and hidden[hidden > 0].min() >= 0.1 - 1 / 196


def test_masked_tokens_without_masks_match_timm():
    vit = build_vit().eval()
    images = torch.randn(2, 3, 64, 48)
    tokens = masked_tokens(vit, images, torch.zeros(384), torch.zeros(2, 4, 3, dtype=torch.bool))
    assert torch.allclose(tokens, vit.forward_features(images), atol=1e-5)
    assert torch.allclose(tokens[:, 0], vit(images), atol=1e-5)


def test_patch_loss_averages_hidden_patches_per_crop():
    torch.manual_seed(0)
    student, teacher = torch.randn(2, 3, 5), torch.randn(2, 3, 5)  # 2 crops, 3 patches, 5 outputs
    masks = torch.tensor([[True, False, True], [False, False, False]])
    loss_fn = PatchLoss(5)
    each = -((teacher / 0.04).softmax(-1) * (student / 0.1).log_softmax(-1)).sum(-1)
    loss, _ = loss_fn(student, teacher, masks, 0.04)
    assert torch.allclose(loss, (each[0, 0] + each[0, 2]) / 2 / 2)
    assert torch.allclose(loss_fn.center, 0.1 * teacher.mean((0, 1)))
