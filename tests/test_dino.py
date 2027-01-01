import torch
from PIL import Image

from src.dino import Crops, Head, Loss, cosine, paste_on_others, update_teacher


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


def test_mixed_target_takes_the_rest_from_the_photo_before():
    torch.manual_seed(0)
    student, teacher = torch.randn(4, 3, 5), torch.randn(2, 3, 5)  # 2 large and 2 small crops, 3 photos
    loss, _ = Loss(5)(student.flatten(0, 1), teacher.flatten(0, 1), 0.04)
    same, _ = Loss(5)(student.flatten(0, 1), teacher.flatten(0, 1), 0.04, torch.ones(6))
    assert torch.allclose(loss, same)
    share = torch.tensor([1.0, 0.3, 0.0, 1.0, 1.0, 0.5])
    mixed, _ = Loss(5)(student.flatten(0, 1), teacher.flatten(0, 1), 0.04, share)
    q, log_p = (teacher / 0.04).softmax(-1), (student / 0.1).log_softmax(-1)
    w = share.reshape(2, 3, 1)
    pairs = [-(q[t] * log_p[s]).sum(-1).mean() for t, s in [(0, 1), (1, 0)]]
    pairs += [-((w[s - 2] * q[t] + (1 - w[s - 2]) * q[t].roll(1, 0)) * log_p[s]).sum(-1).mean()
              for t in range(2) for s in (2, 3)]
    assert torch.allclose(mixed, sum(pairs) / 6)


def test_paste_on_others_puts_a_shrunk_image_on_its_neighbour():
    torch.manual_seed(0)
    images = torch.stack([torch.zeros(3, 96, 96), torch.ones(3, 96, 96)])
    for _ in range(20):
        out, share = paste_on_others(images, torch.tensor([False, True]))
        assert torch.equal(out[0], images[0])
        # The pasted image covers 16-56% of the area; the rest is its neighbour.
        assert out[1].max() == 1 and out[1].min() == 0 and 0.12 < (out[1] > 0.5).float().mean() < 0.6
        assert share[0] == 1 and torch.isclose(share[1], out[1].mean(), atol=1e-5)  # the ones are its own photo
    grey, _ = paste_on_others(torch.stack([torch.ones(3, 96, 96), torch.full((3, 96, 96), 5.0)]),
                           torch.tensor([True, False]), "grey")
    assert grey[0].min() == 0 and grey[0].max() == 1  # on grey (0), not on its neighbour (5)
