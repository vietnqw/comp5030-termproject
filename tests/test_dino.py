import torch
from PIL import Image

from src.dino import (Crops, Head, Loss, PatchLoss, cosine, masked_tokens, paste_on_others, patch_contrast, random_masks,
                      swap_background, update_teacher)
from src.models import build_vit, encode
from src.tokencut import attention_mask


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
        out, own = paste_on_others(images, torch.tensor([False, True]))
        share = own.mean((1, 2, 3))
        assert torch.equal(out[0], images[0])
        # The pasted image covers 16-56% of the area; the rest is its neighbour.
        assert out[1].max() == 1 and out[1].min() == 0 and 0.12 < (out[1] > 0.5).float().mean() < 0.6
        assert share[0] == 1 and torch.isclose(share[1], out[1].mean(), atol=1e-5)  # the ones are its own photo
    grey, _ = paste_on_others(torch.stack([torch.ones(3, 96, 96), torch.full((3, 96, 96), 5.0)]),
                           torch.tensor([True, False]), "grey")
    assert grey[0].min() == 0 and grey[0].max() == 1  # on grey (0), not on its neighbour (5)
    hard, _ = paste_on_others(images, torch.tensor([False, True]), "hard")
    assert ((hard[1] > 0) & (hard[1] < 1)).float().mean() < 0.05  # almost no blended pixels at the edge


def test_swap_background_keeps_the_mask_and_takes_the_rest_from_the_neighbour():
    images = torch.rand(3, 3, 32, 32)
    everything, nothing = torch.ones(3, 2, 2), torch.zeros(3, 2, 2)
    assert torch.equal(swap_background(images, everything, torch.ones(3, dtype=torch.bool)), images)
    assert torch.allclose(swap_background(images, nothing, torch.ones(3, dtype=torch.bool)), images.roll(1, 0))
    assert torch.equal(swap_background(images, nothing, torch.zeros(3, dtype=torch.bool)), images)
    # As in training: the mask comes from the teacher's attention on the same images.
    large = torch.rand(2, 3, 64, 48)
    mask = attention_mask(encode(build_vit().eval(), large)[2])
    assert swap_background(large, mask, torch.ones(2, dtype=torch.bool)).shape == large.shape


def test_object_mask_is_cut_like_the_photo():
    torch.manual_seed(0)
    half = Image.new("L", (400, 320))
    half.paste(255, (0, 0, 200, 320))  # the photo and its mask are both white on the left half
    for crop in Crops(6)(half.convert("RGB"), half)[2:]:
        white, mask = crop[:3].mean(0), crop[3]
        if 0.1 < mask.mean() < 0.9:
            assert torch.corrcoef(torch.stack([white, mask]).flatten(1))[0, 1] > 0.9


def test_paste_takes_only_the_object():
    torch.manual_seed(0)
    images = torch.stack([torch.full((3, 96, 96), float(v)) for v in (1, 2)])
    objects = torch.zeros(2, 1, 96, 96)
    objects[0, :, :, :48] = 1  # half of the first image is object; the second has none, so it is pasted whole
    everything = torch.ones(2, dtype=torch.bool)
    torch.manual_seed(1)
    _, whole = paste_on_others(images, everything)
    torch.manual_seed(1)
    pasted, share = paste_on_others(images, everything, objects=objects)
    whole, share = whole.mean((1, 2, 3)), share.mean((1, 2, 3))
    assert torch.allclose(share[0] / whole[0], torch.tensor(0.5), atol=0.05) and torch.allclose(share[1], whole[1])
    assert pasted[0].min() > 0.99 and pasted[0].max() > 1.99


def test_a_mask_in_the_fourth_channel_is_pasted_like_its_photo():
    torch.manual_seed(0)
    # Each image's mask equals its first channel, so they must still be equal after pasting.
    images = torch.rand(6, 3, 96, 96)
    images = torch.cat([images, images[:, :1]], 1)
    pasted, _ = paste_on_others(images, torch.tensor([True, False] * 3))
    assert torch.allclose(pasted[:, 0], pasted[:, 3])
    assert not torch.allclose(pasted[0], images[0])


def test_paste_with_shift_takes_another_background():
    images = torch.arange(1.0, 5.0)[:, None, None, None].expand(4, 3, 96, 96)
    out, own = paste_on_others(images, torch.ones(4, dtype=torch.bool), shift=2)
    # Medians, because the rim of a pasted image is a little greyer. Image 0 lies on image 2, 1 on 3, 2 on 0, 3 on 1.
    assert [out[i][own[i].expand(3, -1, -1) == 0].median().item() for i in range(4)] == [3, 4, 1, 2]


def test_patch_contrast_wants_pasted_patches_alike_and_background_different():
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    student_own, teacher_own = torch.tensor([[True, False, False]]), torch.tensor([[False, True, True]])
    student = torch.stack([a, b, b])[None]
    good, gap = patch_contrast(student, torch.stack([b, a, a])[None], student_own, teacher_own)
    # By hand: similarities 0, 1, 1, so the loss is log(1 + 2e) - 1.
    assert torch.isclose(good, torch.log(torch.tensor(1 + 2 * torch.e)) - 1) and torch.isclose(gap, torch.tensor(1.0))
    bad, gap = patch_contrast(student, torch.stack([a, b, b])[None], student_own, teacher_own)
    assert bad > good and torch.isclose(gap, torch.tensor(-1.0))
    # The student's own background patches do not count.
    changed = torch.stack([a, a, -b])[None]
    assert torch.isclose(patch_contrast(changed, torch.stack([b, a, a])[None], student_own, teacher_own)[0], good)
