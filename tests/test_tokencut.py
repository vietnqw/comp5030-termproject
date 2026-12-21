import torch

from src.tokencut import attention_mask, patches_to_box, patches_to_pixels, tokencut


def test_tokencut_finds_the_object():
    torch.manual_seed(0)
    h, w = 10, 14
    scene = torch.zeros(h, w, dtype=torch.long)
    scene[3:7, 5:9] = 1
    directions = torch.eye(8)[:2]  # object and background patches point in different directions
    keys = directions[scene.flatten()] + 0.05 * torch.randn(h * w, 8)
    found = tokencut(keys, h, w)
    assert torch.equal(found, scene.bool())
    assert patches_to_box(found, 160, 224).tolist() == [80, 48, 144, 112]


def test_box_and_pixels_stop_at_the_photo_edge():
    patches = torch.zeros(3, 4, dtype=torch.bool)
    patches[2, 3] = True
    assert patches_to_box(patches, 40, 60).tolist() == [48, 32, 60, 40]
    pixels = patches_to_pixels(patches, 40, 60)
    assert pixels.shape == (40, 60) and pixels.sum() == 8 * 12


def test_attention_mask_keeps_60_percent():
    attn = torch.tensor([[[0.5, 0.2], [0.2, 0.1]]])
    # 0.5 alone holds less than 60%, so the mask needs one more patch.
    mask = attention_mask(attn)
    assert mask[0, 0] and mask.sum() == 2 and not mask[1, 1]
    batch = attention_mask(torch.stack([attn, attn.flip(-1)]))
    assert torch.equal(batch[0], mask) and torch.equal(batch[1], mask.flip(-1))
