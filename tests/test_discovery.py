import numpy as np
import torch

from dinosmall.attention import attention_and_keys, mass_mask
from dinosmall.discovery import analyse_image, pad_to_multiple
from dinosmall.tokencut import box_from_mask, tokencut


def test_attention_matches_timm_unfused_attention(tiny_vit):
    """Our qkv-hook attention must equal the matrix timm computes on its non-fused path."""
    x = torch.randn(2, 3, 32, 48)
    cls_attn, keys = attention_and_keys(tiny_vit, x)
    assert cls_attn.shape == (2, 3, 2, 3) and keys.shape == (2, 6, 192)

    attn = tiny_vit.blocks[-1].attn
    attn.fused_attn = False
    captured = {}
    hook = attn.attn_drop.register_forward_hook(lambda m, i, o: captured.update(a=o))
    with torch.no_grad():
        tiny_vit.forward_features(x)
    hook.remove()
    expected = captured["a"][:, :, 0, 1:].reshape(2, 3, 2, 3)
    assert torch.allclose(cls_attn, expected, atol=1e-5)


def test_mass_mask_keeps_fewest_tokens_with_the_mass():
    attn = torch.tensor([0.5, 0.3, 0.1, 0.1])
    assert mass_mask(attn, 0.6).tolist() == [True, True, False, False]
    assert mass_mask(attn, 0.4).tolist() == [True, False, False, False]
    assert mass_mask(attn, 0.95).tolist() == [True, True, True, True]
    batched = mass_mask(torch.stack([attn, attn.flip(0)]), 0.6)
    assert batched[1].tolist() == [False, False, True, True]


def test_tokencut_finds_the_odd_block():
    """6x6 grid: a 3x3 'object' with its own features on a uniform background."""
    torch.manual_seed(0)
    fg = np.zeros((6, 6), dtype=bool)
    fg[1:4, 2:5] = True
    keys = torch.where(torch.from_numpy(fg.reshape(-1, 1)), torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))
    keys = keys + 0.05 * torch.randn(36, 2)
    found, seed, _ = tokencut(keys, (6, 6))
    assert np.array_equal(found, fg)
    assert fg.flat[seed]


def test_tokencut_eigenvector_matches_generalized_problem():
    """Our normalized-Laplacian solve = TokenCut's scipy.linalg.eigh(D - A, D), up to scale."""
    import scipy.linalg
    torch.manual_seed(0)
    keys = torch.randn(20, 8)
    _, _, vec = tokencut(keys, (4, 5))
    feats = torch.nn.functional.normalize(keys.double(), dim=-1)
    A = np.where((feats @ feats.T).numpy() > 0.2, 1.0, 1e-5)
    D = np.diag(A.sum(1))
    _, ref = scipy.linalg.eigh(D - A, D, subset_by_index=[1, 1])
    cosine = abs(vec.ravel() @ ref[:, 0]) / (np.linalg.norm(vec) * np.linalg.norm(ref))
    assert cosine > 1 - 1e-6


def test_box_from_mask_keeps_seed_component_and_clips():
    fg = np.zeros((4, 4), dtype=bool)
    fg[0, 0] = True           # small separate part
    fg[2:4, 1:4] = True       # part with the seed
    box, component = box_from_mask(fg, seed=2 * 4 + 2, patch=16, image_hw=(60, 64))
    assert box.tolist() == [16, 32, 64, 60]  # y2 clipped from 64 to the image height 60
    assert component.sum() == 6 and not component[0, 0]


def test_pad_to_multiple():
    assert pad_to_multiple(torch.zeros(3, 30, 33), 16).shape == (3, 32, 48)
    assert pad_to_multiple(torch.zeros(3, 32, 32), 16).shape == (3, 32, 32)


def test_analyse_image_shapes(tiny_vit):
    out = analyse_image(tiny_vit, torch.randn(3, 40, 56))
    assert out["head_masks"].shape == (3, 40, 56)
    for key in ("mean_mask", "tokencut_mask", "attention"):
        assert out[key].shape == (40, 56)
    x1, y1, x2, y2 = out["box"]
    assert 0 <= x1 < x2 <= 56 and 0 <= y1 < y2 <= 40
    assert out["mean_mask"].any()
