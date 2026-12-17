import torch

from src.models import encode, load_encoder


def test_encode_matches_timm_attention():
    vit = load_encoder("random")
    images = torch.randn(2, 3, 64, 96)  # not square, so swapping h and w would fail
    cls, keys, attn = encode(vit, images)
    assert cls.shape == (2, 384) and keys.shape == (2, 24, 384) and attn.shape == (2, 6, 4, 6)

    block, seen = vit.blocks[-1].attn, {}
    block.fused_attn = False  # timm's slow path computes the attention matrix itself
    block.attn_drop.register_forward_hook(lambda module, args, output: seen.update(attn=output))
    vit(images)
    assert torch.allclose(attn.flatten(2), seen["attn"][:, :, 0, 1:], atol=1e-6)


def test_load_encoder_from_saved_weights(tmp_path):
    vit = load_encoder("random", seed=1)
    torch.save(vit.state_dict(), tmp_path / "vit.pth")
    images = torch.randn(1, 3, 32, 32)
    assert torch.equal(load_encoder(tmp_path / "vit.pth")(images), vit(images))
    assert not torch.equal(load_encoder("random", seed=0)(images), vit(images))
