import torch

from dinosmall.models import DINOHead, MultiCropWrapper, build_vit, load_backbone
from tests.conftest import TINY


def test_head_shapes_and_normalised_last_layer():
    head = DINOHead(16, 32, hidden_dim=24, bottleneck_dim=8)
    assert head(torch.randn(5, 16)).shape == (5, 32)
    assert not head.last_layer.g.requires_grad  # norm_last_layer=True: g fixed at 1
    assert DINOHead(16, 32, norm_last_layer=False).last_layer.g.requires_grad
    # bottleneck is L2-normalised and the weight rows are unit norm, so |logit| <= 1
    assert head(torch.randn(50, 16)).abs().max() <= 1 + 1e-5


def test_multicrop_wrapper_matches_per_crop_forward(tiny_vit):
    torch.manual_seed(0)
    model = MultiCropWrapper(tiny_vit, DINOHead(tiny_vit.num_features, 16, hidden_dim=32, bottleneck_dim=8)).eval()
    crops = [torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32), torch.randn(2, 3, 16, 16), torch.randn(2, 3, 16, 16)]
    out = model(crops)
    assert out.shape == (8, 16)
    expected = torch.cat([model.head(model.backbone(c)) for c in crops])
    assert torch.allclose(out, expected, atol=1e-5)  # grouping keeps crop order


def _same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_load_backbone_from_dino_checkpoint(tmp_path, tiny_vit):
    teacher = MultiCropWrapper(tiny_vit, DINOHead(tiny_vit.num_features, 16))
    torch.save({"teacher": teacher.state_dict(), "args": {"arch": TINY}}, tmp_path / "ckpt.pth")
    assert _same_weights(load_backbone(str(tmp_path / "ckpt.pth")), tiny_vit)


def test_load_backbone_from_official_style_checkpoint(tmp_path, tiny_vit):
    """Official DINO checkpoints store args as a Namespace, so --arch must be passed."""
    import argparse
    teacher = MultiCropWrapper(tiny_vit, DINOHead(tiny_vit.num_features, 16))
    torch.save({"teacher": teacher.state_dict(), "args": argparse.Namespace(arch="vit_small")}, tmp_path / "c.pth")
    assert _same_weights(load_backbone(str(tmp_path / "c.pth"), arch=TINY), tiny_vit)


def test_load_backbone_from_supervised_checkpoint(tmp_path):
    torch.manual_seed(0)
    classifier = build_vit(TINY, num_classes=10)
    torch.save({"model": classifier.state_dict(), "args": {"arch": TINY}}, tmp_path / "sup.pth")
    backbone = load_backbone(str(tmp_path / "sup.pth"))
    assert torch.equal(backbone.cls_token, classifier.cls_token)
    x = torch.randn(1, 3, 32, 32)
    assert torch.allclose(backbone(x), classifier.forward_head(classifier.forward_features(x), pre_logits=True))


def test_random_backbone_is_deterministic():
    assert _same_weights(load_backbone("random", TINY), load_backbone("random", TINY))
