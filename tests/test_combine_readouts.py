import torch

from scripts import combine_readouts


def test_score_maps_line_up_after_resizing_and_mirroring(monkeypatch):
    """With "features" that are just the patch's brightness, all sizes and mirror images must agree on where it is."""
    def brightness(vit, photo):
        h, w = photo.shape[1] // 16, photo.shape[2] // 16
        return {"keys": torch.nn.functional.avg_pool2d(photo[:1], 16).reshape(-1, 1)}, h, w
    monkeypatch.setattr(combine_readouts, "features", brightness)
    photo = torch.zeros(3, 190, 280)  # padded to 12 x 18 patches
    photo[:, 48:96, 192:256] = 1
    usual, several = combine_readouts.score_maps(None, photo, lambda x: x[:, 0] - 0.5)
    right = torch.zeros(12, 18, dtype=torch.bool)
    right[3:6, 12:16] = True
    assert ((usual > 0) == right).all()
    assert ((several > 0) == right).float().mean() > 0.96
