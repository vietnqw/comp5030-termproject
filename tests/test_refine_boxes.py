import numpy as np
import torch

from scripts.probe_context import Reader, train
from scripts.refine_boxes import refined_box, shrink_like


def test_refined_box_follows_the_colour_edge():
    noise = np.random.default_rng(0).integers(-3, 4, (240, 320, 3))
    photo = np.full((240, 320, 3), 60) + noise
    photo[70:170, 100:220] = np.array([200, 40, 40]) + noise[70:170, 100:220]
    mask = np.zeros((240, 320), bool)
    mask[48:192, 80:256] = True  # covers the object, but is too big
    box = refined_box((photo.clip(0, 255).astype(np.uint8), mask))
    assert np.abs(np.array(box) - [100, 70, 220, 170]).max() <= 2


def test_shrink_like_gives_the_median_area_and_keeps_centres():
    boxes = torch.tensor([[0., 0, 10, 10], [10, 10, 30, 30], [0, 0, 40, 40]])
    shrunk = shrink_like(boxes, torch.tensor([[0., 0, 10, 10]] * 3))
    assert torch.allclose(shrunk[1], torch.tensor([15., 15, 25, 25]))


def test_only_the_context_reader_sees_the_patches_around():
    torch.manual_seed(0)
    x = torch.zeros(1, 384, 20, 20)
    changed = x.clone()
    changed[..., 10, 10] = 1
    for context, reach in ((False, 0), (True, 7)):
        reader = Reader(context)
        rows, columns = (reader(changed) - reader(x)).abs().gt(1e-7).nonzero(as_tuple=True)
        assert rows.max() - 10 == reach and 10 - columns.min() == reach


def test_train_learns_a_mask_that_the_keys_hold():
    torch.manual_seed(0)
    masks = [(torch.rand(6, 8) > 0.5).float() for _ in range(64)]
    keys = [torch.randn(1, 384, 6, 8) + 2 * m for m in masks]
    model = train(Reader(True), keys, masks, torch.arange(48))
    right = torch.stack([(model(keys[i]) > 0) == masks[i].bool() for i in range(48, 64)]).float().mean()
    assert right > 0.9
