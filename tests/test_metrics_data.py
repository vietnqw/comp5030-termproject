import numpy as np
import pytest
import torch
from PIL import Image

from dinosmall.data import MultiCropTransform, denormalize, eval_transform, pet_target, voc_boxes
from dinosmall.metrics import box_iou, corloc_hit, jaccard, knn_classify, linear_probe


def test_box_iou_and_corloc():
    assert box_iou([0, 0, 10, 10], [[5, 5, 15, 15]])[0] == pytest.approx(25 / 175)
    assert box_iou([0, 0, 10, 10], [[0, 0, 10, 10]])[0] == pytest.approx(1.0)
    assert corloc_hit([0, 0, 10, 10], [[20, 20, 30, 30], [1, 1, 10, 10]])  # any GT box counts
    assert not corloc_hit([0, 0, 10, 10], [[5, 5, 15, 15]])


def test_jaccard_with_ignore():
    pred = np.array([1, 1, 0, 0], dtype=bool)
    gt = np.array([1, 0, 0, 1], dtype=bool)
    assert jaccard(pred, gt) == pytest.approx(1 / 3)
    assert jaccard(pred, gt, ignore=np.array([0, 0, 0, 1], dtype=bool)) == pytest.approx(1 / 2)
    assert jaccard(np.zeros(3, bool), np.zeros(3, bool)) == 1.0


def test_knn_and_linear_probe_on_separable_clusters():
    torch.manual_seed(0)
    centers = torch.eye(3, 16) * 5
    labels = torch.arange(3).repeat(40)
    feats = centers[labels] + 0.1 * torch.randn(120, 16)
    preds = knn_classify(feats[:90], labels[:90], feats[90:], num_classes=3, k=5)
    assert torch.equal(preds, labels[90:])
    acc = linear_probe(feats[:90], labels[:90], feats[90:], labels[90:], num_classes=3, epochs=50, lr=0.05,
                       batch_size=32)
    assert acc == 1.0


def test_multicrop_transform_shapes():
    img = Image.fromarray(np.random.randint(0, 255, (80, 100, 3), dtype=np.uint8))
    crops = MultiCropTransform(global_size=32, local_size=16, n_local=3)(img)
    assert [tuple(c.shape) for c in crops] == [(3, 32, 32)] * 2 + [(3, 16, 16)] * 3


def test_eval_transform_and_denormalize_roundtrip():
    img = Image.fromarray(np.full((40, 40, 3), 128, dtype=np.uint8)).convert("L")  # grayscale input
    x = eval_transform(32)(img)
    assert x.shape == (3, 32, 32)
    assert np.allclose(denormalize(x), 128 / 255, atol=0.02)


def test_pet_target():
    trimap = np.full((6, 8), 2, dtype=np.uint8)
    trimap[2:4, 3:6] = 1
    trimap[1, 3] = 3  # border pixel
    t = pet_target(trimap)
    assert t["fg"].sum() == 6 and t["ignore"].sum() == 1
    assert t["boxes"].tolist() == [[3, 1, 6, 4]]  # pet + border, x2/y2 exclusive


def test_voc_boxes_single_and_many_objects():
    one = {"annotation": {"object": {"bndbox": {"xmin": "1", "ymin": "2", "xmax": "10", "ymax": "20"}}}}
    assert voc_boxes(one).tolist() == [[0, 1, 10, 20]]
    obj = {"bndbox": {"xmin": "5", "ymin": "5", "xmax": "9", "ymax": "9"}}
    assert voc_boxes({"annotation": {"object": [obj, obj]}}).shape == (2, 4)
