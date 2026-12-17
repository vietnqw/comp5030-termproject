import torch

from scripts.evaluate import box_iou, mask_iou, vote
from src.data import ANIMAL, BACKGROUND, BORDER


def test_box_iou():
    boxes = torch.tensor([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert torch.allclose(box_iou(torch.tensor([0, 0, 10, 10]), boxes), torch.tensor([1, 1 / 3, 0]))


def test_mask_iou_ignores_the_border():
    mask = torch.tensor([[ANIMAL, ANIMAL, BORDER, BACKGROUND]])
    assert mask_iou(torch.tensor([[True, True, True, False]]), mask) == 1
    assert mask_iou(torch.tensor([[True, False, False, True]]), mask) == torch.tensor(1 / 3).item()


def test_vote_counts_closer_photos_more():
    train = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.1, 1.0]])
    labels = torch.tensor([0, 1, 1])
    # With all 3 neighbors, one very similar photo outvotes two different ones.
    assert vote(torch.tensor([[5.0, 0.1], [0.0, 2.0]]), train, labels, k=3).tolist() == [0, 1]
