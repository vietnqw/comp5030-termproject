import torch

from scripts.probe_boxes import largest_group


def test_largest_group_keeps_only_the_biggest_connected_part():
    score = -torch.ones(4, 6)
    score[0, 0] = 9  # the highest score, but alone
    score[2:4, 2:5] = 1
    found = largest_group(score.flatten(), 4, 6)
    assert found.sum() == 6 and found[2:4, 2:5].all()


def test_largest_group_without_any_object_patch_returns_the_best_one():
    score = -torch.arange(1.0, 13.0)
    found = largest_group(score, 3, 4)
    assert found.sum() == 1 and found[0, 0]
