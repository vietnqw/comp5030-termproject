import torch

from scripts.diagnose import three_views
from src.data import ANIMAL, BACKGROUND


def test_three_views_split_the_photo():
    mask = torch.full((300, 200), BACKGROUND)
    mask[:150] = ANIMAL
    whole, animal, background = three_views(torch.ones(3, 300, 200), mask)
    assert torch.allclose(whole, animal + background)
    assert animal[:, :112].min() > 0.99 and animal[:, 112:].max() == 0
