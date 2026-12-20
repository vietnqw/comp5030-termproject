import torch
import torch.nn.functional as F

from scripts.test_hypotheses import object_margin, remove_fit


def test_remove_fit_takes_out_a_brightness_pattern_and_keeps_the_object():
    torch.manual_seed(0)
    n, dim = 196, 16
    animal = torch.zeros(n, dtype=torch.bool)
    animal[60:100] = True
    brightness = torch.rand(n)
    directions = torch.eye(dim)
    keys = 1 + animal[:, None] * directions[1] + 5 * brightness[:, None] * directions[2] + 0.01 * torch.randn(n, dim)
    left = remove_fit(keys, brightness[:, None])
    # Nothing left that a linear fit on the brightness could explain...
    centered = brightness.double() - brightness.double().mean()
    assert (centered @ (left - left.mean(0))).abs().max() < 1e-8
    # ...but the object still separates the patches.
    gap = (left[animal].mean(0) - left[~animal].mean(0)).norm()
    assert gap > 0.1


def test_object_margin_is_above_1_only_when_the_animal_varies_most():
    torch.manual_seed(0)
    n, dim = 196, 16
    animal = torch.rand(n) < 0.3
    nuisance = torch.randn(n)
    directions = torch.eye(dim)
    noise = 0.01 * torch.randn(n, dim)
    strong = 1 + animal[:, None] * directions[1] * 2 + 0.3 * nuisance[:, None] * directions[2] + noise
    weak = 1 + animal[:, None] * directions[1] * 0.3 + 2 * nuisance[:, None] * directions[2] + noise
    assert object_margin(strong, animal) > 1 > object_margin(weak, animal)
