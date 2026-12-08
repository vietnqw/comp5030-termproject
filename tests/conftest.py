import pytest
import torch

from dinosmall.models import build_vit

TINY = "vit_tiny_patch16_224"  # 3 heads, 192 dims; fast enough on CPU with 32-64 px inputs


@pytest.fixture
def tiny_vit():
    torch.manual_seed(0)
    return build_vit(TINY).eval()
