"""The parts of DINO (Caron et al., 2021): crops, head, loss, teacher update and schedules."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import ImageFilter
from torchvision import transforms as T

from src.data import TO_TENSOR


def blur(photo):
    return photo.filter(ImageFilter.GaussianBlur(radius=torch.empty(1).uniform_(0.1, 2.0).item()))


class Crops:
    """Cut a photo into 2 large crops and several small ones, each with random changes in color and sharpness."""

    def __init__(self, n_small):
        def crop(size, scale, p_blur, *extra):
            return T.Compose([
                T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(),
                T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                T.RandomGrayscale(0.2),
                T.RandomApply([T.Lambda(blur)], p=p_blur),
                *extra,
                TO_TENSOR,
            ])
        self.large = [crop(224, (0.4, 1.0), 1.0), crop(224, (0.4, 1.0), 0.1, T.RandomSolarize(128, p=0.2))]
        self.small = [crop(96, (0.05, 0.4), 0.5)] * n_small

    def __call__(self, photo):
        return [crop(photo) for crop in self.large + self.small]


class Head(nn.Module):
    """Turns the class token into 65,536 outputs. Only used during training."""

    def __init__(self, in_dim=384, out_dim=65536):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(),
                                 nn.Linear(2048, 256))
        for layer in self.mlp[::2]:
            nn.init.trunc_normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)
        self.last = nn.Linear(256, out_dim, bias=False)

    def forward(self, x):
        # Both the features and the last layer's rows have length 1, so every output is a cosine similarity.
        # Paper: for ViT-S the rows' lengths are learned. We use the public code's default, which is more stable.
        return F.linear(F.normalize(self.mlp(x), dim=-1), F.normalize(self.last.weight, dim=-1))


class Loss(nn.Module):
    """The student's output for every crop should match the teacher's output for the large crops."""

    def __init__(self, out_dim=65536):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student, teacher, teacher_temp):
        """student: [crops * B, out_dim], teacher: [2 * B, out_dim]. Returns the loss and the teacher's entropy."""
        n_crops = 2 * len(student) // len(teacher)
        log_p = F.log_softmax(student / 0.1, dim=-1).chunk(n_crops)
        # Centering and a low temperature (sharpening) together prevent collapse.
        q = F.softmax((teacher - self.center) / teacher_temp, dim=-1)
        pairs = [-(t * s).sum(-1).mean() for i, t in enumerate(q.chunk(2)) for j, s in enumerate(log_p) if i != j]
        self.center = 0.9 * self.center + 0.1 * teacher.mean(0, keepdim=True)
        entropy = -(q * q.clamp(min=1e-30).log()).sum(-1).mean()
        return sum(pairs) / len(pairs), entropy


@torch.no_grad()
def update_teacher(student, teacher, momentum):
    """The teacher is a slow-moving average of the student."""
    for s, t in zip(student.parameters(), teacher.parameters()):
        t.mul_(momentum).add_(s, alpha=1 - momentum)


def cosine(start, end, progress):
    """Move from start to end along a cosine curve, for progress from 0 to 1."""
    return end + (start - end) * (1 + math.cos(math.pi * progress)) / 2
