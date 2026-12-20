"""The parts of DINO (Caron et al., 2021): crops, head, loss, teacher update and schedules.

Also iBOT's masked patch loss (Zhou et al., 2022), our attempt to make DINO localize when trained on little data.
"""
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


def random_masks(n, h, w):
    """Which patches of each crop the student does not see: none for half the crops, a random 10-50% for the rest.

    iBOT hides blocks of patches; its README reports random patches work slightly better.
    """
    ratio = torch.where(torch.rand(n) < 0.5, 0.0, torch.empty(n).uniform_(0.1, 0.5))
    rank = torch.rand(n, h * w).argsort(1).argsort(1)  # a random order of the patches of each crop
    return (rank < (ratio * h * w).round()[:, None]).reshape(n, h, w)


def masked_tokens(vit, images, mask_token, masks):
    """timm's forward_features, with the hidden patches replaced by a learned token. Returns [B, 1 + h*w, dim]."""
    x = vit.patch_embed(images)  # [B, h, w, dim]
    x = torch.where(masks[..., None], mask_token.to(x.dtype), x)
    return vit.norm(vit.blocks(vit.norm_pre(vit._pos_embed(x))))


class PatchLoss(nn.Module):
    """iBOT: for every hidden patch, the student's output should match the teacher's output for the same patch,
    which the teacher sees. Unlike DINO's loss, this trains every patch, not only the class token."""

    def __init__(self, out_dim=8192):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, 1, out_dim))

    def forward(self, student, teacher, masks, teacher_temp):
        """student, teacher: [B, h*w, out_dim] for the same crops; masks: [B, h*w], True where hidden.

        Returns the loss and the teacher's entropy, to watch for collapse as with the class token.
        """
        q = F.softmax((teacher - self.center) / teacher_temp, dim=-1)
        loss = -(q * F.log_softmax(student / 0.1, dim=-1)).sum(-1)
        # Average over the hidden patches of each crop, then over crops; crops with none hidden count as 0.
        loss = ((loss * masks).sum(1) / masks.sum(1).clamp(min=1)).mean()
        self.center = 0.9 * self.center + 0.1 * teacher.mean((0, 1), keepdim=True)
        entropy = -(q * q.clamp(min=1e-30).log()).sum(-1).mean()
        return loss, entropy


@torch.no_grad()
def update_teacher(student, teacher, momentum):
    """The teacher is a slow-moving average of the student."""
    for s, t in zip(student.parameters(), teacher.parameters()):
        t.mul_(momentum).add_(s, alpha=1 - momentum)


def cosine(start, end, progress):
    """Move from start to end along a cosine curve, for progress from 0 to 1."""
    return end + (start - end) * (1 + math.cos(math.pi * progress)) / 2
