"""The parts of DINO (Caron et al., 2021): crops, head, loss, teacher update and schedules.

paste_on_others is our change to it."""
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


def paste_on_others(images, chosen, onto="photo"):
    """Our change. Shrink each chosen image to 40-75% of its side and paste it, with soft edges, at a random place on the
    image before it in the batch, which comes from another photo. images: [n, 3, H, W], chosen: [n] bool.

    onto="grey" is a control: it pastes on plain grey instead of a photo.
    Returns the images and which share of each one still shows its own photo, [n]."""
    n, device = len(images), images.device
    side = torch.empty(n, device=device).uniform_(0.4, 0.75)
    centre = (1 - side)[:, None] * torch.empty(n, 2, device=device).uniform_(-1, 1)
    # affine_grid maps each output position x to x' = (x - centre) / side in the pasted image.
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1 / side
    theta[:, :, 2] = -centre / side[:, None]
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    shrunk = F.grid_sample(images, grid, align_corners=False)
    covered = F.grid_sample(torch.ones_like(images[:, :1]), grid, align_corners=False)  # 0 outside the pasted image
    # The soft edge leaves a rim of about 4 pixels that is up to 40% greyer. All our runs have it.
    alpha = F.avg_pool2d(covered, 9, 1, 4, count_include_pad=False)
    background = torch.zeros_like(images) if onto == "grey" else images.roll(1, 0)  # 0 is the mean after normalizing
    pasted = alpha * shrunk + (1 - alpha) * background
    share = (alpha * covered).mean((1, 2, 3))
    return torch.where(chosen[:, None, None, None], pasted, images), torch.where(chosen, share, 1.0)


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

    def forward(self, student, teacher, teacher_temp, share=None):
        """student: [crops * B, out_dim], teacher: [2 * B, out_dim]. Returns the loss and the teacher's entropy.

        share: [(crops - 2) * B], only for the mixed-target control. A small crop's target is then its own photo's by this
        share and, for the rest, that of the photo it was pasted on (as in Un-Mix, Shen et al., 2022).
        """
        n_crops = 2 * len(student) // len(teacher)
        log_p = F.log_softmax(student / 0.1, dim=-1).chunk(n_crops)
        # Centering and a low temperature (sharpening) together prevent collapse.
        q = F.softmax((teacher - self.center) / teacher_temp, dim=-1)
        shares = [1, 1] + ([1] * (n_crops - 2) if share is None else list(share[:, None].chunk(n_crops - 2)))
        pairs = [-((w * t + (1 - w) * t.roll(1, 0)) * s).sum(-1).mean()
                 for i, t in enumerate(q.chunk(2)) for j, (s, w) in enumerate(zip(log_p, shares)) if i != j]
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
