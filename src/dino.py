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

    def __call__(self, photo, object_mask=None):
        """object_mask: a black and white picture of the photo's size. If given, it is cut in the same way as the photo
        and added to each crop as a fourth channel."""
        return [crop(photo) if object_mask is None else self.with_mask(crop, photo, object_mask)
                for crop in self.large + self.small]

    @staticmethod
    def with_mask(crop, photo, object_mask):
        start = torch.get_rng_state()
        image = crop(photo)
        end = torch.get_rng_state()
        torch.set_rng_state(start)  # the same random numbers give the mask the same cut and flip
        mask = T.functional.to_tensor(T.Compose(crop.transforms[:2])(object_mask))
        torch.set_rng_state(end)
        return torch.cat([image, mask])


def usable(objects):
    """objects: [n, 1, H, W], 1 on the object. An image with less than 20% object counts as object everywhere."""
    return torch.where(objects.mean((1, 2, 3), keepdim=True) >= 0.2, objects, 1.0)


def paste_on_others(images, chosen, onto="photo", objects=None, shift=1):
    """Our change P1. Shrink each chosen image to 40-75% of its side and paste it, with soft edges, at a random place
    on the image `shift` places before it in the batch. images: [n, 3, H, W], with no two of these from the same photo.

    Ablations: onto="grey" pastes on the mean colour instead of a photo; onto="hard" leaves out the soft edges.
    Our change P3: objects, [n, 1, H, W], is 1 on each image's object. Only the object is then pasted, without its own
    background. An image with less than 20% object is pasted whole, as in P1.
    Returns the images and how much of each pixel is still its own photo, [n, 1, H, W] (1 if not chosen)."""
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
    # Not a clean blend: just outside the pasted image, shrunk is 0, so a rim of about 4 pixels is up to 40% greyer. Kept, because
    # all P1 runs have it; without soft edges ("hard") the boxes were as good.
    alpha = covered if onto == "hard" else F.avg_pool2d(covered, 9, 1, 4, count_include_pad=False)  # soft edges
    if objects is not None:
        # "border": covered already fades the image's edge, so the mask must not fade it again.
        alpha = alpha * F.grid_sample(usable(objects), grid, padding_mode="border", align_corners=False)
    background = torch.zeros_like(images) if onto == "grey" else images.roll(shift, 0)  # 0 is the mean after normalizing
    pasted = alpha * shrunk + (1 - alpha) * background
    # At the edge, shrunk is already faded by covered, so the photo's own weight there is alpha * covered.
    chosen = chosen[:, None, None, None]
    return torch.where(chosen, pasted, images), torch.where(chosen, alpha * covered, 1.0)


def swap_background(images, mask, chosen):
    """Our change P2. Keep the chosen images inside the mask and take the rest, with soft edges, from the image before
    it in the batch. images: [n, 3, H, W]; mask: [n, h, w], the teacher's attention mask on the same images."""
    alpha = F.interpolate(mask[:, None].to(images.dtype), size=images.shape[-2:], mode="bilinear")
    swapped = alpha * images + (1 - alpha) * images.roll(1, 0)
    return torch.where(chosen[:, None, None, None], swapped, images)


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

        share: [(crops - 2) * B], only for the mixed-target ablation of P1. The target of a small crop is then its own
        photo's by this share and, for the rest, the photo before it in the batch, on which it was pasted (as Un-Mix).
        """
        n_crops = 2 * len(student) // len(teacher)
        log_p = F.log_softmax(student / 0.1, dim=-1).chunk(n_crops)
        # Centering and a low temperature (sharpening) together prevent collapse.
        q = F.softmax((teacher - self.center) / teacher_temp, dim=-1)
        shares = [None, None] + list(share[:, None].chunk(n_crops - 2)) if share is not None else [None] * n_crops

        def target(t, w):
            return t if w is None else w * t + (1 - w) * t.roll(1, 0)
        pairs = [-(target(t, w) * s).sum(-1).mean()
                 for i, t in enumerate(q.chunk(2)) for j, (s, w) in enumerate(zip(log_p, shares)) if i != j]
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


def patch_contrast(student, teacher, student_own, teacher_own):
    """CP2's dense loss (Wang et al., ECCV 2022, eq. 2). Both see the same photo pasted on different photos. Each pasted patch
    of the student should be like the teacher's pasted patches and unlike the teacher's background patches.

    student, teacher: [B, P, dim]; student_own, teacher_own: [B, P] bool, True on the pasted patches.
    Returns the loss and, to see whether it works, how much more alike pasted patches are than pasted and background."""
    alike = F.normalize(student, dim=-1) @ F.normalize(teacher, dim=-1).transpose(1, 2)  # [B, P, P]; paper: temperature 1
    pasted = student_own[:, :, None] & teacher_own[:, None]
    background = student_own[:, :, None] & ~teacher_own[:, None]

    def mean(values, where):
        return (values * where).sum((1, 2)) / where.sum((1, 2)).clamp(min=1)
    loss = -mean(alike.log_softmax(-1), pasted)
    return loss.mean(), (mean(alike, pasted) - mean(alike, background)).mean().detach()


@torch.no_grad()
def update_teacher(student, teacher, momentum):
    """The teacher is a slow-moving average of the student."""
    for s, t in zip(student.parameters(), teacher.parameters()):
        t.mul_(momentum).add_(s, alpha=1 - momentum)


def cosine(start, end, progress):
    """Move from start to end along a cosine curve, for progress from 0 to 1."""
    return end + (start - end) * (1 + math.cos(math.pi * progress)) / 2
