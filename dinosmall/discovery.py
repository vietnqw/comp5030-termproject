"""Per-image object discovery: attention masks (DINO) and a TokenCut box."""
import torch
import torch.nn.functional as F

from .attention import attention_and_keys, mass_mask
from .tokencut import box_from_mask, tokencut


def pad_to_multiple(img, patch):
    """Zero-pad right/bottom so H and W are multiples of the patch size (as in LOST/TokenCut)."""
    H, W = img.shape[-2:]
    return F.pad(img, (0, (-W) % patch, 0, (-H) % patch))


def to_pixels(token_map, patch, image_hw):
    """[..., h, w] token map -> [..., H, W] pixel map (nearest), cropped to the unpadded image."""
    up = token_map.repeat_interleave(patch, dim=-2).repeat_interleave(patch, dim=-1)
    return up[..., :image_hw[0], :image_hw[1]]


@torch.no_grad()
def analyse_image(backbone, img, keep=0.6, tau=0.2):
    """
    img: one normalised image [3, H, W] (any size).
    Returns numpy arrays at pixel resolution:
      head_masks     [heads, H, W]  each head's attention mask keeping `keep` of the mass
      mean_mask      [H, W]         same, for the head-averaged attention
      tokencut_mask  [H, W]         TokenCut foreground part that holds the seed
      attention      [H, W]         head-averaged [CLS] attention, for plots
      box            [4]            TokenCut box x1, y1, x2, y2
    """
    patch = backbone.patch_embed.patch_size[0]
    image_hw = tuple(img.shape[-2:])
    device = next(backbone.parameters()).device
    cls_attn, keys = attention_and_keys(backbone, pad_to_multiple(img, patch)[None].to(device))
    cls_attn = cls_attn[0].cpu()
    heads, h, w = cls_attn.shape
    mean_attn = cls_attn.mean(dim=0)

    head_masks = mass_mask(cls_attn.reshape(heads, -1), keep).reshape(heads, h, w)
    mean_mask = mass_mask(mean_attn.reshape(-1), keep).reshape(h, w)
    foreground, seed, _ = tokencut(keys[0], (h, w), tau)  # keys stay on the GPU
    box, component = box_from_mask(foreground, seed, patch, image_hw)

    return {
        "head_masks": to_pixels(head_masks, patch, image_hw).numpy(),
        "mean_mask": to_pixels(mean_mask, patch, image_hw).numpy(),
        "tokencut_mask": to_pixels(torch.from_numpy(component), patch, image_hw).numpy(),
        "attention": to_pixels(mean_attn, patch, image_hw).numpy(),
        "box": box,
    }
