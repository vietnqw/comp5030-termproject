"""Why does a network fail to localize? Scores on the Oxford-IIIT Pet practice photos, layer by layer.

python -m scripts.diagnose scratch/dino_s0/final.pth --name dino_s0
For each block: TokenCut CorLoc with that block's keys, attention-mask IoU, and how much of the class token's
attention falls on the animal. For the last block: is the attention the same for every photo (a position bias),
and does one patch take most of it (an artifact token).
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data import ANIMAL, OxfordPet
from src.models import PATCH, load_encoder
from src.tokencut import attention_mask, patches_to_box, patches_to_pixels, tokencut
from scripts.evaluate import box_iou, mask_iou


@torch.no_grad()
def encode_all(vit, images):
    """Like encode in src/models.py, for every block: a list of (keys [h*w, dim], attn [heads, h, w])."""
    saved = []
    hooks = [b.attn.qkv.register_forward_hook(lambda m, a, out: saved.append(out)) for b in vit.blocks]
    try:
        vit(images)
    finally:
        for hook in hooks:
            hook.remove()
    h, w = images.shape[-2] // PATCH, images.shape[-1] // PATCH
    heads = vit.blocks[0].attn.num_heads
    out = []
    for qkv, block in zip(saved, vit.blocks):
        _, N, _ = qkv.shape
        q, k, _ = qkv[0].float().reshape(N, 3, heads, -1).permute(1, 2, 0, 3)
        attn = (q[:, :1] @ k.transpose(-2, -1) * block.attn.scale).softmax(-1)[:, 0, 1:]
        out.append((k.transpose(0, 1).reshape(N, -1)[1:], attn.reshape(heads, h, w)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder")
    parser.add_argument("--name", required=True)
    parser.add_argument("--n", type=int, default=1000, help="first n practice photos")
    parser.add_argument("--max-side", type=int, default=480, help="shrink photos so the longer side is at most this")
    parser.add_argument("--seed", type=int, default=0, help="only for the random encoder")
    args = parser.parse_args()

    vit = load_encoder(args.encoder, args.seed).cuda()
    photos = Subset(OxfordPet("trainval"), range(args.n))
    n_blocks = len(vit.blocks)
    hits, mask_ious, on_animal = torch.zeros(n_blocks), torch.zeros(n_blocks), torch.zeros(n_blocks)
    fixed_maps, top_patch = [], []
    for photo, mask, _, _ in DataLoader(photos, batch_size=None, num_workers=8):
        scale = min(1, args.max_side / max(photo.shape[1:]))
        if scale < 1:
            size = [round(s * scale) for s in photo.shape[1:]]
            photo = F.interpolate(photo[None], size, mode="bicubic", antialias=True)[0]
            mask = F.interpolate(mask[None, None].float(), size, mode="nearest")[0, 0].long()
        height, width = photo.shape[1:]
        ys, xs = (mask == ANIMAL).nonzero(as_tuple=True)
        answer = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]])
        padded = F.pad(photo, (0, -width % PATCH, 0, -height % PATCH))
        layers = encode_all(vit, padded[None].cuda())
        # Share of each patch that shows the animal, to measure where the attention goes.
        animal = F.pad((mask == ANIMAL).float(), (0, -width % PATCH, 0, -height % PATCH))
        animal_patches = F.avg_pool2d(animal[None], PATCH)[0]
        for i, (keys, attn) in enumerate(layers):
            box = patches_to_box(tokencut(keys, *attn.shape[-2:]), height, width)
            hits[i] += box_iou(box, answer).item() >= 0.5
            mask_ious[i] += mask_iou(patches_to_pixels(attention_mask(attn).cpu(), height, width), mask)
            mean = attn.mean(0).cpu()
            # 1 means attention spreads like the animal's area; above 1 means it focuses on the animal.
            on_animal[i] += (mean * animal_patches).sum() / mean.sum() / animal_patches.mean()
        last = layers[-1][1].mean(0)
        top_patch.append((last.max() / last.sum()).item())
        fixed_maps.append(F.interpolate(last[None, None], (14, 14), mode="bilinear")[0, 0].flatten().cpu())

    maps = torch.stack(fixed_maps)
    # Cosine similarity of each photo's map with the average map: near 1 if attention depends on position only.
    position_bias = F.cosine_similarity(maps, maps.mean(0, keepdim=True)).mean().item()
    n = len(photos)
    scores = {"encoder": args.encoder, "photos": n, "max_side": args.max_side,
              "corloc": (100 * hits / n).tolist(), "mask_iou": (100 * mask_ious / n).tolist(),
              "attention_on_animal": (on_animal / n).tolist(),
              "position_bias": position_bias, "top_patch_share": sum(top_patch) / n}
    print(args.name, json.dumps({k: [round(x, 2) for x in v] if isinstance(v, list) else v for k, v in scores.items()}))
    out = Path("data/results/diagnose") / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores))


if __name__ == "__main__":
    main()
