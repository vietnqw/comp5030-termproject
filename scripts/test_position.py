"""Do our boxes mark the middle of the photo because the patch keys carry their position?

python -m scripts.test_position scratch/dino_s0/final.pth scratch/paste_s0/final.pth official
The part of the last block's keys that all photos share at a position is measured on 2,000 Imagenette training photos,
without labels, and subtracted from the keys of each Oxford-IIIT Pet practice photo. For each network:
- keys: TokenCut as in scripts/evaluate.py; no_position: after the subtraction; only_position: with the shared part alone.
- corloc, on all photos; corloc_hard, on the photos where the best fixed box in the middle (65% x 80%) fails;
  size_correlation, between the area of our box and of the right one, as shares of the photo.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data import TO_TENSOR, OxfordPet, imagenette
from src.models import PATCH, encode, load_encoder
from src.tokencut import patches_to_box, tokencut
from scripts.evaluate import box_iou

FIXED = torch.tensor([0.175, 0.1, 0.825, 0.9])  # the best fixed box, see docs/milestones.md


def resize(grid, h, w):
    """grid: [dim, H, W]. Averages or interpolates it to [dim, h, w]."""
    return F.interpolate(grid[None], (h, w), mode="bilinear", antialias=True, align_corners=False)[0]


def key_grid(vit, photo):
    """The last block's keys of one photo, [dim, h, w], each of length 1, as TokenCut uses them."""
    _, keys, attn = encode(vit, F.pad(photo, (0, -photo.shape[2] % PATCH, 0, -photo.shape[1] % PATCH))[None].cuda())
    return F.normalize(keys[0], dim=-1).T.reshape(-1, *attn.shape[-2:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    args = parser.parse_args()
    train = imagenette("train", TO_TENSOR)
    train = Subset(train, torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:2000].tolist())
    for source in args.encoders:
        name = source if source in ("official", "random") else Path(source).parent.name
        vit = load_encoder(source).cuda()
        shared = sum(resize(key_grid(vit, photo), 14, 14) for photo, _ in DataLoader(train, batch_size=None, num_workers=4))
        shared = shared / len(train)
        shared = shared - shared.mean((1, 2), keepdim=True)  # only what differs between positions

        rows = {"keys": [], "no_position": [], "only_position": []}
        for photo, _, answer, _ in DataLoader(OxfordPet("trainval"), batch_size=None, num_workers=4):
            height, width = photo.shape[1:]
            size = torch.tensor([width, height, width, height])
            grid = key_grid(vit, photo)
            h, w = grid.shape[1:]
            position = resize(shared, h, w)
            for kind, x in (("keys", grid), ("no_position", grid - position), ("only_position", position)):
                box = patches_to_box(tokencut(x.flatten(1).T, h, w), height, width)
                rows[kind].append([box_iou(box, answer[None]).item(), box_iou(FIXED * size, answer[None]).item(),
                                   *((b[2:] - b[:2]).prod().item() for b in (box / size, answer / size))])
        scores = {}
        for kind, values in rows.items():
            iou, fixed, ours, right = torch.tensor(values).T
            scores[kind] = {"corloc": 100 * (iou >= 0.5).float().mean().item(),
                            "corloc_hard": 100 * (iou[fixed < 0.5] >= 0.5).float().mean().item(),
                            "size_correlation": torch.corrcoef(torch.stack([ours, right]))[0, 1].item()}
        scores["hard_photos"] = int((fixed < 0.5).sum())
        print(name, json.dumps(scores, indent=1), flush=True)
        out = Path("data/results/position") / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(scores))


if __name__ == "__main__":
    main()
