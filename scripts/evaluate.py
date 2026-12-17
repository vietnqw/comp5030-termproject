"""Score one encoder on finding objects.

python -m scripts.evaluate official voc07                                    # check TokenCut: the paper has 68.8
python -m scripts.evaluate scratch/dino_s0/final.pth trainval --name dino_s0
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import ANIMAL, BORDER, VOC07, OxfordPet
from src.models import PATCH, encode, load_encoder
from src.tokencut import attention_mask, patches_to_box, patches_to_pixels, tokencut


def box_iou(box, boxes):
    """IoU of one box with each of [M, 4] boxes."""
    top_left = torch.maximum(box[:2], boxes[:, :2])
    bottom_right = torch.minimum(box[2:], boxes[:, 2:])
    shared = (bottom_right - top_left).clamp(min=0).prod(1)
    return shared / ((box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(1) - shared)


def mask_iou(pixels, mask):
    """IoU of our mask with the animal, ignoring the uncertain border pixels."""
    sure = mask != BORDER
    ours, animal = pixels & sure, mask == ANIMAL
    return ((ours & animal).sum() / (ours | animal).sum()).item()


def find_object(vit, photo):
    """Returns TokenCut's box and the attention mask for one photo."""
    height, width = photo.shape[1:]
    padded = F.pad(photo, (0, -width % PATCH, 0, -height % PATCH))  # the ViT needs whole patches
    _, keys, attn = encode(vit, padded[None].cuda())
    box = patches_to_box(tokencut(keys[0], *attn.shape[-2:]), height, width)
    return box, patches_to_pixels(attention_mask(attn[0]).cpu(), height, width)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", help='"official", "random" or a path to saved weights')
    parser.add_argument("photos", choices=["voc07", "trainval", "test"])
    parser.add_argument("--name", help="name of the result file (default: the encoder)")
    parser.add_argument("--seed", type=int, default=0, help="only for the random encoder")
    args = parser.parse_args()

    vit = load_encoder(args.encoder, args.seed).cuda()
    dataset = VOC07() if args.photos == "voc07" else OxfordPet(args.photos)
    rows = []
    for photo, *answer in DataLoader(dataset, batch_size=None, num_workers=8):
        box, pixels = find_object(vit, photo)
        height, width = photo.shape[1:]
        boxes = answer[0] if args.photos == "voc07" else answer[1][None]
        whole_photo = torch.tensor([0, 0, width, height])
        row = {"box_iou": box_iou(box, boxes).max().item(), "whole_photo_iou": box_iou(whole_photo, boxes).max().item()}
        if args.photos != "voc07":
            mask, _, is_cat = answer
            row |= {"mask_iou": mask_iou(pixels, mask), "is_cat": is_cat,
                    "animal_share": (mask == ANIMAL).float().mean().item()}
        rows.append(row)

    def corloc(key, rows):
        return 100 * sum(row[key] >= 0.5 for row in rows) / len(rows)

    scores = {"photos": len(rows), "corloc": corloc("box_iou", rows), "whole_photo_corloc": corloc("whole_photo_iou", rows)}
    if args.photos != "voc07":
        scores |= {"corloc_cats": corloc("box_iou", [row for row in rows if row["is_cat"]]),
                   "corloc_dogs": corloc("box_iou", [row for row in rows if not row["is_cat"]]),
                   "mask_iou": 100 * sum(row["mask_iou"] for row in rows) / len(rows)}
    print(args.name or args.encoder, args.photos, json.dumps(scores, indent=2))
    out = Path("data/results") / args.photos / f"{args.name or args.encoder}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"encoder": args.encoder, "seed": args.seed, "scores": scores, "rows": rows}))


if __name__ == "__main__":
    main()
