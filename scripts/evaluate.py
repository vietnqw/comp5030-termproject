"""Score one encoder on finding objects, or on telling categories apart.

python -m scripts.evaluate official voc07                                    # check TokenCut: the paper has 68.8
python -m scripts.evaluate scratch/dino_s0/final.pth trainval --name dino_s0
python -m scripts.evaluate scratch/dino_s0/final.pth imagenette --name dino_s0
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import ANIMAL, BORDER, CENTER_CROP, VOC07, OxfordPet, imagenette
from src.models import PATCH, encode, load_encoder
from src.tokencut import attention_mask, patches_to_box, patches_to_pixels, tokencut


# The best boxes that ignore the photo, for an IoU of at least 0.5 and 0.7: left, top, right, bottom as shares of its
# size. Chosen with the correct boxes of the practice photos, so that they are the hardest simple guesses to beat.
# float64: the second covers exactly 70% of the photo, and rounding must not turn an IoU of 0.7 into a miss.
FIXED_BOX, FIXED_BOX_70 = torch.tensor([[0.175, 0.15, 0.825, 0.925], [0.125, 0.1, 0.925, 0.975]], dtype=torch.float64)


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


def score_objects(vit, photos):
    dataset = VOC07() if photos == "voc07" else OxfordPet(photos)
    rows = []
    for photo, *answer in DataLoader(dataset, batch_size=None, num_workers=8):
        box, pixels = find_object(vit, photo)
        height, width = photo.shape[1:]
        boxes = answer[0] if photos == "voc07" else answer[1][None]
        whole_photo = torch.tensor([0, 0, width, height])
        row = {"box_iou": box_iou(box, boxes).max().item(), "whole_photo_iou": box_iou(whole_photo, boxes).max().item(),
               "box": box.tolist()}
        if photos != "voc07":
            mask, _, is_cat = answer
            row |= {"right_box": boxes[0].tolist(),
                    "fixed_box_iou": box_iou(FIXED_BOX * whole_photo[[2, 3, 2, 3]], boxes).item(),
                    "fixed_box_70_iou": box_iou(FIXED_BOX_70 * whole_photo[[2, 3, 2, 3]], boxes).item(),
                    "mask_iou": mask_iou(pixels, mask), "is_cat": is_cat,
                    "animal_share": (mask == ANIMAL).float().mean().item()}
        rows.append(row)

    def corloc(key, rows, overlap=0.5):
        return 100 * sum(row[key] >= overlap for row in rows) / len(rows)

    scores = {"corloc": corloc("box_iou", rows), "whole_photo_corloc": corloc("whole_photo_iou", rows)}
    if photos != "voc07":
        scores |= {"fixed_box_corloc": corloc("fixed_box_iou", rows),
                   "corloc_70": corloc("box_iou", rows, 0.7),
                   "fixed_box_corloc_70": corloc("fixed_box_70_iou", rows, 0.7),
                   "corloc_cats": corloc("box_iou", [row for row in rows if row["is_cat"]]),
                   "corloc_dogs": corloc("box_iou", [row for row in rows if not row["is_cat"]]),
                   "mask_iou": 100 * sum(row["mask_iou"] for row in rows) / len(rows)}
    return scores, rows


def vote(features, train_features, train_labels, k=20):
    """Each photo gets the category its k most similar training photos vote for. Closer photos count more.

    Follows the DINO paper: cosine similarity, 20 neighbors, votes weighted by exp(similarity / 0.07).
    """
    similarity, nearest = (F.normalize(features) @ F.normalize(train_features).T).topk(k)
    votes = torch.zeros(len(features), int(train_labels.max()) + 1, device=features.device)
    votes.scatter_add_(1, train_labels[nearest], (similarity / 0.07).exp())
    return votes.argmax(1)


def score_categories(vit):
    def describe(split):
        batches = [(encode(vit, photos.cuda())[0], labels)
                   for photos, labels in DataLoader(imagenette(split, CENTER_CROP), 128, num_workers=8)]
        return torch.cat([f for f, _ in batches]), torch.cat([y for _, y in batches]).cuda()

    train_features, train_labels = describe("train")
    features, labels = describe("val")
    right = vote(features, train_features, train_labels) == labels
    return {"knn_accuracy": 100 * right.float().mean().item()}, [{"right": r} for r in right.tolist()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", help='"official", "random" or a path to saved weights')
    parser.add_argument("photos", choices=["voc07", "trainval", "test", "imagenette"])
    parser.add_argument("--name", help="name of the result file (default: the encoder)")
    parser.add_argument("--seed", type=int, default=0, help="only for the random encoder")
    args = parser.parse_args()

    vit = load_encoder(args.encoder, args.seed).cuda()
    scores, rows = score_categories(vit) if args.photos == "imagenette" else score_objects(vit, args.photos)
    scores = {"photos": len(rows), **scores}
    print(args.name or args.encoder, args.photos, json.dumps(scores, indent=2))
    out = Path("data/results") / args.photos / f"{args.name or args.encoder}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"encoder": args.encoder, "seed": args.seed, "scores": scores, "rows": rows}))


if __name__ == "__main__":
    main()
