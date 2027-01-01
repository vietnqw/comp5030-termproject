"""Find objects with one linear classifier learned from the network's own TokenCut masks. Uses no labels.

python -m scripts.find_objects scratch/paste_s0/final.pth      # first: TokenCut masks of the training photos
python -m scripts.learn_objects scratch/paste_s0/final.pth                 # practice photos: learns and saves the classifier
python -m scripts.learn_objects scratch/paste_s0/final.pth --photos test   # uses the saved one
TokenCut looks at one photo at a time and follows whatever is strongest in it. A classifier fitted on the masks of all
Imagenette training photos keeps what objects have in common. The idea is from FOUND (arXiv 2212.07834, one 1x1
convolution trained from coarse masks of self-supervised features) and SelfMask (arXiv 2203.12614). Here the network,
the masks and the classifier all come from the same 9,469 photos.
- The photos are cut at random, so that "in the middle" helps the classifier less.
- Photos whose mask covers much of the edge are left out (rule in PhotosWithObjects, chosen with Pet practice masks).
Controls, to see which part helps:
- tokencut: the usual boxes; tokencut_largest: the largest connected group on TokenCut's object side, as we do here,
  not the one around the most extreme patch
- position: the same classifier, but it sees only where a patch is
- no_edge_rule: learned from all photos
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader

from src.data import TO_TENSOR, VOC07, OxfordPet, PhotosWithObjects
from src.dino import Crops
from src.models import PATCH, load_encoder
from src.tokencut import patches_to_box, patches_to_pixels, split_vector, tokencut
from scripts.evaluate import box_iou, mask_iou
from scripts.probe_boxes import features, fit, largest_group
from scripts.test_position import FIXED

CUT = T.Compose([T.RandomResizedCrop(224, scale=(0.25, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                 T.RandomHorizontalFlip(), TO_TENSOR])


def cut(photo, object_mask):
    return Crops.with_mask(CUT, photo, object_mask)


def learn(vit, masks_path):
    """Returns the classifiers {name: (features it reads, score function)} and the number of photos used."""
    train = PhotosWithObjects(masks_path, cut)
    kept = torch.tensor([not mask.all() for mask in train.masks])  # all ones: failed the edge rule
    saved = np.load(masks_path)
    train.masks = [saved[f"arr_{i}"] for i in range(len(train))]
    x, y = {"keys": [], "position": []}, []
    for image, _ in DataLoader(train, batch_size=None, num_workers=4):
        found, h, w = features(vit, image[:3])
        few = torch.randperm(h * w)[:64]
        y.append(F.avg_pool2d(image[3:], PATCH).flatten()[few] > 0.5)
        for kind in x:
            x[kind].append(found[kind][few.cuda()])
    x = {kind: torch.cat(rows) for kind, rows in x.items()}
    y = torch.cat(y).float().cuda()
    use = kept.repeat_interleave(64).cuda()
    return {"learned": ("keys", fit(x["keys"][use], y[use])),
            "position": ("position", fit(x["position"][use], y[use])),
            "no_edge_rule": ("keys", fit(x["keys"], y))}, int(kept.sum())


def find(vit, photo, classifiers):
    """Returns the object's patches, [h, w] bool, for each way of finding it."""
    x, h, w = features(vit, photo)
    first = tokencut(x["keys"], h, w)
    split = split_vector(x["keys"])
    split = split - split.mean()
    if split.reshape(h, w)[first.to(split.device)][0] < 0:  # make TokenCut's object side the positive one
        split = -split
    return {"tokencut": first, "tokencut_largest": largest_group(split, h, w)} | {
        name: largest_group(score(x[kind]), h, w) for name, (kind, score) in classifiers.items()}


def evaluate(vit, classifiers, photos):
    """Scores each way of finding the object; the classifier named "learned" also on upside-down photos."""
    dataset = VOC07() if photos == "voc07" else OxfordPet(photos)
    rows = []
    for photo, *answer in DataLoader(dataset, batch_size=None, num_workers=4):
        height, width = photo.shape[1:]
        size = torch.tensor([width, height, width, height])
        mask, boxes = (None, answer[0]) if photos == "voc07" else (answer[0], answer[1][None])
        row = {"fixed": box_iou(FIXED * size, boxes).max().item(), "size": [width, height], "right_boxes": boxes.tolist()}
        for key, patches in find(vit, photo, classifiers).items():
            box = patches_to_box(patches, height, width)
            row[key] = {"box": box.tolist(), "iou": box_iou(box, boxes).max().item()}
            if mask is not None:
                row[key]["mask_iou"] = mask_iou(patches_to_pixels(patches, height, width), mask)
        if mask is not None:
            row["is_cat"] = answer[2]
            turned = find(vit, photo.flip(1), classifiers)["learned"]
            x1, y1, x2, y2 = boxes[0].tolist()
            row["upside_down"] = box_iou(patches_to_box(turned, height, width),
                                         torch.tensor([[x1, height - y2, x2, height - y1]])).item()
        rows.append(row)

    def share(values):
        return 100 * sum(v >= 0.5 for v in values) / len(values)

    scores = {"fixed": share([r["fixed"] for r in rows])}
    for key in ["tokencut", "tokencut_largest", *classifiers]:
        scores[key] = {"corloc": share([r[key]["iou"] for r in rows]),
                       "corloc_hard": share([r[key]["iou"] for r in rows if r["fixed"] < 0.5]),
                       "corloc_70": 100 * sum(r[key]["iou"] >= 0.7 for r in rows) / len(rows),
                       "mean_iou": 100 * sum(r[key]["iou"] for r in rows) / len(rows)}
        if photos != "voc07":
            scores[key] |= {"mask_iou": 100 * sum(r[key]["mask_iou"] for r in rows) / len(rows),
                            "corloc_cats": share([r[key]["iou"] for r in rows if r["is_cat"]]),
                            "corloc_dogs": share([r[key]["iou"] for r in rows if not r["is_cat"]])}
    if photos != "voc07":
        scores["learned"]["corloc_upside_down"] = share([r["upside_down"] for r in rows])
    return scores, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    parser.add_argument("--masks", help="learn from the masks of this other network, such as paste_s0")
    parser.add_argument("--photos", choices=["trainval", "test", "voc07"], default="trainval")
    args = parser.parse_args()
    for source in args.encoders:
        start = time.time()
        torch.manual_seed(0)
        name = source if source == "official" else Path(source).parent.name
        vit = load_encoder(source).cuda()
        masks_path = f"data/results/objects/{args.masks or name}_train.npz"
        if args.masks:
            name += f"_masks_{args.masks}"
        saved = Path("data/results/learned/classifiers") / f"{name}.pt"
        if args.photos == "trainval":
            classifiers, n_kept = learn(vit, masks_path)
            saved.parent.mkdir(parents=True, exist_ok=True)
            torch.save((classifiers, n_kept), saved)
        else:  # the same classifier as on the practice photos
            classifiers, n_kept = torch.load(saved, weights_only=False)
        minutes = (time.time() - start) / 60
        scores, rows = evaluate(vit, classifiers, args.photos)
        print(name, args.photos, json.dumps(scores, indent=1), flush=True)
        out = Path("data/results/learned") / args.photos / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"encoder": source, "seed": 0, "gpu": torch.cuda.get_device_name(), "minutes_to_learn":
                                   minutes, "training_photos": n_kept, "scores": scores, "rows": rows}))


if __name__ == "__main__":
    main()
