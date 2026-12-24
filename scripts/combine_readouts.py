"""Check on the practice photos: do several photo sizes, or several seeds together, give better boxes without training?

python -m scripts.combine_readouts scratch/paste_s0/final.pth scratch/paste_s1/final.pth scratch/paste_s2/final.pth
Averages the classifier's score of each patch over the photo at 2/3, 1 and 1.5 times its size and their mirror images, and
over the networks given. "learned": the classifier of scripts/learn_objects.py, without labels. "correct": the classifier of
scripts/probe_boxes.py, fitted with the correct masks of the other half of the photos; a diagnostic, never a result.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import ANIMAL, OxfordPet
from src.models import PATCH, load_encoder
from src.tokencut import patches_to_box
from scripts.evaluate import box_iou
from scripts.learn_objects import learn
from scripts.probe_boxes import features, fit, largest_group
from scripts.test_position import FIXED

SIZES = (2 / 3, 1, 1.5)


def pad(image):
    return F.pad(image, (0, -image.shape[-1] % PATCH, 0, -image.shape[-2] % PATCH))


def score_maps(vit, photo, score):
    """Returns the patch scores [h, w] of the photo as it is, and their average over all sizes and mirror images."""
    photo = pad(photo)
    h, w = photo.shape[1] // PATCH, photo.shape[2] // PATCH
    maps = []
    for size in SIZES:
        sides = max(1, round(h * size)) * PATCH, max(1, round(w * size)) * PATCH
        image = photo if size == 1 else F.interpolate(photo[None], sides, mode="bicubic", antialias=True)[0]
        for mirrored in (False, True):
            x, a, b = features(vit, image.flip(2) if mirrored else image)
            found = score(x["keys"]).reshape(1, 1, a, b)
            found = found.flip(3) if mirrored else found
            maps.append(F.interpolate(found, (h, w), mode="bilinear", antialias=True)[0, 0])
            if size == 1 and not mirrored:
                usual = maps[-1]
    return usual, torch.stack(maps).mean(0)


def fit_correct(vit, photos, half):
    """One classifier per half of the photos, fitted with the correct masks of the other half."""
    x, y, owner = [], [], []
    for i, (photo, mask, _, _) in enumerate(photos):
        keys = features(vit, photo)[0]["keys"]
        few = torch.randperm(len(keys))[:32]
        x.append(keys[few.cuda()])
        y.append(F.avg_pool2d(pad((mask == ANIMAL).float()[None]), PATCH).flatten()[few] > 0.5)
        owner.append(half[i].expand(len(few)))
    x, y, owner = torch.cat(x), torch.cat(y).float().cuda(), torch.cat(owner).cuda()
    return [fit(x[owner != side], y[owner != side]) for side in (0, 1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    args = parser.parse_args()
    photos = DataLoader(OxfordPet("trainval"), batch_size=None, num_workers=4)
    half = torch.randperm(len(photos), generator=torch.Generator().manual_seed(0)) % 2
    names = [Path(source).parent.name for source in args.encoders]
    maps = {}  # (network, classifier, sizes) -> one score map per photo
    for source, name in zip(args.encoders, names):
        torch.manual_seed(0)
        vit = load_encoder(source).cuda()
        learned = learn(vit, f"data/results/objects/{name}_train.npz")[0]["learned"][1]
        correct = fit_correct(vit, photos, half)
        for i, (photo, *_) in enumerate(photos):
            for kind, score in (("learned", learned), ("correct", correct[half[i]])):
                for sizes, found in zip(("one", "several"), score_maps(vit, photo, score)):
                    maps.setdefault((name, kind, sizes), []).append(found.cpu())
    for kind in ("learned", "correct"):
        for sizes in ("one", "several"):
            # Each network's scores are divided by their spread, so that none counts more than the others.
            parts = [maps[name, kind, sizes] for name in names]
            spread = [torch.cat([m.flatten() for m in part]).std() for part in parts]
            maps["together", kind, sizes] = [sum(m / s for m, s in zip(group, spread)) for group in zip(*parts)]

    ious = {key: [] for key in maps}
    fixed = []
    for i, (photo, _, answer, _) in enumerate(photos):
        height, width = photo.shape[1:]
        fixed.append(box_iou(FIXED * torch.tensor([width, height, width, height]), answer[None]).item())
        for key in maps:
            found = maps[key][i]
            box = patches_to_box(largest_group(found.flatten(), *found.shape), height, width)
            ious[key].append(box_iou(box, answer[None]).item())
    fixed = torch.tensor(fixed)
    results = {}
    for key, iou in ious.items():
        iou = torch.tensor(iou)
        results[" ".join(key)] = {"corloc": 100 * (iou >= 0.5).float().mean().item(),
                                  "corloc_hard": 100 * (iou[fixed < 0.5] >= 0.5).float().mean().item(),
                                  "corloc_70": 100 * (iou >= 0.7).float().mean().item(), "ious": iou.tolist()}
        print(" ".join(key), {k: round(v, 1) for k, v in results[" ".join(key)].items() if k != "ious"}, flush=True)
    out = Path("data/results/combined") / f"{'+'.join(names)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"encoders": args.encoders, "seed": 0, "gpu": torch.cuda.get_device_name(),
                               "scores": results}))


if __name__ == "__main__":
    main()
