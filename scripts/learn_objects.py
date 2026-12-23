"""Find objects with one linear classifier learned from the network's own TokenCut masks. Uses no labels.

python -m scripts.find_objects scratch/paste_s0/final.pth      # first: TokenCut masks of the training photos
python -m scripts.learn_objects scratch/paste_s0/final.pth
TokenCut looks at one photo at a time and follows whatever is strongest in it. A classifier fitted on the masks of all
Imagenette training photos keeps what objects have in common. The idea is from FOUND (arXiv 2212.07834, one 1x1
convolution trained from coarse masks of self-supervised features) and SelfMask (arXiv 2203.12614). Here the network,
the masks and the classifier all come from the same 9,469 photos.
- The photos are cut at random, so that "in the middle" does not help the classifier.
- Photos whose mask covers much of the edge are left out (rule in PhotosWithObjects).
- Round 1 learns from TokenCut's masks, each later round from the predictions of the round before.
Scores on the Oxford-IIIT Pet practice photos, as in scripts/probe_boxes.py, which does the same with correct masks.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from src.data import TO_TENSOR, OxfordPet, PhotosWithObjects
from src.dino import Crops
from src.models import PATCH, load_encoder
from src.tokencut import patches_to_box
from scripts.evaluate import box_iou
from scripts.probe_boxes import features, fit, largest_group
from scripts.test_position import FIXED

KINDS = ["keys", "blocks"]
CUT = T.Compose([T.RandomResizedCrop(224, scale=(0.25, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                 T.RandomHorizontalFlip(), TO_TENSOR])


def cut(photo, object_mask):
    return Crops.with_mask(CUT, photo, object_mask)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    for source in args.encoders:
        torch.manual_seed(0)
        name = source if source == "official" else Path(source).parent.name
        vit = load_encoder(source).cuda()
        train = PhotosWithObjects(f"data/results/objects/{name}_train.npz", cut)
        kept = [i for i, mask in enumerate(train.masks) if not mask.all()]  # all ones: failed the edge rule
        x, masks = {kind: [] for kind in KINDS}, []
        for image, _ in DataLoader(Subset(train, kept), batch_size=None, num_workers=4):
            found, h, w = features(vit, image[:3])
            few = torch.randperm(h * w)[:64]
            masks.append(F.avg_pool2d(image[3:], PATCH).flatten()[few] > 0.5)
            for kind in KINDS:
                x[kind].append(found[kind][few.cuda()])
        x = {kind: torch.cat(rows) for kind, rows in x.items()}
        masks = torch.cat(masks).float().cuda()
        print(name, "training photos", len(kept), "object share of patches", round(masks.mean().item(), 3), flush=True)

        find = {}
        for kind in KINDS:
            target = masks
            for r in range(1, args.rounds + 1):
                find[f"{kind}_round{r}"] = fit(x[kind], target)
                target = (find[f"{kind}_round{r}"](x[kind]) > 0).float()

        rows, boxes = [], {key: [] for key in find}
        for photo, _, answer, _ in DataLoader(OxfordPet("trainval"), batch_size=None, num_workers=4):
            height, width = photo.shape[1:]
            size = torch.tensor([width, height, width, height])
            found, h, w = features(vit, photo)
            row = [box_iou(FIXED * size, answer[None]).item(), ((answer[2:] - answer[:2]) / size[:2]).prod().item()]
            for key, score in find.items():
                box = patches_to_box(largest_group(score(found[key.split("_")[0]]), h, w), height, width)
                row += [box_iou(box, answer[None]).item(), ((box[2:] - box[:2]) / size[:2]).prod().item()]
                boxes[key].append(box.tolist())
            rows.append(row)
        fixed, right, *rest = torch.tensor(rows).T
        scores = {key: {"corloc": 100 * (iou >= 0.5).float().mean().item(),
                        "corloc_hard": 100 * (iou[fixed < 0.5] >= 0.5).float().mean().item(),
                        "size_correlation": torch.corrcoef(torch.stack([area, right]))[0, 1].item(),
                        "median_box": area.median().item()}
                  for key, iou, area in zip(find, rest[::2], rest[1::2])}
        print(name, json.dumps(scores, indent=1), flush=True)
        out = Path("data/results/learned") / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"training_photos": len(kept), "scores": scores, "boxes": boxes}))


if __name__ == "__main__":
    main()
