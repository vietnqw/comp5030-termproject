"""Diagnostic, uses the correct masks: could a better way of reading the features find the animal, or are they too weak?

python -m scripts.probe_boxes scratch/dino_s0/final.pth scratch/paste_s0/final.pth random official
Fits a linear classifier (animal or background) on the patches of one half of the Oxford-IIIT Pet practice photos, draws
boxes around the largest connected group of animal patches in the other half, then swaps the halves. Features: the last
block's keys (as TokenCut), the output of blocks 6, 9 and 12 together, and only the patch's position, as a baseline.
Never a result of our method: it only tells what to work on. "Hard" photos: see scripts/test_position.py.
"""
import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from scipy.ndimage import label
from torch.utils.data import DataLoader

from src.data import ANIMAL, OxfordPet
from src.models import PATCH, encode, load_encoder
from src.tokencut import patches_to_box
from scripts.evaluate import box_iou
from scripts.test_position import FIXED


@torch.no_grad()
def features(vit, photo):
    """Returns {name: [h*w, dim]} and h, w."""
    padded = F.pad(photo, (0, -photo.shape[2] % PATCH, 0, -photo.shape[1] % PATCH))[None].cuda()
    _, keys, attn = encode(vit, padded)
    h, w = attn.shape[-2:]
    tokens = torch.cat(vit.get_intermediate_layers(padded, n=[5, 8, 11], norm=True), -1)[0].float()
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    position = torch.stack([x, y, x * x, y * y, x * y], -1).reshape(-1, 5).cuda()
    return {"keys": keys[0], "blocks": tokens, "position": position}, h, w


def largest_group(score, h, w):
    """score: [h*w], above 0 for animal. Returns the largest connected group, [h, w] bool."""
    chosen = score > 0
    if not chosen.any():
        chosen = score == score.max()
    parts, _ = label(chosen.reshape(h, w).cpu().numpy())
    parts = torch.from_numpy(parts)
    return parts == parts[parts > 0].mode().values


def classify(mean, std, linear, x):
    return linear((x - mean) / std)[:, 0].detach()


def fit(x, y):
    """Logistic regression. Returns a function from features to scores."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    linear = torch.nn.Linear(x.shape[1], 1).cuda()
    optimizer = torch.optim.LBFGS(linear.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(linear((x - mean) / std)[:, 0], y) + 1e-3 * linear.weight.square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    return partial(classify, mean, std, linear)  # a lambda could not be saved to a file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    args = parser.parse_args()
    for source in args.encoders:
        torch.manual_seed(0)
        name = source if source in ("official", "random") else Path(source).parent.name
        vit = load_encoder(source).cuda()
        photos = DataLoader(OxfordPet("trainval"), batch_size=None, num_workers=4)
        half = torch.randperm(len(photos), generator=torch.Generator().manual_seed(0)) % 2
        picked, labels, rows = {"keys": [], "blocks": [], "position": []}, [], []
        for photo, mask, _, _ in photos:
            x, h, w = features(vit, photo)
            animal = F.pad((mask == ANIMAL).float(), (0, -photo.shape[2] % PATCH, 0, -photo.shape[1] % PATCH))
            animal = F.avg_pool2d(animal[None], PATCH).flatten()
            few = torch.randperm(h * w)[:32]
            labels.append(animal[few] > 0.5)
            for kind in picked:
                picked[kind].append(x[kind][few.cuda()])
        owner = half.repeat_interleave(torch.tensor([len(y) for y in labels])).cuda()
        y = torch.cat(labels).float().cuda()
        probes = {}
        for kind, x in picked.items():
            x = torch.cat(x)
            probes[kind] = [fit(x[owner != side], y[owner != side]) for side in (0, 1)]  # fit on the other half

        for i, (photo, _, answer, _) in enumerate(photos):
            height, width = photo.shape[1:]
            x, h, w = features(vit, photo)
            size = torch.tensor([width, height, width, height])
            row = [box_iou(FIXED * size, answer[None]).item()]
            for kind in probes:
                patches = largest_group(probes[kind][half[i]](x[kind]), h, w)
                row.append(box_iou(patches_to_box(patches, height, width), answer[None]).item())
            rows.append(row)
        fixed, *ious = torch.tensor(rows).T
        scores = {kind: {"corloc": 100 * (iou >= 0.5).float().mean().item(),
                         "corloc_hard": 100 * (iou[fixed < 0.5] >= 0.5).float().mean().item()}
                  for kind, iou in zip(probes, ious)}
        print(name, json.dumps(scores), flush=True)
        out = Path("data/results/probe") / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(scores))


if __name__ == "__main__":
    main()
