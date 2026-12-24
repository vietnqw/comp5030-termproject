"""Check on the practice photos: does snapping the masks to the colour edges of the photo give better boxes? No training.

python -m scripts.refine_boxes scratch/paste_s0/final.pth
Uses the bilateral solver (Barron and Poole, arXiv 1511.03296) with the values of TokenCut's public code, not tuned.
TokenCut (arXiv 2202.11539) and FOUND (arXiv 2212.07834) use it for masks; neither reports what it does to boxes.
- tokencut, learned: without labels, see scripts/learn_objects.py. correct: fitted with the correct masks, a diagnostic.
- shrunk: control, every box made smaller around its centre by the same factor, so that the median area is that of the
  refined boxes. If this does as well, the solver only makes boxes smaller and does not find the animal's edge.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # the 8 workers below would fight for the CPUs; must come before numpy

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_fill_holes, label
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from torch.utils.data import DataLoader

from src.data import OxfordPet
from src.models import load_encoder
from src.tokencut import patches_to_box, patches_to_pixels
from scripts.combine_readouts import fit_correct
from scripts.evaluate import box_iou
from scripts.learn_objects import find, learn
from scripts.probe_boxes import features, largest_group
from scripts.test_position import FIXED


def solve(photo, mask):
    """photo: [H, W, 3] uint8. mask: [H, W] bool. Returns the mask made smooth where the colour is alike, [H, W]."""
    height, width = mask.shape
    y, x = np.mgrid[:height, :width]
    colour = np.asarray(Image.fromarray(photo).convert("YCbCr")).astype(float)
    # Pixels that are close (24 pixels) and alike (4 of 255 in each colour channel) share one cell.
    cells = np.stack([x // 24, y // 24, *(colour // 4).transpose(2, 0, 1)], -1).reshape(-1, 5).astype(np.int64)
    base = 1000 ** np.arange(5)
    codes, cell = np.unique((cells + 1) @ base, return_inverse=True)
    n = len(codes)
    cell = cell.reshape(-1)
    blur = 10 * diags(np.ones(n))
    for step in base:  # connect each cell with its neighbours along each of the 5 axes
        near = np.searchsorted(codes, codes + step).clip(max=n - 1)
        here = np.flatnonzero(codes[near] == codes + step)
        side = coo_matrix((np.ones(len(here)), (here, near[here])), (n, n))
        blur = blur + side + side.T
    size = np.bincount(cell, minlength=n).astype(float)
    scale = np.ones(n)
    for _ in range(10):  # make the blur keep the mean
        scale = np.sqrt(scale * size / (blur @ scale))
    smooth = diags(scale * (blur @ scale)) - diags(scale) @ blur @ diags(scale)
    trust = 0.999
    system = (256 * smooth + diags(trust * size)).tocsr()
    wanted = trust * np.bincount(cell, weights=mask.reshape(-1).astype(float), minlength=n)
    solved, _ = cg(system, wanted, x0=wanted / (trust * size), rtol=1e-5, maxiter=25,
                   M=diags(1 / system.diagonal().clip(1e-5)))
    return solved[cell].reshape(height, width)


def refined_box(photo_and_mask):
    """The box around the largest connected part of the refined mask, or of the mask itself if nothing is left."""
    photo, mask = photo_and_mask
    parts, count = label(binary_fill_holes(solve(photo, mask) > 0.5))
    if count:
        mask = parts == np.bincount(parts.reshape(-1))[1:].argmax() + 1
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def shrink_like(boxes, target):
    """Shrinks all boxes around their centres by one factor, so that their median area becomes that of target."""
    def area(b):
        return (b[:, 2:] - b[:, :2]).prod(1)
    factor = (area(target).median() / area(boxes).median()).sqrt()
    centre, half = (boxes[:, :2] + boxes[:, 2:]) / 2, (boxes[:, 2:] - boxes[:, :2]) / 2
    return torch.cat([centre - half * factor, centre + half * factor], 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    args = parser.parse_args()
    photos = DataLoader(OxfordPet("trainval"), batch_size=None, num_workers=4)
    half = torch.randperm(len(photos), generator=torch.Generator().manual_seed(0)) % 2
    std, mean = torch.tensor([0.229, 0.224, 0.225]), torch.tensor([0.485, 0.456, 0.406])
    for source in args.encoders:
        torch.manual_seed(0)
        name = source if source == "official" else Path(source).parent.name
        vit = load_encoder(source).cuda()
        learned = {"learned": learn(vit, f"data/results/objects/{name}_train.npz")[0]["learned"]}
        correct = fit_correct(vit, photos, half)
        boxes, work, answers, fixed = {}, {}, [], []
        for i, (photo, _, answer, _) in enumerate(photos):
            height, width = photo.shape[1:]
            found = find(vit, photo, learned)
            x, h, w = features(vit, photo)
            found["correct"] = largest_group(correct[half[i]](x["keys"]), h, w)
            pixels = ((photo.permute(1, 2, 0) * std + mean) * 255).round().clamp(0, 255).byte().numpy()
            for kind in ("tokencut", "learned", "correct"):
                boxes.setdefault(kind, []).append(patches_to_box(found[kind], height, width))
                work.setdefault(kind, []).append((pixels, patches_to_pixels(found[kind], height, width).numpy()))
            answers.append(answer)
            fixed.append(box_iou(FIXED * torch.tensor([width, height, width, height]), answer[None]).item())
        hard = torch.tensor(fixed) < 0.5
        scores = {}
        with Pool(8) as pool:
            for kind in work:
                usual = torch.stack(boxes[kind]).float()
                refined = torch.tensor(pool.map(refined_box, work[kind], chunksize=16)).float()
                for way, found in (("usual", usual), ("refined", refined), ("shrunk", shrink_like(usual, refined))):
                    iou = torch.tensor([box_iou(b, a[None].float()).item() for b, a in zip(found, answers)])
                    scores[f"{kind} {way}"] = row = {
                        "corloc": 100 * (iou >= 0.5).float().mean().item(),
                        "corloc_hard": 100 * (iou[hard] >= 0.5).float().mean().item(),
                        "corloc_70": 100 * (iou >= 0.7).float().mean().item(), "ious": iou.tolist()}
                    print(name, kind, way, {k: round(v, 1) for k, v in row.items() if k != "ious"}, flush=True)
        out = Path("data/results/refined") / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"encoder": source, "seed": 0, "gpu": torch.cuda.get_device_name(), "scores": scores}))


if __name__ == "__main__":
    main()
