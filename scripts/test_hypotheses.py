"""Offline tests of why our DINO does not localize, on the Oxford-IIIT Pet practice photos, last block only.

python -m scripts.test_hypotheses scratch/dino_s0/final.pth --name dino_s0
- nuisance_removed: TokenCut CorLoc after taking out of each photo's keys the part that a least-squares fit on the
  patches' brightness, row (top-bottom), column (left-right, a control) or brightness and row explains. Uses no labels.
- object_margin: in each photo, the variance of the keys that the animal/background split explains, divided by the
  largest variance in one direction left inside the two groups (median over photos). TokenCut follows the largest.
- query_span: TokenCut CorLoc with the keys kept only along the directions the class token's queries use.
- cls_animal_minus_background: cosine of each photo's class token with that of its animal alone, minus with that of
  its background alone (the rest grey). Above 0: the photo's description rests more on the animal.
- CorLoc for cats and for dogs, CorLoc on upside-down photos, and how much TokenCut's split changes under the
  training's color jitter (absolute correlation of the split before and after).
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from src.data import ANIMAL, BACKGROUND, OxfordPet
from src.models import PATCH, load_encoder
from src.tokencut import patches_to_box, patches_to_pixels, split_vector, tokencut
from scripts.evaluate import box_iou, mask_iou

MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]


@torch.no_grad()
def last_block(vit, image):
    """image: [1, 3, H, W]. Returns the class token [384], the class token's query [384] and the patch keys
    [h*w, 384] of the last block, heads side by side as in src/models.encode."""
    saved = {}
    hook = vit.blocks[-1].attn.qkv.register_forward_hook(lambda m, a, out: saved.update(qkv=out))
    try:
        cls = vit(image)
    finally:
        hook.remove()
    q, k, _ = saved["qkv"][0].float().reshape(saved["qkv"].shape[1], 3, -1).unbind(1)
    return cls[0].float(), q[0], k[1:]


def remove_fit(keys, patterns):
    """keys: [n, dim], patterns: [n, p]. Returns the length-1 keys minus the part a linear fit on the patterns
    explains (the mean is kept)."""
    x = F.normalize(keys.double(), dim=-1)
    z = patterns.double() - patterns.double().mean(0)
    return x - z @ torch.linalg.lstsq(z, x - x.mean(0)).solution


def object_margin(keys, animal):
    """keys: [n, dim], animal: [n] bool. The variance that the animal/background split explains, divided by the
    largest variance in one direction of what is left inside the two groups."""
    x = F.normalize(keys.double(), dim=-1)
    means = torch.where(animal[:, None], x[animal].mean(0), x[~animal].mean(0))
    share = animal.double().mean()
    between = share * (1 - share) * (x[animal].mean(0) - x[~animal].mean(0)).square().sum()
    return (between / (torch.linalg.svdvals(x - means)[0].square() / len(x))).item()


def jitter(photo):
    """The training's color jitter, on a normalized photo."""
    plain = (photo * STD + MEAN).clamp(0, 1)
    return (T.ColorJitter(0.4, 0.4, 0.2, 0.1)(plain) - MEAN) / STD


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder")
    parser.add_argument("--name", required=True)
    parser.add_argument("--n", type=int, default=1000, help="first n practice photos")
    parser.add_argument("--max-side", type=int, default=480)
    parser.add_argument("--seed", type=int, default=0, help="only for the random encoder")
    args = parser.parse_args()
    torch.manual_seed(0)
    vit = load_encoder(args.encoder, args.seed).cuda()
    photos = Subset(OxfordPet("trainval"), range(args.n))

    def prepared(photo, mask):
        scale = min(1, args.max_side / max(photo.shape[1:]))
        if scale < 1:
            size = [round(s * scale) for s in photo.shape[1:]]
            photo = F.interpolate(photo[None], size, mode="bicubic", antialias=True)[0]
            mask = F.interpolate(mask[None, None].float(), size, mode="nearest")[0, 0].long()
        return photo, mask

    def hit(keys, h, w, height, width, mask):
        ys, xs = (mask == ANIMAL).nonzero(as_tuple=True)
        answer = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]])
        return box_iou(patches_to_box(tokencut(keys, h, w), height, width), answer).item() >= 0.5

    # First pass: the directions the class token's queries use in each head (95% of their energy, over all photos).
    queries = []
    for photo, mask, _, _ in DataLoader(photos, batch_size=None, num_workers=8):
        photo, _ = prepared(photo, mask)
        queries.append(last_block(vit, F.pad(photo, (0, -photo.shape[2] % PATCH, 0, -photo.shape[1] % PATCH))[None].cuda())[1])
    queries = torch.stack(queries)
    heads = vit.blocks[-1].attn.num_heads
    bases, ranks = [], []
    for q in queries.reshape(len(queries), heads, -1).unbind(1):
        _, s, vh = torch.linalg.svd(q, full_matrices=False)
        r = int((s.square().cumsum(0) / s.square().sum() < 0.95).sum()) + 1
        bases.append(vh[:r].T @ vh[:r])
        ranks.append(r)
    span = torch.block_diag(*bases)

    removed = {"brightness": [], "row": [], "column": [], "brightness_and_row": []}
    hits, cats, flipped, in_span, margins, leans, stable, cut_masks = [], [], [], [], [], [], [], []
    for photo, mask, _, is_cat in DataLoader(photos, batch_size=None, num_workers=8):
        photo, mask = prepared(photo, mask)
        height, width = photo.shape[1:]
        pad = (0, -width % PATCH, 0, -height % PATCH)
        padded = F.pad(photo, pad)
        h, w = padded.shape[1] // PATCH, padded.shape[2] // PATCH
        _, _, keys = last_block(vit, padded[None].cuda())
        hits.append(hit(keys, h, w, height, width, mask))
        # TokenCut's object patches as a mask, as the TokenCut paper does for segmentation.
        cut_masks.append(mask_iou(patches_to_pixels(tokencut(keys, h, w), height, width), mask))
        cats.append(bool(is_cat))

        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        brightness = F.avg_pool2d(F.pad(photo.mean(0), pad)[None], PATCH)[0]
        patterns = {"brightness": brightness, "row": ys.float(), "column": xs.float()}
        for name in removed:
            z = torch.stack([patterns[p].flatten() for p in name.split("_and_")], 1).cuda()
            removed[name].append(hit(remove_fit(keys, z), h, w, height, width, mask))
        in_span.append(hit(keys @ span.cuda(), h, w, height, width, mask))

        animal = F.avg_pool2d(F.pad((mask == ANIMAL).float(), pad)[None], PATCH)[0].flatten() > 0.5
        if 2 <= animal.sum() <= len(animal) - 2:
            margins.append(object_margin(keys, animal.cuda()))

        _, _, flip_keys = last_block(vit, F.pad(photo.flip(1), pad)[None].cuda())
        flipped.append(hit(flip_keys, h, w, height, width, mask.flip(0)))

        _, _, jitter_keys = last_block(vit, F.pad(jitter(photo), pad)[None].cuda())
        pair = torch.stack([split_vector(keys), split_vector(jitter_keys)]).float()
        stable.append(torch.corrcoef(pair)[0, 1].abs().nan_to_num().item())

        square = F.interpolate(photo[None], (224, 224), mode="bicubic", antialias=True)[0]
        on_animal = F.interpolate((mask != BACKGROUND).float()[None, None], (224, 224), mode="nearest")[0]
        whole, alone, rest = (last_block(vit, x[None].cuda())[0]
                              for x in [square, square * on_animal, square * (1 - on_animal)])
        leans.append((F.cosine_similarity(whole, alone, 0) - F.cosine_similarity(whole, rest, 0)).item())

    def corloc(rows, keep=None):
        rows = rows if keep is None else [r for r, k in zip(rows, keep) if k]
        return 100 * sum(rows) / len(rows) if rows else float("nan")

    margins, leans = torch.tensor(margins), torch.tensor(leans)
    scores = {"encoder": args.encoder, "photos": len(photos), "max_side": args.max_side,
              "corloc": corloc(hits),
              "nuisance_removed": {name: corloc(rows) for name, rows in removed.items()},
              "query_span": {"corloc": corloc(in_span), "ranks": ranks},
              "object_margin": {"median": margins.median().item(), "share_above_1": (margins > 1).float().mean().item()},
              "cls_animal_minus_background": {"mean": leans.mean().item(), "share_above_0": (leans > 0).float().mean().item()},
              "corloc_cats": corloc(hits, cats), "corloc_dogs": corloc(hits, [not c for c in cats]),
              "corloc_upside_down": corloc(flipped), "split_stability_under_jitter": sum(stable) / len(stable),
              "tokencut_mask_iou": 100 * sum(cut_masks) / len(cut_masks)}
    print(args.name, json.dumps(scores))
    out = Path("data/results/hypotheses") / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
