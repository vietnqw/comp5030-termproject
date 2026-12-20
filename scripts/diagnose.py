"""Why does a network fail to localize? Scores on the Oxford-IIIT Pet practice photos, layer by layer.

python -m scripts.diagnose scratch/dino_s0/final.pth --name dino_s0
For each block: TokenCut CorLoc with that block's keys, attention-mask IoU, how much of the class token's
attention falls on the animal, and how well a linear classifier tells animal from background patches by their keys
(fit on the first half of the photos, scored on the second). For the last block: is the attention the same for every
photo (a position bias), does one patch take most of it (an artifact token), how many patch pairs TokenCut links,
how large its boxes are compared with the correct boxes, and what TokenCut's split follows: its correlation with
where the animal is, with the brightness of each patch and with its position; and how much of the last block's keys
is the same for every photo at a given position (photos squeezed to 224 x 224).
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data import ANIMAL, OxfordPet
from src.models import PATCH, load_encoder
from src.tokencut import attention_mask, patches_to_box, patches_to_pixels, split_vector, tokencut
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


def probe_auc(keys, labels, n_fit):
    """Fit logistic regression on the first n_fit rows, return the AUC on the rest (1 = perfect, 0.5 = chance)."""
    mean, std = keys[:n_fit].mean(0), keys[:n_fit].std(0) + 1e-6
    x = ((keys - mean) / std).cuda()
    y = labels.float().cuda()
    linear = torch.nn.Linear(x.shape[1], 1).cuda()
    optimizer = torch.optim.LBFGS(linear.parameters(), max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(linear(x[:n_fit])[:, 0], y[:n_fit]) + 1e-3 * linear.weight.square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    with torch.no_grad():
        score = linear(x[n_fit:])[:, 0]
    # AUC: the chance that a random animal patch scores higher than a random background patch.
    ranks = score.argsort().argsort().float() + 1
    positive = y[n_fit:].bool()
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return ((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()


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
    fixed_maps, top_patch, linked, box_area, follows, square_keys = [], [], [], [], [], []
    probe_keys, probe_labels, probe_rows = [[] for _ in range(n_blocks)], [], []
    for index, (photo, mask, _, _) in enumerate( DataLoader(photos, batch_size=None, num_workers=8)):
        scale = min(1, args.max_side / max(photo.shape[1:]))
        if scale < 1:
            size = [round(s * scale) for s in photo.shape[1:]]
            photo = F.interpolate(photo[None], size, mode="bicubic", antialias=True)[0]
            mask = F.interpolate(mask[None, None].float(), size, mode="nearest")[0, 0].long()
        height, width = photo.shape[1:]
        ys, xs = (mask == ANIMAL).nonzero(as_tuple=True)
        answer = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]])
        square = F.interpolate(photo[None], (224, 224), mode="bicubic", antialias=True)
        square_keys.append(encode_all(vit, square.cuda())[-1][0].cpu())
        padded = F.pad(photo, (0, -width % PATCH, 0, -height % PATCH))
        layers = encode_all(vit, padded[None].cuda())
        # Share of each patch that shows the animal, to measure where the attention goes.
        animal = F.pad((mask == ANIMAL).float(), (0, -width % PATCH, 0, -height % PATCH))
        animal_patches = F.avg_pool2d(animal[None], PATCH)[0]
        # For the probe: up to 64 random patches that are clearly animal or clearly background.
        sure = ((animal_patches > 0.75) | (animal_patches < 0.25)).flatten().nonzero()[:, 0]
        chosen = sure[torch.randperm(len(sure))[:64]]
        probe_labels.append(animal_patches.flatten()[chosen] > 0.5)
        probe_rows.append(torch.full((len(chosen),), index))
        for i, (keys, attn) in enumerate(layers):
            probe_keys[i].append(keys[chosen.cuda()].cpu())
            box = patches_to_box(tokencut(keys, *attn.shape[-2:]), height, width)
            hits[i] += box_iou(box, answer).item() >= 0.5
            mask_ious[i] += mask_iou(patches_to_pixels(attention_mask(attn).cpu(), height, width), mask)
            mean = attn.mean(0).cpu()
            # 1 means attention spreads like the animal's area; above 1 means it focuses on the animal.
            on_animal[i] += (mean * animal_patches).sum() / mean.sum() / animal_patches.mean()
        normed = F.normalize(layers[-1][0], dim=-1)
        linked.append(((normed @ normed.T) > 0.2).float().mean().item())
        h, w = animal_patches.shape
        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        brightness = F.avg_pool2d(F.pad(photo.mean(0), (0, -width % PATCH, 0, -height % PATCH))[None], PATCH)[0]
        patterns = torch.stack([animal_patches, brightness, xs.float(), ys.float()]).flatten(1)
        # Absolute correlation: the split's sign is arbitrary.
        follows.append(torch.corrcoef(torch.cat([split_vector(layers[-1][0]).float().cpu()[None], patterns]))[0, 1:]
                       .abs().nan_to_num())
        box_area.append(((box[2:] - box[:2]).prod() / (answer[0, 2:] - answer[0, :2]).prod()).item())
        last = layers[-1][1].mean(0)
        top_patch.append((last.max() / last.sum()).item())
        fixed_maps.append(F.interpolate(last[None, None], (14, 14), mode="bilinear")[0, 0].flatten().cpu())

    maps = torch.stack(fixed_maps)
    # Cosine similarity of each photo's map with the average map: near 1 if attention depends on position only.
    position_bias = F.cosine_similarity(maps, maps.mean(0, keepdim=True)).mean().item()
    keys = torch.stack(square_keys)  # [photos, 14 * 14, dim]
    # Mean cosine of two patches from the same photo (a patch with itself included: 1/196 of pairs) and from two
    # different photos. Same high, different low: each photo has one code. Both high: all photos have one code.
    means = F.normalize(keys.float(), dim=-1).mean(1)
    gram = means @ means.T
    same_photo = gram.diag().mean().item()
    other_photo = ((gram.sum() - gram.diag().sum()) / (len(gram) * (len(gram) - 1))).item()
    keys = keys - keys.mean((0, 1))
    total = keys.square().mean((0, 1)).sum()
    by_position = keys.mean(0).reshape(14, 14, -1)  # the part of each key that every photo shares at that position

    def share(part):
        return (part.square().mean() * part.shape[-1] / total).item()
    position_share = {"position": share(by_position), "row": share(by_position.mean(1)), "column": share(by_position.mean(0))}
    n = len(photos)
    labels, rows = torch.cat(probe_labels), torch.cat(probe_rows)
    n_fit = int((rows < n // 2).sum())  # photos in the first half fit the probe, the rest score it
    auc = [probe_auc(torch.cat(keys), labels, n_fit) for keys in probe_keys]
    scores = {"encoder": args.encoder, "photos": n, "max_side": args.max_side,
              "corloc": (100 * hits / n).tolist(), "mask_iou": (100 * mask_ious / n).tolist(),
              "attention_on_animal": (on_animal / n).tolist(),
              "probe_auc": auc, "position_bias": position_bias, "top_patch_share": sum(top_patch) / n,
              "split_follows": dict(zip(["animal", "brightness", "x", "y"], torch.stack(follows).mean(0).tolist())),
              "position_share": position_share, "linked_pairs": sum(linked) / n,
              "patch_cosine": {"same_photo": same_photo, "other_photo": other_photo},"box_area_ratio_median": torch.tensor(box_area).median().item()}
    print(args.name, json.dumps({k: [round(x, 2) for x in v] if isinstance(v, list) else v for k, v in scores.items()}))
    out = Path("data/results/diagnose") / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores))


if __name__ == "__main__":
    main()
