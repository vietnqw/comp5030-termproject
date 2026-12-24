"""Diagnostic, uses the correct masks: is the animal in the features, but hidden from a linear classifier?

python -m scripts.probe_context scratch/paste_s0/final.pth random official
scripts/probe_boxes.py judges each patch alone. Here a small convolutional network also sees the patches around it. Both are
fitted on the last block's keys of one half of the Oxford-IIIT Pet practice photos and scored on the other half, then the
halves are swapped. The small network could learn to find animals by itself, so "random" (untrained features) is needed
as a control. Never a result of our method.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import ANIMAL, OxfordPet
from src.models import PATCH, load_encoder
from src.tokencut import patches_to_box
from scripts.combine_readouts import pad
from scripts.evaluate import box_iou
from scripts.probe_boxes import features, largest_group
from scripts.test_position import FIXED

EPOCHS, BATCH = 10, 16


class Reader(nn.Module):
    """Scores each patch: alone, as a linear classifier, or with up to 7 patches around it in each direction."""

    def __init__(self, context, dim=384, width=128):
        super().__init__()
        self.context = context
        if context:
            self.first = nn.Conv2d(dim, width, 1)
            self.around = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in (1, 2, 4))
        self.last = nn.Conv2d(width if context else dim, 1, 1)

    def forward(self, x):
        """x: [1, dim, h, w]. Returns [h, w], above 0 for animal."""
        if self.context:
            x = self.first(x)
            for layer in self.around:
                x = x + layer(F.gelu(x))
            x = F.gelu(x)
        return self.last(x)[0, 0]


def train(model, keys, masks, chosen):
    """keys: list of [1, dim, h, w]; masks: list of [h, w] from 0 to 1; chosen: the photos to learn from."""
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3)
    steps = EPOCHS * len(chosen) // BATCH + 1
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    order = torch.cat([chosen[torch.randperm(len(chosen))] for _ in range(EPOCHS)]).tolist()
    for start in range(0, len(order), BATCH):
        optimizer.zero_grad()
        for i in order[start:start + BATCH]:  # the photos differ in size
            (F.binary_cross_entropy_with_logits(model(keys[i].float()), masks[i]) / BATCH).backward()
        optimizer.step()
        schedule.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoders", nargs="+")
    args = parser.parse_args()
    photos = DataLoader(OxfordPet("trainval"), batch_size=None, num_workers=4)
    half = torch.randperm(len(photos), generator=torch.Generator().manual_seed(0)) % 2
    for source in args.encoders:
        torch.manual_seed(0)
        name = source if source in ("official", "random") else Path(source).parent.name
        vit = load_encoder(source).cuda()
        keys, masks, sizes, answers = [], [], [], []
        for photo, mask, answer, _ in photos:
            x, h, w = features(vit, photo)
            keys.append(x["keys"].T.reshape(1, -1, h, w).half())
            masks.append((F.avg_pool2d(pad((mask == ANIMAL).float()[None]), PATCH)[0] > 0.5).float().cuda())
            sizes.append(photo.shape[1:])
            answers.append(answer)
        # The same scale for all networks. Uses no labels.
        some = torch.cat([k.float().flatten(2)[0, :, ::16] for k in keys], 1)
        mean, std = some.mean(1)[None, :, None, None], some.std(1)[None, :, None, None] + 1e-6
        keys = [((k.float() - mean) / std).half() for k in keys]

        fixed = torch.tensor([box_iou(FIXED * torch.tensor([w, h, w, h]), a[None]).item()
                              for (h, w), a in zip(sizes, answers)])
        scores = {}
        for kind in ("linear", "context"):
            iou = torch.zeros(len(keys))
            for side in (0, 1):
                model = train(Reader(kind == "context").cuda(), keys, masks, (half != side).nonzero()[:, 0])
                for i in (half == side).nonzero()[:, 0].tolist():
                    with torch.no_grad():
                        found = model(keys[i].float())
                    box = patches_to_box(largest_group(found.flatten(), *found.shape), *sizes[i])
                    iou[i] = box_iou(box, answers[i][None]).item()
            scores[kind] = {"corloc": 100 * (iou >= 0.5).float().mean().item(),
                            "corloc_hard": 100 * (iou[fixed < 0.5] >= 0.5).float().mean().item(),
                            "corloc_70": 100 * (iou >= 0.7).float().mean().item()}
        print(name, json.dumps(scores), flush=True)
        out = Path("data/results/context") / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"encoder": source, "seed": 0, "gpu": torch.cuda.get_device_name(), "scores": scores}))


if __name__ == "__main__":
    main()
