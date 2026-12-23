"""Train the network further to find objects, on masks it found itself. Uses no labels.

python -m scripts.find_objects scratch/paste_s0/final.pth      # first: TokenCut masks of the training photos
python -m scripts.train_objects scratch/paste_s0/final.pth --out scratch/objects_s0
1. The linear classifier of scripts/learn_objects.py, learned from TokenCut's masks, gives a mask for each Imagenette
   training photo. Photos whose mask covers much of the edge are left out (rule in PhotosWithObjects).
2. The network, starting from its DINO weights, and a new linear layer learn to predict these masks patch by patch. The
   photos are cut at random and changed in color, so the network cannot simply repeat the classifier.
3. Half of the photos are shrunk to 40-75% and pasted on another photo, together with their masks (as our change P1).
   This shows it small objects with known masks.
With --rounds 2, the trained network makes new masks and the DINO weights are trained again on these.
Training on one's own masks is known from SelfMask (arXiv 2203.12614) and CutLER (arXiv 2301.11320, which also pastes
objects); here all of it starts from the same 9,469 photos.
Ablations: --freeze trains only the linear layer; --paste-share 0 leaves out step 3.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from src.data import TO_TENSOR, PhotosWithObjects, imagenette
from src.dino import Crops, blur, cosine, paste_on_others
from src.models import PATCH, load_encoder
from scripts.learn_objects import evaluate, learn
from scripts.probe_boxes import features, largest_group

CUT = T.Compose([T.RandomResizedCrop(224, scale=(0.25, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                 T.RandomHorizontalFlip(), T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8), T.RandomGrayscale(0.2),
                 T.RandomApply([T.Lambda(blur)], p=0.5), TO_TENSOR])
BATCH, WARMUP = 64, 100  # WARMUP in steps


def cut(photo, object_mask):
    return Crops.with_mask(CUT, photo, object_mask)


def save_masks(vit, kind, score, path):
    """Writes the mask of each training photo to path, as scripts/find_objects.py does."""
    masks = []
    for photo, _ in DataLoader(imagenette("train", TO_TENSOR), batch_size=None, num_workers=8):
        x, h, w = features(vit, photo)
        masks.append(largest_group(score(x[kind]), h, w).numpy())
    np.savez_compressed(path, *masks)


def train(source, masks_path, args, log):
    """Returns the trained network and its linear layer."""
    data = PhotosWithObjects(masks_path, cut)
    kept = [i for i, mask in enumerate(data.masks) if not mask.all()]  # all ones: failed the edge rule
    loader = DataLoader(Subset(data, kept), BATCH, shuffle=True, drop_last=True, num_workers=8, persistent_workers=True,
                        pin_memory=True)
    vit = load_encoder(source).cuda()
    head = torch.nn.Linear(384, 1).cuda()
    groups = [{"params": head.parameters(), "lr": 1e-3}]
    if not args.freeze:
        groups.append({"params": vit.parameters(), "lr": args.lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.05)
    peaks = [group["lr"] for group in groups]
    step, total = 0, args.epochs * len(loader)
    for epoch in range(args.epochs):
        losses = []
        for images, _ in loader:
            for group, peak in zip(optimizer.param_groups, peaks):
                group["lr"] = min(1, (step + 1) / WARMUP) * cosine(peak, 0, step / total)
            images = images.cuda(non_blocking=True)
            # The mask is the fourth channel, so it is shrunk and pasted exactly like its photo.
            images, _ = paste_on_others(images, torch.rand(len(images), device="cuda") < args.paste_share)
            target = (F.avg_pool2d(images[:, 3:], PATCH).flatten(1) > 0.5).float()
            with torch.autocast("cuda", torch.bfloat16):
                scores = head(vit.forward_features(images[:, :3])[:, 1:])[..., 0]
            loss = F.binary_cross_entropy_with_logits(scores.float(), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            step += 1
        log(epoch=epoch + 1, loss=sum(losses) / len(losses), photos=len(kept))
    return vit.eval(), head.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5, help="of the network; the linear layer has 1e-3")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--paste-share", type=float, default=0.5)
    args = parser.parse_args()
    args.out.mkdir(parents=True)  # fails if the folder exists, so a run is never overwritten
    torch.manual_seed(args.seed)
    start = time.time()

    def log(**values):
        values["minutes"] = (time.time() - start) / 60
        print(json.dumps(values), flush=True)
        with open(args.out / "log.jsonl", "a") as f:
            f.write(json.dumps(values) + "\n")

    log(**{key: str(value) for key, value in vars(args).items()}, gpu=torch.cuda.get_device_name())
    name = args.encoder if args.encoder == "official" else Path(args.encoder).parent.name
    vit = load_encoder(args.encoder).cuda()
    classifiers, _ = learn(vit, f"data/results/objects/{name}_train.npz")
    kind, score = classifiers["learned"]
    for r in range(1, args.rounds + 1):
        save_masks(vit, kind, score, args.out / f"masks_round{r}.npz")
        vit, head = train(args.encoder, args.out / f"masks_round{r}.npz", args, log)
        torch.save({"vit": vit.state_dict(), "head": head.state_dict()}, args.out / f"round{r}.pth")
        # "blocks" ends with the output of the last block, which the linear layer reads.
        kind, score = "blocks", lambda x, head=head: head(x[:, -384:])[:, 0].detach()
        scores, rows = evaluate(vit, {"learned": (kind, score)}, "trainval")
        log(round=r, scores=scores["learned"])
        out = Path("data/results/trained_objects/trainval") / f"{args.out.name}_round{r}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"encoder": args.encoder, "seed": args.seed, "scores": scores, "rows": rows}))


if __name__ == "__main__":
    main()
