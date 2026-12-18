"""Train the supervised network: the same photos and architecture as our DINO, but with category names.

python -m scripts.train_supervised --seed 0 --epochs 1700 --out scratch/supervised_s0
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms as T

from src.data import CENTER_CROP, TO_TENSOR, imagenette
from src.dino import cosine
from src.models import build_vit

# Common settings for training a ViT with labels (DeiT, Touvron et al., 2021), with simpler photo changes.
BATCH = 128
LR = 0.0005 * BATCH / 256
WARMUP_EPOCHS = 10
TRAIN_CROP = T.Compose([T.RandomResizedCrop(224, interpolation=T.InterpolationMode.BICUBIC), T.RandomHorizontalFlip(),
                        T.TrivialAugmentWide(), TO_TENSOR])


@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    right = sum((model(photos.cuda()).argmax(1).cpu() == labels).sum().item() for photos, labels in loader)
    model.train()
    return 100 * right / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, required=True, help="choose it to match DINO's GPU time")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True)  # fails if the folder exists, so a run is never overwritten

    loader = DataLoader(imagenette("train", TRAIN_CROP), BATCH, shuffle=True, drop_last=True, num_workers=10,
                        persistent_workers=True, pin_memory=True)
    val_loader = DataLoader(imagenette("val", CENTER_CROP), BATCH, num_workers=10)
    vit = build_vit(drop_path_rate=0.1)
    model = nn.Sequential(vit, nn.Linear(384, 10)).cuda()
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0}])

    def log(**values):
        print(json.dumps(values), flush=True)
        with open(args.out / "log.jsonl", "a") as f:
            f.write(json.dumps(values) + "\n")

    log(seed=args.seed, epochs=args.epochs, batch=BATCH, gpu=torch.cuda.get_device_name())
    start, total, warmup = time.time(), args.epochs * len(loader), WARMUP_EPOCHS * len(loader)
    for epoch in range(args.epochs):
        loss_sum = torch.zeros((), device="cuda")
        for i, (photos, labels) in enumerate(loader):
            step = epoch * len(loader) + i
            lr = LR * step / (warmup - 1) if step < warmup else cosine(LR, 1e-6, (step - warmup) / (total - warmup))
            for group in optimizer.param_groups:
                group["lr"] = lr
            with torch.autocast("cuda", torch.bfloat16):
                loss = loss_fn(model(photos.cuda(non_blocking=True)), labels.cuda(non_blocking=True))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach()
        values = {"epoch": epoch + 1, "loss": loss_sum.item() / len(loader), "minutes": (time.time() - start) / 60}
        if (epoch + 1) % 20 == 0 or epoch + 1 == args.epochs:
            values["val_accuracy"] = accuracy(model, val_loader)
        log(**values)
    torch.save(vit.state_dict(), args.out / "final.pth")


if __name__ == "__main__":
    main()
