"""Supervised ViT baseline on Imagenette (E3): same architecture and epochs as DINO, trained with labels.

Example:
    python train_supervised.py --out scratch/runs/E3_supervised --epochs 200
Resumes automatically from <out>/checkpoint.pth if it exists.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dinosmall.data import NUM_CLASSES, classification_set, eval_transform, supervised_transform
from dinosmall.models import build_vit
from dinosmall.utils import append_jsonl, cosine_schedule, param_groups, save_checkpoint, set_seed


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="imagenette", choices=["imagenette", "fake"])
    p.add_argument("--data_root", default="data/datasets")
    p.add_argument("--imagenette_size", default="320px", choices=["full", "320px", "160px"])
    p.add_argument("--fake_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--arch", default="vit_small_patch16_224")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4, help="for batch 256; scaled linearly")
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--drop_path_rate", type=float, default=0.1)
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            preds = model(images.to(device)).argmax(1)
        correct += (preds.cpu() == torch.as_tensor(labels)).sum().item()
        total += len(preds)
    return correct / total


def main(argv=None):
    args = get_args(argv)
    set_seed(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    def loader(split, transform, shuffle):
        ds = classification_set(args.data, args.data_root, split, transform, args.imagenette_size, args.fake_size)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, drop_last=shuffle,
                          num_workers=args.num_workers, pin_memory=device.type == "cuda")

    train_loader = loader("train", supervised_transform(args.size), shuffle=True)
    val_loader = loader("val", eval_transform(args.size), shuffle=False)

    model = build_vit(args.arch, drop_path_rate=args.drop_path_rate, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(param_groups(model), weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")
    iters = len(train_loader)
    lr_schedule = cosine_schedule(args.lr * args.batch_size / 256, args.min_lr, args.epochs, iters, args.warmup_epochs)

    start_epoch = 0
    ckpt_path = out / "checkpoint.pth"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {ckpt_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_start = time.time()
        total_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            for group in optimizer.param_groups:
                group["lr"] = lr_schedule[epoch * iters + i]
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                loss = F.cross_entropy(model(images), labels, label_smoothing=args.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()

        record = {"epoch": epoch, "loss": total_loss / iters, "epoch_time": round(time.time() - epoch_start, 1),
                  "val_acc": accuracy(model, val_loader, device)}
        append_jsonl(out / "log.jsonl", record)
        print(json.dumps(record))
        save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scaler": scaler.state_dict(), "epoch": epoch, "args": vars(args)}, ckpt_path)


if __name__ == "__main__":
    main()
