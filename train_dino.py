"""Train DINO (student/teacher self-distillation) on Imagenette with one GPU.

Example (main run, E1):
    python train_dino.py --out scratch/runs/E1_dino --epochs 200
Resumes automatically from <out>/checkpoint.pth if it exists.
"""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dinosmall.data import NUM_CLASSES, MultiCropTransform, classification_set, eval_transform
from dinosmall.loss import DINOLoss
from dinosmall.metrics import extract_features, knn_classify
from dinosmall.models import DINOHead, MultiCropWrapper, build_vit
from dinosmall.utils import (append_jsonl, cancel_last_layer_grads, clip_gradients, cosine_schedule,
                             ema_update, param_groups, save_checkpoint, set_seed)

BOOL = argparse.BooleanOptionalAction


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", required=True, help="run folder (log.jsonl, checkpoint.pth)")
    # data
    p.add_argument("--data", default="imagenette", choices=["imagenette", "fake"])
    p.add_argument("--data_root", default="data/datasets")
    p.add_argument("--imagenette_size", default="320px", choices=["full", "320px", "160px"])
    p.add_argument("--fake_size", type=int, default=32, help="images in the fake dataset (smoke tests)")
    p.add_argument("--num_workers", type=int, default=8)
    # model
    p.add_argument("--arch", default="vit_small_patch16_224", help="any timm ViT name")
    p.add_argument("--out_dim", type=int, default=65536, help="K, number of prototypes")
    p.add_argument("--norm_last_layer", action=BOOL, default=True)
    p.add_argument("--drop_path_rate", type=float, default=0.1)
    # DINO
    p.add_argument("--momentum_teacher", type=float, default=0.996, help="0 = teacher is a copy of the student")
    p.add_argument("--use_centering", action=BOOL, default=True)
    p.add_argument("--center_momentum", type=float, default=0.9)
    p.add_argument("--warmup_teacher_temp", type=float, default=0.04)
    p.add_argument("--teacher_temp", type=float, default=0.07)
    p.add_argument("--warmup_teacher_temp_epochs", type=int, default=30)
    p.add_argument("--student_temp", type=float, default=0.1)
    # multi-crop
    p.add_argument("--global_size", type=int, default=224)
    p.add_argument("--local_size", type=int, default=96)
    p.add_argument("--local_crops_number", type=int, default=6, help="0 = no multi-crop")
    p.add_argument("--global_crops_scale", type=float, nargs=2, default=(0.4, 1.0))
    p.add_argument("--local_crops_scale", type=float, nargs=2, default=(0.05, 0.4))
    # optimisation
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4, help="for batch 256; scaled linearly")
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--weight_decay", type=float, default=0.04)
    p.add_argument("--weight_decay_end", type=float, default=0.4)
    p.add_argument("--clip_grad", type=float, default=3.0, help="0 = no clipping")
    p.add_argument("--freeze_last_layer", type=int, default=1)
    p.add_argument("--fp16", action=BOOL, default=True)
    # bookkeeping
    p.add_argument("--eval_every", type=int, default=10, help="k-NN every N epochs, 0 = never")
    p.add_argument("--save_every", type=int, default=50, help="keep checkpoint_XXXX.pth every N epochs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    patch = int(args.arch.split("patch")[1].split("_")[0]) if "patch" in args.arch else 16
    for size in (args.global_size, args.local_size):
        if size % patch:
            p.error(f"crop size {size} must be a multiple of the patch size {patch}")
    return args


def build_models(args):
    student_backbone = build_vit(args.arch, drop_path_rate=args.drop_path_rate)
    teacher_backbone = build_vit(args.arch)
    dim = student_backbone.num_features
    student = MultiCropWrapper(student_backbone, DINOHead(dim, args.out_dim, norm_last_layer=args.norm_last_layer))
    teacher = MultiCropWrapper(teacher_backbone, DINOHead(dim, args.out_dim, norm_last_layer=args.norm_last_layer))
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False
    return student, teacher.eval()


def knn_accuracy(backbone, args, device):
    loaders = [DataLoader(classification_set(args.data, args.data_root, split, eval_transform(args.global_size),
                                             args.imagenette_size, args.fake_size),
                          batch_size=128, num_workers=args.num_workers)
               for split in ("train", "val")]
    train_f, train_y = extract_features(backbone, loaders[0], device)
    val_f, val_y = extract_features(backbone, loaders[1], device)
    preds = knn_classify(train_f, train_y, val_f, NUM_CLASSES)
    return (preds == val_y).float().mean().item()


def main(argv=None):
    args = get_args(argv)
    set_seed(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    transform = MultiCropTransform(args.global_size, args.local_size, args.local_crops_number,
                                   tuple(args.global_crops_scale), tuple(args.local_crops_scale))
    dataset = classification_set(args.data, args.data_root, "train", transform, args.imagenette_size, args.fake_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0)

    student, teacher = build_models(args)
    student.to(device)
    teacher.to(device)
    criterion = DINOLoss(args.out_dim, 2 + args.local_crops_number, args.warmup_teacher_temp, args.teacher_temp,
                         args.warmup_teacher_temp_epochs, args.epochs, args.student_temp,
                         args.center_momentum, args.use_centering).to(device)
    optimizer = torch.optim.AdamW(param_groups(student))
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")

    iters = len(loader)
    lr_schedule = cosine_schedule(args.lr * args.batch_size / 256, args.min_lr, args.epochs, iters, args.warmup_epochs)
    wd_schedule = cosine_schedule(args.weight_decay, args.weight_decay_end, args.epochs, iters)
    if args.momentum_teacher > 0:
        momentum_schedule = cosine_schedule(args.momentum_teacher, 1.0, args.epochs, iters)
    else:
        momentum_schedule = np.zeros(args.epochs * iters)

    start_epoch = 0
    ckpt_path = out / "checkpoint.pth"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["student"])
        teacher.load_state_dict(ckpt["teacher"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        criterion.load_state_dict(ckpt["criterion"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {ckpt_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        student.train()
        epoch_start = time.time()
        sums = defaultdict(float)
        for i, (crops, _) in enumerate(loader):
            it = epoch * iters + i
            for g_idx, group in enumerate(optimizer.param_groups):
                group["lr"] = lr_schedule[it]
                if g_idx == 0:  # the group with weight decay
                    group["weight_decay"] = wd_schedule[it]

            crops = [c.to(device, non_blocking=True) for c in crops]
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                with torch.no_grad():
                    teacher_out = teacher(crops[:2])  # teacher only sees the global crops
                student_out = student(crops)
            loss, entropy = criterion(student_out.float(), teacher_out.float(), epoch)
            if not math.isfinite(loss.item()):
                raise SystemExit(f"loss is {loss.item()} at epoch {epoch}, stopping")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if args.clip_grad:
                clip_gradients(student, args.clip_grad)
            cancel_last_layer_grads(student, epoch, args.freeze_last_layer)
            scaler.step(optimizer)
            scaler.update()
            ema_update(student, teacher, momentum_schedule[it])

            sums["loss"] += loss.item()
            sums["teacher_entropy"] += entropy.item()

        last = epoch * iters + iters - 1
        record = {
            "epoch": epoch,
            "loss": sums["loss"] / iters,
            "teacher_entropy": sums["teacher_entropy"] / iters,
            "lr": float(lr_schedule[last]),
            "weight_decay": float(wd_schedule[last]),
            "momentum": float(momentum_schedule[last]),
            "teacher_temp": criterion.teacher_temp(epoch),
            "epoch_time": round(time.time() - epoch_start, 1),  # seconds of training, before the k-NN eval
        }
        # Cross-entropy = teacher entropy + KL(teacher || student): the two collapse signals in the paper.
        record["kl"] = record["loss"] - record["teacher_entropy"]
        if args.eval_every and ((epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs):
            record["knn"] = knn_accuracy(teacher.backbone, args, device)
        append_jsonl(out / "log.jsonl", record)
        print(json.dumps(record))

        state = {"student": student.state_dict(), "teacher": teacher.state_dict(),
                 "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "criterion": criterion.state_dict(), "epoch": epoch, "args": vars(args)}
        save_checkpoint(state, ckpt_path)
        if args.save_every and (epoch + 1) % args.save_every == 0:
            save_checkpoint(state, out / f"checkpoint_{epoch + 1:04d}.pth")


if __name__ == "__main__":
    main()
