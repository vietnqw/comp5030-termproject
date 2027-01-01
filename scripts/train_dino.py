"""Train DINO on Imagenette, without category names.

python -m scripts.train_dino --seed 0 --out scratch/dino_s0
python -m scripts.train_dino --seed 0 --out scratch/paste_s0 --paste photo   # our change
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import imagenette
from src.dino import Crops, Head, Loss, cosine, paste_on_others, update_teacher
from src.models import build_vit

# Settings follow the DINO paper and its public code, except:
BATCH = 64  # paper: 1024 over 16 GPUs
SMALL_CROPS = 6  # paper: 6 in its ablations, 10 in its best model
LR = 0.0005 * BATCH / 256  # the paper's rule for scaling with the batch size
WARMUP_EPOCHS = 10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--small-crops", type=int, default=SMALL_CROPS)
    parser.add_argument("--paste", choices=["photo", "grey", "mixed"],
                        help="paste half of the small crops on another photo (our change). Controls: on plain grey, or "
                        "on another photo with a target mixed from both photos")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True)  # fails if the folder exists, so a run is never overwritten

    loader = DataLoader(imagenette("train", Crops(args.small_crops)), BATCH, shuffle=True, drop_last=True,
                        num_workers=10, persistent_workers=True, pin_memory=True)
    student = nn.ModuleDict({"vit": build_vit(drop_path_rate=0.1), "head": Head()}).cuda()
    teacher = nn.ModuleDict({"vit": build_vit(), "head": Head()}).cuda().requires_grad_(False)
    teacher.load_state_dict(student.state_dict())
    loss_fn = Loss().cuda()

    # No weight decay on biases and normalization layers.
    decay = [p for p in student.parameters() if p.ndim > 1]
    no_decay = [p for p in student.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0}])

    def log(**values):
        print(json.dumps(values), flush=True)
        with open(args.out / "log.jsonl", "a") as f:
            f.write(json.dumps(values) + "\n")

    log(seed=args.seed, epochs=args.epochs, small_crops=args.small_crops, paste=args.paste, batch=BATCH,
        gpu=torch.cuda.get_device_name())
    start, total, warmup = time.time(), args.epochs * len(loader), WARMUP_EPOCHS * len(loader)
    for epoch in range(args.epochs):
        teacher_temp = 0.04 + 0.03 * min(1, epoch / 29)  # 0.04 to 0.07 over the first 30 epochs
        sums = torch.zeros(2, device="cuda")
        for i, (crops, _) in enumerate(loader):
            step = epoch * len(loader) + i
            lr = LR * step / (warmup - 1) if step < warmup else cosine(LR, 1e-6, (step - warmup) / (total - warmup))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.param_groups[0]["weight_decay"] = cosine(0.04, 0.4, step / total)

            large = torch.cat(crops[:2]).cuda(non_blocking=True)
            small = torch.cat(crops[2:]).cuda(non_blocking=True) if args.small_crops else None
            share = None
            if args.paste:
                # The teacher still sees photo A alone, so the student must find A in a crop that mostly shows photo B.
                small, share = paste_on_others(small, torch.rand(len(small), device="cuda") < 0.5, args.paste)
            with torch.autocast("cuda", torch.bfloat16):
                teacher_out = teacher["head"](teacher["vit"](large))
                features = [student["vit"](large)]
                if args.small_crops:
                    features.append(student["vit"](small))
                student_out = student["head"](torch.cat(features))
            loss, entropy = loss_fn(student_out.float(), teacher_out.float(), teacher_temp,
                                    share if args.paste == "mixed" else None)
            if not loss.isfinite():
                raise RuntimeError(f"loss is {loss.item()} at epoch {epoch}")

            optimizer.zero_grad()
            loss.backward()
            for p in student.parameters():
                nn.utils.clip_grad_norm_(p, 3.0)  # each parameter separately, as in the public code
            if epoch == 0:
                student["head"].last.weight.grad = None  # keep the last layer fixed in the first epoch
            optimizer.step()
            update_teacher(student, teacher, cosine(0.996, 1.0, step / total))
            sums += torch.stack([loss.detach(), entropy])

        loss, entropy = (sums / len(loader)).tolist()
        # Collapse: the student matches the teacher perfectly (kl near 0) because all outputs are the same.
        log(epoch=epoch + 1, loss=loss, teacher_entropy=entropy, kl=loss - entropy, minutes=(time.time() - start) / 60)
        if (epoch + 1) % 20 == 0:
            torch.save(teacher["vit"].state_dict(), args.out / f"epoch_{epoch + 1:03d}.pth")
    torch.save(teacher["vit"].state_dict(), args.out / "final.pth")


if __name__ == "__main__":
    main()
