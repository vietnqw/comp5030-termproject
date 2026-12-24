"""Train DINO on Imagenette, without category names.

python -m scripts.train_dino --seed 0 --out scratch/dino_s0
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data import PhotosWithObjects, imagenette
from src.dino import (Crops, Head, Loss, PatchLoss, cosine, masked_tokens, paste_on_others, patch_contrast,
                      random_masks, swap_background, update_teacher, usable)
from src.models import PATCH, build_vit, encode
from src.tokencut import attention_mask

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
    parser.add_argument("--patch-loss", action="store_true", help="add iBOT's masked patch loss")
    parser.add_argument("--paste", nargs="?", const="photo", choices=["photo", "grey", "hard", "mixed"],
                        help="P1: paste half of the small crops on another photo (grey, hard, mixed: ablations)")
    parser.add_argument("--paste-share", type=float, default=0.5, help="the share of crops that are pasted")
    parser.add_argument("--paste-large", action="store_true", help="also paste the student's large crops")
    parser.add_argument("--objects", help="P3: paste only the objects, with the masks in this file")
    parser.add_argument("--teacher-objects", action="store_true", help="the teacher sees only the object, on grey, as "
                        "in VINO (arXiv 2603.07222)")
    parser.add_argument("--teacher-temp", type=float, default=0.07, help="the teacher's temperature after 30 epochs; "
                        "0.04 keeps it from rising, against collapse to a flat output")
    parser.add_argument("--patch-contrast", action="store_true", help="add CP2's loss: pasted patches should be alike in "
                        "two views on different photos, and unlike the background")
    parser.add_argument("--swap-from", type=int, help="P2: from this epoch, swap the background of half of the "
                        "student's large crops, outside the teacher's attention mask")
    parser.add_argument("--photos", type=int, help="train on only this many photos, repeated so that an epoch still has "
                        "the same number of steps: does more data help?")
    args = parser.parse_args()
    if (args.objects or args.paste_large) and args.paste != "photo":
        parser.error("--objects and --paste-large need --paste")
    if args.teacher_objects and not args.objects:
        parser.error("--teacher-objects needs --objects")
    if args.patch_contrast and (not args.paste_large or args.objects or args.patch_loss or args.swap_from is not None):
        parser.error("--patch-contrast needs --paste-large, without --objects, --patch-loss or --swap-from")
    torch.manual_seed(args.seed)
    # Cheaha sometimes kills jobs. The state of an unfinished run is saved after every epoch, and the same command
    # goes on from there. Without a saved state, this fails if the folder exists, so a run is never overwritten.
    state_path = args.out / "state.pth"
    if not state_path.exists():
        args.out.mkdir(parents=True)

    crops = Crops(args.small_crops)
    photos = PhotosWithObjects(args.objects, crops) if args.objects else imagenette("train", crops)
    if args.photos:
        order = torch.randperm(len(photos), generator=torch.Generator().manual_seed(0))[:args.photos]
        photos = Subset(photos, order.repeat(-(-len(photos) // args.photos))[:len(photos)].tolist())
    loader = DataLoader(photos, BATCH, shuffle=True, drop_last=True, num_workers=10, persistent_workers=True,
                        pin_memory=True)

    def network(**kwargs):
        parts = {"vit": build_vit(**kwargs), "head": Head()}
        if args.patch_loss:
            # iBOT shares one head (8,192 outputs for ViT-S) for the class token and the patches. We keep DINO's head
            # for the class token and add a second one, so that the only change from our DINO is the added loss.
            parts |= {"patch_head": Head(out_dim=8192), "mask_token": nn.ParameterList([nn.Parameter(torch.zeros(384))])}
        if args.patch_contrast:
            # CP2's projection: two layers of 512 and one of 128.
            parts["patch_projection"] = nn.Sequential(nn.Linear(384, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                                      nn.Linear(512, 128))
        return nn.ModuleDict(parts)

    student = network(drop_path_rate=0.1).cuda()
    teacher = network().cuda().requires_grad_(False)
    teacher.load_state_dict(student.state_dict())
    loss_fn, patch_loss_fn = Loss().cuda(), PatchLoss().cuda()

    # No weight decay on biases and normalization layers.
    decay = [p for p in student.parameters() if p.ndim > 1]
    no_decay = [p for p in student.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay}, {"params": no_decay, "weight_decay": 0}])

    def log(**values):
        print(json.dumps(values), flush=True)
        with open(args.out / "log.jsonl", "a") as f:
            f.write(json.dumps(values) + "\n")

    log(seed=args.seed, epochs=args.epochs, small_crops=args.small_crops, patch_loss=args.patch_loss, paste=args.paste,
        paste_share=args.paste_share, paste_large=args.paste_large, objects=args.objects,
        teacher_objects=args.teacher_objects, teacher_temp=args.teacher_temp, patch_contrast=args.patch_contrast,
        swap_from=args.swap_from, photos=args.photos, batch=BATCH, gpu=torch.cuda.get_device_name())
    parts = {"student": student, "teacher": teacher, "optimizer": optimizer, "loss": loss_fn, "patch_loss": patch_loss_fn}
    first_epoch, minutes_before = 0, 0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(state[name])
        first_epoch, minutes_before = state["epoch"], state["minutes"]
        torch.manual_seed(args.seed + 1000 * first_epoch)  # new random crops, not those of the first epochs again
        log(resumed_after_epoch=first_epoch)
    start, total, warmup = time.time(), args.epochs * len(loader), WARMUP_EPOCHS * len(loader)
    for epoch in range(first_epoch, args.epochs):
        teacher_temp = 0.04 + (args.teacher_temp - 0.04) * min(1, epoch / 29)  # rises over the first 30 epochs
        sums = torch.zeros(5, device="cuda")
        for i, (crops, _) in enumerate(loader):
            step = epoch * len(loader) + i
            lr = LR * step / (warmup - 1) if step < warmup else cosine(LR, 1e-6, (step - warmup) / (total - warmup))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.param_groups[0]["weight_decay"] = cosine(0.04, 0.4, step / total)

            large = torch.cat(crops[:2]).cuda(non_blocking=True)
            small = torch.cat(crops[2:]).cuda(non_blocking=True) if args.small_crops else None
            large_objects = small_objects = share = None
            if args.objects:
                large, large_objects = large[:, :3], large[:, 3:]
                small, small_objects = small[:, :3], small[:, 3:]
            student_large = large
            teacher_large = large * usable(large_objects) if args.teacher_objects else large
            if args.paste_large:
                chosen = torch.rand(len(large), device="cuda") < args.paste_share
                student_large, own = paste_on_others(large, chosen, objects=large_objects)
            if args.paste:
                # The student must still give photo A's code for a piece of A on photo B, so it cannot use B's scene.
                small, small_own = paste_on_others(small, torch.rand(len(small), device="cuda") < args.paste_share,
                                                   args.paste, small_objects)
                share = small_own.mean((1, 2, 3))
            swap = args.swap_from is not None and epoch >= args.swap_from
            patch_loss = patch_entropy = patch_gap = torch.zeros((), device="cuda")
            with torch.autocast("cuda", torch.bfloat16):
                if args.patch_loss:
                    # Only the student's large crops have hidden patches, as in iBOT.
                    masks = random_masks(len(large), 14, 14).cuda()
                    teacher_tokens = teacher["vit"].forward_features(large)
                    student_tokens = masked_tokens(student["vit"], large, student["mask_token"][0], masks)
                    teacher_out = teacher["head"](teacher_tokens[:, 0])
                    features = [student_tokens[:, 0]]
                    patch_loss, patch_entropy = patch_loss_fn(student["patch_head"](student_tokens[:, 1:]).float(),
                                               teacher["patch_head"](teacher_tokens[:, 1:]).float(),
                                               masks.flatten(1), teacher_temp)
                elif swap:
                    # The student must give A's code when only what the teacher attends to in A is left of it.
                    cls, _, attn = encode(teacher["vit"], large)
                    teacher_out = teacher["head"](cls)
                    chosen = torch.rand(len(large), device="cuda") < 0.5
                    features = [student["vit"](swap_background(large, attention_mask(attn), chosen))]
                else:
                    teacher_out = teacher["head"](teacher["vit"](teacher_large))
                    student_tokens = student["vit"].forward_features(student_large)
                    features = [student_tokens[:, 0]]
                if args.patch_contrast:
                    # The teacher's target for the class token above still comes from the whole photo. For the patches it
                    # sees the photo's other large crop, pasted on a third photo, so that the background cannot help.
                    other, other_own = paste_on_others(large, torch.ones_like(chosen), shift=2)
                    teacher_patches = teacher["patch_projection"](teacher["vit"].forward_features(other)[:, 1:])
                    student_patches = student["patch_projection"](student_tokens[:, 1:])
                if args.small_crops:
                    features.append(student["vit"](small))
                student_out = student["head"](torch.cat(features))
            loss, entropy = loss_fn(student_out.float(), teacher_out.float(), teacher_temp,
                                    share if args.paste == "mixed" else None)
            if args.patch_contrast:
                own, other_own = (F.avg_pool2d(x, PATCH).flatten(1) > 0.5 for x in (own, other_own.roll(BATCH, 0)))
                patch_loss, patch_gap = patch_contrast(student_patches[chosen].float(),
                                                       teacher_patches.roll(BATCH, 0)[chosen].float(),
                                                       own[chosen], other_own[chosen])
                patch_loss = 0.2 * patch_loss  # CP2's weight
            loss = loss + patch_loss  # iBOT adds the two losses without weights
            if not loss.isfinite():
                raise RuntimeError(f"loss is {loss.item()} at epoch {epoch}")

            optimizer.zero_grad()
            loss.backward()
            for p in student.parameters():
                nn.utils.clip_grad_norm_(p, 3.0)  # each parameter separately, as in the public code
            if epoch == 0:  # keep the last layers fixed in the first epoch
                for name in ["head", "patch_head"] if args.patch_loss else ["head"]:
                    student[name].last.weight.grad = None
            optimizer.step()
            update_teacher(student, teacher, cosine(0.996, 1.0, step / total))
            sums += torch.stack([loss.detach() - patch_loss.detach(), entropy, patch_loss.detach(), patch_entropy, patch_gap])

        loss, entropy, patch_loss, patch_entropy, patch_gap = (sums / len(loader)).tolist()
        # Collapse: the student matches the teacher perfectly (kl near 0) because all outputs are the same.
        # patch_loss counts crops with no hidden patch as 0, so it is about half the loss of a masked crop.
        minutes = minutes_before + (time.time() - start) / 60
        log(epoch=epoch + 1, loss=loss, teacher_entropy=entropy, kl=loss - entropy, patch_loss=patch_loss,
            patch_teacher_entropy=patch_entropy, patch_gap=patch_gap, minutes=minutes)
        if (epoch + 1) % 20 == 0:
            torch.save(teacher["vit"].state_dict(), args.out / f"epoch_{epoch + 1:03d}.pth")
        state = {name: part.state_dict() for name, part in parts.items()} | {"epoch": epoch + 1, "minutes": minutes}
        torch.save(state, args.out / "state.tmp")
        (args.out / "state.tmp").rename(state_path)  # a kill while saving leaves the last state intact
    torch.save(teacher["vit"].state_dict(), args.out / "final.pth")
    state_path.unlink()


if __name__ == "__main__":
    main()
