"""Object discovery with a frozen backbone: attention-mask Jaccard and TokenCut CorLoc.

    --dataset pet    Oxford-IIIT Pet test split: Jaccard of attention / TokenCut masks
                     vs the pet mask, and CorLoc of the TokenCut box.
    --dataset voc07  PASCAL VOC07 trainval: TokenCut CorLoc. With --backbone official the
                     published value is 68.8 (TokenCut README); this checks our TokenCut code.

Examples:
    python eval_discovery.py --backbone official --name E0_official --dataset voc07
    python eval_discovery.py --backbone scratch/runs/E1_dino/checkpoint.pth --name E1_dino --dataset pet
Writes data/results/<name>.json.
"""
import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dinosmall.data import PetDiscovery, VOCDiscovery
from dinosmall.discovery import analyse_image
from dinosmall.metrics import corloc_hit, jaccard
from dinosmall.models import load_backbone
from dinosmall.utils import save_results


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", required=True, help="official | random | path to checkpoint")
    p.add_argument("--name", required=True)
    p.add_argument("--dataset", required=True, choices=["pet", "voc07"])
    p.add_argument("--arch", default="vit_small_patch16_224")
    p.add_argument("--data_root", default="data/datasets")
    p.add_argument("--download", action="store_true", help="download VOC07 with torchvision (Pet always downloads)")
    p.add_argument("--keep", type=float, default=0.6, help="attention mass kept in a mask (DINO: 0.6)")
    p.add_argument("--tau", type=float, default=0.2, help="TokenCut similarity threshold")
    p.add_argument("--max_images", type=int, default=0, help="0 = all; use a small number for a quick check")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--results_dir", default="data/results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    backbone = load_backbone(args.backbone, args.arch).to(args.device)
    dataset = PetDiscovery(args.data_root) if args.dataset == "pet" else VOCDiscovery(args.data_root, args.download)
    loader = DataLoader(dataset, batch_size=None, num_workers=args.num_workers)

    total = min(len(dataset), args.max_images or len(dataset))
    print(f"{args.dataset}: {total} images, backbone {args.backbone} on {args.device}")
    start = time.time()
    hits, mean_j, tokencut_j, head_j = [], [], [], []
    for i, (img, target) in enumerate(loader):
        if args.max_images and i >= args.max_images:
            break
        out = analyse_image(backbone, img, args.keep, args.tau)
        hits.append(corloc_hit(out["box"], target["boxes"].numpy()))
        if args.dataset == "pet":
            fg, ignore = target["fg"].numpy(), target["ignore"].numpy()
            mean_j.append(jaccard(out["mean_mask"], fg, ignore))
            tokencut_j.append(jaccard(out["tokencut_mask"], fg, ignore))
            head_j.append([jaccard(m, fg, ignore) for m in out["head_masks"]])
        if i == 0 or (i + 1) % 100 == 0:
            elapsed = time.time() - start
            print(f"{i + 1}/{total} images, {elapsed / (i + 1):.2f} s/image, CorLoc so far {100 * np.mean(hits):.1f}")

    prefix = args.dataset
    values = {f"{prefix}_corloc": 100 * float(np.mean(hits)), f"{prefix}_images": len(hits)}
    if args.dataset == "pet":
        per_head = 100 * np.mean(head_j, axis=0)  # dataset mean per head; best head chosen on the mean
        values.update({
            "pet_jaccard_mean_attn": 100 * float(np.mean(mean_j)),
            "pet_jaccard_tokencut": 100 * float(np.mean(tokencut_j)),
            "pet_jaccard_heads": per_head.round(2).tolist(),
            "pet_jaccard_best_head": float(per_head.max()),
        })
    print(save_results(args.name, values, args.results_dir))


if __name__ == "__main__":
    main()
