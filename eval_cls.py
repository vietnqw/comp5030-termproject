"""k-NN and linear-probe accuracy of a frozen backbone on Imagenette val.

Examples:
    python eval_cls.py --backbone official --name E0_official
    python eval_cls.py --backbone scratch/runs/E1_dino/checkpoint.pth --name E1_dino
Writes data/results/<name>.json (keys: knn, linear).
"""
import argparse

import torch
from torch.utils.data import DataLoader

from dinosmall.data import NUM_CLASSES, classification_set, eval_transform
from dinosmall.metrics import extract_features, knn_classify, linear_probe
from dinosmall.models import load_backbone
from dinosmall.utils import save_results


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--backbone", required=True, help="official | random | path to checkpoint")
    p.add_argument("--name", required=True, help="experiment name, used for data/results/<name>.json")
    p.add_argument("--arch", default="vit_small_patch16_224")
    p.add_argument("--data", default="imagenette", choices=["imagenette", "fake"])
    p.add_argument("--data_root", default="data/datasets")
    p.add_argument("--imagenette_size", default="320px", choices=["full", "320px", "160px"])
    p.add_argument("--fake_size", type=int, default=32)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--linear_epochs", type=int, default=100)
    p.add_argument("--results_dir", default="data/results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    device = torch.device(args.device)
    backbone = load_backbone(args.backbone, args.arch).to(device)

    feats = {}
    for split in ("train", "val"):
        ds = classification_set(args.data, args.data_root, split, eval_transform(args.size),
                                args.imagenette_size, args.fake_size)
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers)
        feats[split] = extract_features(backbone, loader, device)

    (train_f, train_y), (val_f, val_y) = feats["train"], feats["val"]
    knn = (knn_classify(train_f, train_y, val_f, NUM_CLASSES, args.k, args.temperature) == val_y).float().mean().item()
    linear = linear_probe(train_f, train_y, val_f, val_y, NUM_CLASSES, epochs=args.linear_epochs)
    print(save_results(args.name, {"knn": knn, "linear": linear}, args.results_dir))


if __name__ == "__main__":
    main()
