"""Poster figure: Pet images with each backbone's [CLS] attention and TokenCut box.

Example:
    python visualize.py --backbones official=official ours=scratch/runs/E1_dino/checkpoint.pth \
        supervised=scratch/runs/E3_supervised/checkpoint.pth random=random --out data/figures/attention_grid.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from dinosmall.data import PetDiscovery, denormalize  # noqa: E402
from dinosmall.discovery import analyse_image  # noqa: E402
from dinosmall.models import load_backbone  # noqa: E402


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbones", nargs="+", required=True, help="label=spec pairs, spec: official | random | path")
    p.add_argument("--arch", default="vit_small_patch16_224")
    p.add_argument("--data_root", default="data/datasets")
    p.add_argument("--indices", type=int, nargs="+", default=[0, 100, 500, 1000, 2000, 3000])
    p.add_argument("--keep", type=float, default=0.6)
    p.add_argument("--tau", type=float, default=0.2)
    p.add_argument("--out", default="data/figures/attention_grid.png")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    models = []
    for item in args.backbones:
        label, spec = item.split("=", 1)
        models.append((label, load_backbone(spec, args.arch).to(args.device)))
    dataset = PetDiscovery(args.data_root)

    rows, cols = len(args.indices), 1 + len(models)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for r, idx in enumerate(args.indices):
        img, _ = dataset[idx]
        picture = denormalize(img)
        axes[r, 0].imshow(picture)
        axes[r, 0].set_title("image" if r == 0 else "")
        for c, (label, backbone) in enumerate(models, start=1):
            out = analyse_image(backbone, img, args.keep, args.tau)
            ax = axes[r, c]
            ax.imshow(picture)
            ax.imshow(out["attention"], cmap="inferno", alpha=0.6)
            x1, y1, x2, y2 = out["box"]
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="lime", linewidth=2))
            if r == 0:
                ax.set_title(label)
    for ax in axes.flat:
        ax.axis("off")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
